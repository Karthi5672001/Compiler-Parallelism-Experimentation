// Minimal LLVM pass: recognise an indirect-update region
//
//     A[index[i]] += delta
//
// in LLVM IR and emit a V5 semantic-requirements JSON sidecar.
//
// What the compiler establishes statically here (V5.3 prototype):
//   - the indirect access structure (output GEP indexed by a value
//     loaded from the index array),
//   - an integer addition feeding the store (reduction: addition,
//     semantics: integer_modular for i64),
//   - whether the function contains calls to non-intrinsic
//     functions (effects.unknown_calls).
//
// What it does NOT establish statically (emitted as runtime
// obligations for the V5 evaluator):
//   - bounded_indices  -> requirements.memory.bounds = "required"
//   - distinct writes  -> requirements.dependence.conflict_free
//                         = "preferred" (enables the strongest lease
//                         only if the runtime proves distinctness)
//
// Build (plugin):
//   clang++ -std=c++17 -shared -fPIC -Wl,-undefined,dynamic_lookup \
//     $(/opt/homebrew/opt/llvm/bin/llvm-config --cxxflags) \
//     indirect_update_pass.cpp -o IndirectUpdatePass.dylib
//
// Run:
//   clang++ -O0 -Xclang -disable-O0-optnone -emit-llvm -S demo.cpp -o demo.ll
//   opt -load-pass-plugin=./IndirectUpdatePass.dylib \
//       -passes=indirect-update demo.ll -disable-output
// Output path: $INDIRECT_UPDATE_REQUIREMENTS_OUT or
//              ./contract_from_llvm.json

#include "llvm/TargetParser/Triple.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#if __has_include("llvm/Plugins/PassPlugin.h")
#include "llvm/Plugins/PassPlugin.h"
#else
// Ubuntu's LLVM 18 package ships the header under Passes/ instead
// of Plugins/ (verified in the ARM64 VM, Tier-3).
#include "llvm/Passes/PassPlugin.h"
#endif
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

llvm::Value *stripCasts(llvm::Value *v) {
  while (auto *cast = llvm::dyn_cast<llvm::CastInst>(v)) {
    v = cast->getOperand(0);
  }
  return v;
}

bool isPeelableIntegerOp(unsigned opcode) {
  switch (opcode) {
    case llvm::Instruction::Mul:
    case llvm::Instruction::Add:
    case llvm::Instruction::Sub:
    case llvm::Instruction::And:
    case llvm::Instruction::Or:
    case llvm::Instruction::Xor:
    case llvm::Instruction::Shl:
    case llvm::Instruction::LShr:
    case llvm::Instruction::AShr:
      return true;
    default:
      return false;
  }
}

// V5.9: find the array-index load inside an index expression such
// as index[i], index[i] * 2 or (index[i] + 4) & mask. Only loads
// through a GEP (i.e. actual array elements) are considered, so a
// loop-counter load cannot be mistaken for the index source.
llvm::LoadInst *findIndexLoad(llvm::Value *v, int depth = 0) {
  if (!v || depth > 8) {
    return nullptr;
  }
  v = stripCasts(v);

  if (auto *load = llvm::dyn_cast<llvm::LoadInst>(v)) {
    if (llvm::isa<llvm::GetElementPtrInst>(
            stripCasts(load->getPointerOperand()))) {
      return load;
    }
    return nullptr;
  }

  if (auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    if (!isPeelableIntegerOp(bin->getOpcode())) {
      return nullptr;
    }
    for (unsigned op = 0; op < bin->getNumOperands(); ++op) {
      if (llvm::LoadInst *found =
              findIndexLoad(bin->getOperand(op), depth + 1)) {
        return found;
      }
    }
  }
  return nullptr;
}

// Resolve a GEP base through casts and O0 alloca load/store chains
// to the underlying SSA value (typically a function argument).
llvm::Value *resolveUnderlying(llvm::Value *v, llvm::Function &F) {
  for (int iter = 0; iter < 16; ++iter) {
    v = stripCasts(v);
    if (llvm::isa<llvm::Argument>(v)) {
      return v;
    }
    // Distinct GEPs rooted at the same object still name the same
    // storage; strip the offset to reach the base (BUGS #14a).
    if (auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(v)) {
      v = gep->getPointerOperand();
      continue;
    }
    auto *load = llvm::dyn_cast<llvm::LoadInst>(v);
    if (!load) {
      break;
    }
    llvm::Value *ptr = stripCasts(load->getPointerOperand());
    auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(ptr);
    if (!alloca) {
      v = ptr;
      continue;
    }
    llvm::Value *found = nullptr;
    for (auto &BB : F) {
      for (auto &I : BB) {
        auto *store = llvm::dyn_cast<llvm::StoreInst>(&I);
        if (store && store->getPointerOperand() == alloca) {
          found = store->getValueOperand();
          break;
        }
      }
      if (found) break;
    }
    if (!found) {
      return alloca;
    }
    v = found;
  }
  return v;
}

std::string baseName(llvm::Value *base, const char *fallback,
                     llvm::Function &F) {
  llvm::Value *resolved = resolveUnderlying(base, F);
  std::string name = resolved->getName().str();
  return name.empty() ? fallback : name;
}

enum class AliasRelation {
  Disjoint,     // AA proved NoAlias
  MayAlias,     // not proven either way: runtime obligation
  SameStorage   // MustAlias / same underlying object: refuse
};

// V5.17: tri-state alias classification. `MayAlias` must never be
// treated as disjoint: two distinct function arguments can alias at a
// call site. It becomes an explicit runtime obligation instead.
AliasRelation storageRelation(llvm::Value *a, llvm::Value *b,
                              llvm::LoadInst *indexLoad,
                              llvm::StoreInst *store, llvm::AAResults &AA,
                              llvm::Function &F) {
  if (llvm::getUnderlyingObject(a) == llvm::getUnderlyingObject(b)) {
    return AliasRelation::SameStorage;
  }
  if (AA.alias(llvm::MemoryLocation::get(indexLoad),
               llvm::MemoryLocation::get(store)) ==
      llvm::AliasResult::MustAlias) {
    return AliasRelation::SameStorage;
  }
  switch (AA.alias(a, b)) {
  case llvm::AliasResult::MustAlias:
    return AliasRelation::SameStorage;
  case llvm::AliasResult::NoAlias:
    return AliasRelation::Disjoint;
  case llvm::AliasResult::MayAlias:
  case llvm::AliasResult::PartialAlias:
    break;
  }
  // AA may lack a useful answer for O0 alloca traffic; keep the
  // resolved-underlying fallback as an additional conservative test.
  if (resolveUnderlying(a, F) == resolveUnderlying(b, F)) {
    return AliasRelation::SameStorage;
  }
  return AliasRelation::MayAlias;
}

// Deterministic region identity. FNV-1a is used for version binding
// (cache/certificate/lease), not as a security primitive; certificate
// verification still re-derives the actual claims.
std::uint64_t fnv1a64(const std::string &text) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (unsigned char byte : text) {
    hash ^= byte;
    hash *= 1099511628211ULL;
  }
  return hash;
}

std::string hex64(std::uint64_t value) {
  static const char digits[] = "0123456789abcdef";
  std::string out(16, '0');
  for (int i = 15; i >= 0; --i) {
    out[static_cast<std::size_t>(i)] = digits[value & 0xf];
    value >>= 4;
  }
  return out;
}

struct IndexExpr {
  std::string kind = "unknown";
  std::string iv = "iv";
  std::string form;
  bool hasScale = false;
  long long scale = 0;
  bool hasOffset = false;
  long long offset = 0;
};

std::string indexExpressionForm(const IndexExpr &expr) {
  if (expr.kind == "unknown") {
    return "";
  }
  switch (expr.kind[0]) {
  case 'o': // offset
    return expr.hasOffset && expr.offset != 0
               ? "iv" + std::string(expr.offset > 0 ? "+" : "") +
                     std::to_string(expr.offset)
               : "iv";
  case 's': // scaled
    return std::to_string(expr.scale) + "*iv";
  case 'a': // affine
    return std::to_string(expr.scale) + "*iv" +
           (expr.offset >= 0 ? "+" : "") + std::to_string(expr.offset);
  default:
    return "";
  }
}

// Structural matcher for a loop-induction-derived integer expression:
//   expr := iv | constant | expr +/- constant | constant * expr
// Unknown shapes are reported as kind="unknown" rather than guessed.
bool matchAffine(llvm::Value *v, llvm::Value *iv, long long &scale,
                 long long &offset, int depth = 0) {
  if (!v || depth > 8) {
    return false;
  }
  v = stripCasts(v);
  if (v == iv) {
    scale = 1;
    offset = 0;
    return true;
  }
  if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    scale = 0;
    offset = ci->getSExtValue();
    return true;
  }
  auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(v);
  if (!bin) {
    return false;
  }
  if (bin->getOpcode() == llvm::Instruction::Add ||
      bin->getOpcode() == llvm::Instruction::Sub) {
    long long sa = 0, oa = 0, sb = 0, ob = 0;
    if (!matchAffine(bin->getOperand(0), iv, sa, oa, depth + 1) ||
        !matchAffine(bin->getOperand(1), iv, sb, ob, depth + 1)) {
      return false;
    }
    if (bin->getOpcode() == llvm::Instruction::Sub) {
      sb = -sb;
      ob = -ob;
    }
    // Only combine when one side is loop-invariant or both share
    // the same slope; otherwise the shape is not affine in one IV.
    if (sa != 0 && sb != 0 && sa != sb) {
      return false;
    }
    scale = sa + sb;
    offset = oa + ob;
    return true;
  }
  if (bin->getOpcode() == llvm::Instruction::Mul) {
    for (int constantSide = 0; constantSide < 2; ++constantSide) {
      auto *ci =
          llvm::dyn_cast<llvm::ConstantInt>(bin->getOperand(constantSide));
      if (!ci) {
        continue;
      }
      long long s = 0, o = 0;
      if (!matchAffine(bin->getOperand(1 - constantSide), iv, s, o,
                       depth + 1)) {
        return false;
      }
      const long long c = ci->getSExtValue();
      scale = s * c;
      offset = o * c;
      return true;
    }
    return false;
  }
  if (bin->getOpcode() == llvm::Instruction::Shl) {
    auto *ci = llvm::dyn_cast<llvm::ConstantInt>(bin->getOperand(1));
    long long s = 0, o = 0;
    if (!ci || ci->getZExtValue() >= 63 ||
        !matchAffine(bin->getOperand(0), iv, s, o, depth + 1)) {
      return false;
    }
    const long long factor = 1LL << ci->getZExtValue();
    scale = s * factor;
    offset = o * factor;
    return true;
  }
  return false;
}

bool isLoadFromAlloca(llvm::Value *v, llvm::Value *alloca) {
  auto *load = llvm::dyn_cast<llvm::LoadInst>(stripCasts(v));
  return load && stripCasts(load->getPointerOperand()) == alloca;
}

// Find a load from the loop's induction alloca anywhere inside an
// index expression (e.g. the %i inside 2*i + 1 at -O0).
llvm::Value *findIVLoad(llvm::Value *v, llvm::Value *alloca,
                        int depth = 0) {
  if (!v || !alloca || depth > 8) {
    return nullptr;
  }
  v = stripCasts(v);
  if (isLoadFromAlloca(v, alloca)) {
    return v;
  }
  if (auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    for (llvm::Value *operand : bin->operands()) {
      if (llvm::Value *found = findIVLoad(operand, alloca, depth + 1)) {
        return found;
      }
    }
  }
  return nullptr;
}

// Identify the alloca that backs the loop induction variable at -O0
// by looking at the value tested in the exiting condition.
llvm::AllocaInst *loopIVAlloca(llvm::Loop *loop) {
  llvm::BasicBlock *exiting = loop->getExitingBlock();
  if (!exiting) {
    return nullptr;
  }
  // BranchInst (not CondBrInst, LLVM >= 19 only) for LLVM 18 compat.
  auto *br = llvm::dyn_cast<llvm::BranchInst>(exiting->getTerminator());
  if (!br || !br->isConditional()) {
    return nullptr;
  }
  auto *icmp = llvm::dyn_cast<llvm::ICmpInst>(br->getCondition());
  if (!icmp) {
    return nullptr;
  }
  for (llvm::Value *operand : icmp->operands()) {
    auto *load = llvm::dyn_cast<llvm::LoadInst>(stripCasts(operand));
    if (!load) {
      continue;
    }
    if (auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(
            stripCasts(load->getPointerOperand()))) {
      return alloca;
    }
  }
  return nullptr;
}

// Conservative trip-count fallback for O0 alloca loops that SCEV
// cannot resolve. Handles `for (iv = start; iv < C; iv += step)` and
// the <= / mirrored comparison forms; anything else is unknown.
long long structuralTripCount(llvm::Loop *loop, llvm::AllocaInst *ivAlloca,
                              llvm::Function &F) {
  if (!ivAlloca) {
    return -1;
  }
  llvm::BasicBlock *exiting = loop->getExitingBlock();
  if (!exiting) {
    return -1;
  }
  auto *br = llvm::dyn_cast<llvm::BranchInst>(exiting->getTerminator());
  auto *icmp = (br && br->isConditional())
                   ? llvm::dyn_cast<llvm::ICmpInst>(br->getCondition())
                   : nullptr;
  if (!icmp) {
    return -1;
  }

  const bool ivOnLeft = isLoadFromAlloca(icmp->getOperand(0), ivAlloca);
  const bool ivOnRight = isLoadFromAlloca(icmp->getOperand(1), ivAlloca);
  if (ivOnLeft == ivOnRight) {
    return -1;
  }
  auto *bound = llvm::dyn_cast<llvm::ConstantInt>(
      stripCasts(ivOnLeft ? icmp->getOperand(1) : icmp->getOperand(0)));
  if (!bound) {
    return -1;
  }

  const long long c = bound->getSExtValue();
  long long limit = 0;
  const auto pred = icmp->getPredicate();
  if (ivOnLeft && (pred == llvm::ICmpInst::ICMP_SLT ||
                   pred == llvm::ICmpInst::ICMP_ULT)) {
    limit = c;
  } else if (ivOnLeft && (pred == llvm::ICmpInst::ICMP_SLE ||
                          pred == llvm::ICmpInst::ICMP_ULE)) {
    limit = c + 1;
  } else if (ivOnRight && (pred == llvm::ICmpInst::ICMP_SGT ||
                           pred == llvm::ICmpInst::ICMP_UGT)) {
    limit = c;
  } else if (ivOnRight && (pred == llvm::ICmpInst::ICMP_SGE ||
                           pred == llvm::ICmpInst::ICMP_UGE)) {
    limit = c + 1;
  } else {
    return -1;
  }

  bool haveStart = false;
  long long start = 0;
  for (llvm::BasicBlock &bb : F) {
    if (loop->contains(&bb)) {
      continue;
    }
    for (llvm::Instruction &inst : bb) {
      auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst);
      if (!store ||
          stripCasts(store->getPointerOperand()) != ivAlloca) {
        continue;
      }
      if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(
              stripCasts(store->getValueOperand()))) {
        start = ci->getSExtValue();
        haveStart = true;
      }
    }
  }

  long long step = 0;
  for (llvm::BasicBlock *bb : loop->blocks()) {
    for (llvm::Instruction &inst : *bb) {
      auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst);
      if (!store ||
          stripCasts(store->getPointerOperand()) != ivAlloca) {
        continue;
      }
      auto *add = llvm::dyn_cast<llvm::BinaryOperator>(
          store->getValueOperand());
      if (!add || add->getOpcode() != llvm::Instruction::Add) {
        continue;
      }
      if (isLoadFromAlloca(add->getOperand(0), ivAlloca)) {
        if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(
                stripCasts(add->getOperand(1)))) {
          step = ci->getSExtValue();
        }
      } else if (isLoadFromAlloca(add->getOperand(1), ivAlloca)) {
        if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(
                stripCasts(add->getOperand(0)))) {
          step = ci->getSExtValue();
        }
      }
    }
  }

  if (!haveStart || step <= 0 || limit <= start) {
    return limit <= start && haveStart && step > 0 ? 0 : -1;
  }
  return (limit - start + step - 1) / step;
}

IndexExpr classifyIndexExpression(llvm::Value *subscript, llvm::Loop *loop,
                                  llvm::ScalarEvolution &SE) {
  IndexExpr expr;

  // Fast path: SCEV resolves the canonical induction variable even
  // after optimisation has removed the O0 alloca traffic.
  const llvm::SCEV *scev = SE.getSCEV(subscript);
  if (auto *addRec = llvm::dyn_cast<llvm::SCEVAddRecExpr>(scev)) {
    if (addRec->getLoop() == loop && addRec->isAffine()) {
      auto *start =
          llvm::dyn_cast<llvm::SCEVConstant>(addRec->getStart());
      auto *step = llvm::dyn_cast<llvm::SCEVConstant>(
          addRec->getStepRecurrence(SE));
      if (start && step) {
        const long long s = step->getAPInt().getSExtValue();
        const long long o = start->getAPInt().getSExtValue();
        expr.scale = s;
        expr.offset = o;
        expr.hasScale = true;
        expr.hasOffset = true;
        if (s == 1) {
          expr.kind = "offset";
          expr.hasScale = false;
        } else if (o == 0) {
          expr.kind = "scaled";
          expr.hasOffset = false;
        } else {
          expr.kind = "affine";
        }
        return expr;
      }
    }
  }

  // At -O0 the induction variable lives in an alloca; find the value
  // that the exiting condition tests and use that as the IV anchor.
  llvm::Value *iv = loop->getInductionVariable(SE);
  if (!iv) {
    iv = findIVLoad(subscript, loopIVAlloca(loop));
  }

  long long s = 0, o = 0;
  if (iv && matchAffine(subscript, iv, s, o)) {
    expr.scale = s;
    expr.offset = o;
    expr.hasScale = true;
    expr.hasOffset = true;
    if (s == 1) {
      expr.kind = "offset";
      expr.hasScale = false;
    } else if (o == 0) {
      expr.kind = "scaled";
      expr.hasOffset = false;
    } else {
      expr.kind = "affine";
    }
  }
  return expr;
}

struct RegionInfo {
  std::string indexBase;
  std::string outputBase;
  // Enclosing function, so a module-level document is attributable.
  llvm::Function *function = nullptr;
  std::string functionName;
  bool unknownCalls = false;
  // V5.13 (BUGS #15): structure of the index-array subscript.
  IndexExpr indexExpr;
  // V5.13 (BUGS #13): loop membership evidence. -1 = unknown or
  // dynamic bound; >0 = statically known trip count.
  long long tripCount = -1;
  // V5.13 (BUGS #14b): the reduction add's overflow flags. A plain
  // `add` is two's-complement modular; `nsw`/`nuw` make overflow
  // poison, so "integer_modular" would overstate the IR's guarantees.
  bool noSignedWrap = false;
  bool noUnsignedWrap = false;
  // V5.17: "proved_disjoint" or "required" (runtime must check).
  std::string indexOutputAlias = "required";
  // V5.17: deterministic identity over the semantic fields.
  std::string requirementsHash;
};

std::string regionHash(const RegionInfo &info) {
  std::string canonical;
  canonical += info.functionName;
  canonical += "|" + info.indexBase;
  canonical += "|" + info.outputBase;
  canonical += "|trip=" + std::to_string(info.tripCount);
  canonical += "|expr=" + info.indexExpr.kind + ":" +
               std::to_string(info.indexExpr.scale) + ":" +
               std::to_string(info.indexExpr.offset);
  canonical += "|alias=" + info.indexOutputAlias;
  canonical += "|wrap=" + std::string(info.noSignedWrap ? "1" : "0") +
               std::string(info.noUnsignedWrap ? "1" : "0");
  canonical += "|unknown_calls=" +
               std::string(info.unknownCalls ? "true" : "false");
  return hex64(fnv1a64(canonical));
}

std::string requirementsJson(int regionId, const RegionInfo &info) {
  const long long window =
      info.tripCount > 0 ? std::min<long long>(4096, info.tripCount) : 4096;
  const long long minParallel = std::min<long long>(1024, window);

  std::string out;
  out += "{\n";
  out += "  \"region_id\": " + std::to_string(regionId) + ",\n";
  out += "  \"requirements_hash\": \"" + info.requirementsHash + "\",\n";
  out += "  \"region\": {\n";
  out += "    \"kind\": \"indirect_update\",\n";
  out += "    \"function\": \"" + info.functionName + "\",\n";
  out += "    \"inputs\": [\"" + info.indexBase + "\", \"" +
         info.outputBase + "\"],\n";
  out += "    \"outputs\": [\"" + info.outputBase + "\"],\n";
  out += "    \"trip_count\": " + std::to_string(info.tripCount) + ",\n";
  out += "    \"index_expression\": {\n";
  out += "      \"kind\": \"" + info.indexExpr.kind + "\"";
  if (info.indexExpr.kind != "unknown") {
    out += ",\n      \"iv\": \"" + info.indexExpr.iv + "\"";
    out += ",\n      \"form\": \"" + info.indexExpr.form + "\"";
  }
  if (info.indexExpr.hasScale) {
    out += ",\n      \"scale\": " + std::to_string(info.indexExpr.scale);
  }
  if (info.indexExpr.hasOffset) {
    out += ",\n      \"offset\": " + std::to_string(info.indexExpr.offset);
  }
  out += "\n    }\n";
  out += "  },\n";
  out += "  \"requirements\": {\n";
  out += "    \"memory\": {\n";
  out += "      \"bounds\": \"required\",\n";
  out += "      \"access_mode\": \"read_write\",\n";
  out += "      \"index_output_alias\": \"" + info.indexOutputAlias + "\"\n";
  out += "    },\n";
  out += "    \"dependence\": {\n";
  out += "      \"conflict_free\": \"preferred\",\n";
  out += "      \"reduction\": \"addition\",\n";
  out += "      \"semantics\": \"integer_modular\",\n";
  out += "      \"overflow\": {\n";
  out += "        \"no_signed_wrap\": " +
         std::string(info.noSignedWrap ? "true" : "false") + ",\n";
  out += "        \"no_unsigned_wrap\": " +
         std::string(info.noUnsignedWrap ? "true" : "false") + "\n";
  out += "      }\n";
  out += "    },\n";
  out += "    \"numerical\": {\n";
  out += "      \"mode\": \"strict\"\n";
  out += "    },\n";
  out += "    \"effects\": {\n";
  out += "      \"unknown_calls\": " +
         std::string(info.unknownCalls ? "true" : "false") + "\n";
  out += "    }\n";
  out += "  },\n";
  out += "  \"semantic_requirements\": [\n";
  out += "    \"preserve_integer_modular_addition\",\n";
  out += "    \"preserve_observable_memory_behaviour\"\n";
  out += "  ],\n";
  out += "  \"plan_requirements\": [\n";
  out += "    \"indices_in_bounds\",\n";
  out += "    \"distinct_write_indices\",\n";
  out += "    \"index_output_disjoint\"\n";
  out += "  ],\n";
  out += "  \"evidence\": {\n";
  out += "    \"window_size\": " + std::to_string(window) + ",\n";
  out += "    \"max_inspected_elements\": " + std::to_string(window) + ",\n";
  out += "    \"max_certificate_bytes\": 4096\n";
  out += "  },\n";
  out += "  \"scheduling_policy\": {\n";
  out += "    \"minimum_parallel_iterations\": " +
         std::to_string(minParallel) + ",\n";
  out += "    \"fallback\": \"sequential\"\n";
  out += "  }\n";
  out += "}\n";
  return out;
}

void writeJsonFile(const std::string &path, const std::string &requirements) {
  std::ofstream out(path);
  out << requirements;
}

// One document per compilation (FIX_PLAN stage 2.7). `regions` always
// lists every matched region; the first region's legacy fields are
// spliced at top level so the V5.16 runtime, which reads a
// single-region object, keeps working unchanged.
std::string unifiedJson(const std::vector<RegionInfo> &regions,
                        int firstRegionId) {
  std::string out;
  out += "{\n";
  out += "  \"schemaVersion\": 2,\n";
  out += "  \"producer\": \"llvm\",\n";
  if (regions.empty()) {
    out += "  \"regions\": []\n";
    out += "}\n";
    return out;
  }

  out += "  \"regions\": [\n";
  for (size_t i = 0; i < regions.size(); ++i) {
    out += requirementsJson(firstRegionId + static_cast<int>(i), regions[i]);
    out += (i + 1 < regions.size()) ? ",\n" : "\n";
  }
  out += "  ],\n";

  // Keep only the body of the first region's object ("{\n" + body +
  // "}\n") for the legacy top-level view.
  const std::string first = requirementsJson(firstRegionId, regions.front());
  out += first.substr(2, first.size() - 4);
  out += "}\n";
  return out;
}

// V5.12: embed the requirements in a versioned metadata section.
// Unsupported systems simply ignore the section and execute the
// conventional path.
//   record = "SEML" | u32 version | u32 length | JSON bytes
void embedRecord(llvm::Function &F, int regionId,
                 const std::string &requirements) {
  std::string record = "SEML";
  auto appendU32 = [&record](std::uint32_t value) {
    for (int byte = 0; byte < 4; ++byte) {
      record.push_back(static_cast<char>((value >> (8 * byte)) & 0xff));
    }
  };
  appendU32(1);  // metadata version
  appendU32(static_cast<std::uint32_t>(requirements.size()));
  record += requirements;

  llvm::LLVMContext &Ctx = F.getContext();
  llvm::Constant *recordInit =
      llvm::ConstantDataArray::getString(Ctx, record, false);
  auto *recordGlobal = new llvm::GlobalVariable(
      *F.getParent(), recordInit->getType(),
      /*isConstant=*/true, llvm::GlobalValue::ExternalLinkage, recordInit,
      "__semantic_leases_region_" + std::to_string(regionId));
  // Mach-O section on macOS; ELF toolchains can map the same record
  // with a "sem_leases" section name.
  const llvm::Triple targetTriple(F.getParent()->getTargetTriple());
  if (targetTriple.isOSDarwin()) {
    recordGlobal->setSection("__DATA,__sem_leases");
  } else {
    recordGlobal->setSection("sem_leases");
  }
  recordGlobal->setAlignment(llvm::Align(1));
}

void collectFunctionRegions(llvm::Function &F,
                            llvm::FunctionAnalysisManager &FAM,
                            std::vector<RegionInfo> &regions) {
  if (F.isDeclaration()) {
    return;
  }

  llvm::AAResults &AA = FAM.getResult<llvm::AAManager>(F);
  llvm::LoopInfo &LI = FAM.getResult<llvm::LoopAnalysis>(F);
  llvm::ScalarEvolution &SE =
      FAM.getResult<llvm::ScalarEvolutionAnalysis>(F);

  // Scan for non-intrinsic calls (effects.unknown_calls).
  bool unknownCalls = false;
  for (auto &BB : F) {
    for (auto &I : BB) {
      if (auto *call = llvm::dyn_cast<llvm::CallInst>(&I)) {
        llvm::Function *callee = call->getCalledFunction();
        if (callee && callee->isIntrinsic()) {
          continue;
        }
        unknownCalls = true;
      }
    }
  }

  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *store = llvm::dyn_cast<llvm::StoreInst>(&I);
      if (!store) {
        continue;
      }

      // Stored value must be an integer addition whose one
      // operand loads from the same address being stored to:
      //   tmp = load A[idx]; r = tmp + delta; store r, A[idx]
      auto *add = llvm::dyn_cast<llvm::BinaryOperator>(
          store->getValueOperand());
      if (!add || add->getOpcode() != llvm::Instruction::Add ||
          !add->getType()->isIntegerTy(64)) {
        continue;
      }

      // V5.13 (BUGS #13): the emitted contract describes parallel
      // loop iterations. A store outside any natural loop has no
      // trip-count evidence and is not a parallel region.
      llvm::Loop *loop = LI.getLoopFor(store->getParent());
      if (!loop) {
        llvm::errs() << "indirect-update: skipping region: store is not "
                        "inside a loop\n";
        continue;
      }
      const unsigned smallTripCount = SE.getSmallConstantTripCount(loop);
      const long long tripCount =
          smallTripCount != 0
              ? static_cast<long long>(smallTripCount)
              : structuralTripCount(loop, loopIVAlloca(loop), F);

      llvm::Value *storePtr = store->getPointerOperand();
      bool loadsFromStorePtr = false;
      for (unsigned op = 0; op < add->getNumOperands(); ++op) {
        if (auto *load = llvm::dyn_cast<llvm::LoadInst>(
                add->getOperand(op))) {
          if (load->getPointerOperand() == storePtr) {
            loadsFromStorePtr = true;
          }
        }
      }
      if (!loadsFromStorePtr) {
        continue;
      }

      // Store address must be a GEP indexed by a loaded value.
      auto *outGep = llvm::dyn_cast<llvm::GetElementPtrInst>(storePtr);
      if (!outGep || outGep->getNumOperands() < 2) {
        continue;
      }
      // V5.9: trace the index expression (not just a bare load)
      // back to an array-element load.
      auto *indexLoad = findIndexLoad(
          outGep->getOperand(outGep->getNumOperands() - 1));
      // V5.4: accept 32-bit and 64-bit index loads.
      if (!indexLoad ||
          !(indexLoad->getType()->isIntegerTy(32) ||
            indexLoad->getType()->isIntegerTy(64))) {
        continue;
      }
      auto *indexGep = llvm::dyn_cast<llvm::GetElementPtrInst>(
          stripCasts(indexLoad->getPointerOperand()));
      if (!indexGep) {
        continue;
      }

      // V5.17 alias policy: same storage is refused; NoAlias is
      // proved disjoint; MayAlias becomes a runtime obligation rather
      // than an unsound compile-time assumption.
      const AliasRelation relation =
          storageRelation(indexGep->getOperand(0), outGep->getOperand(0),
                          indexLoad, store, AA, F);
      if (relation == AliasRelation::SameStorage) {
        llvm::errs() << "indirect-update: skipping region: index and "
                        "output bases may alias\n";
        continue;
      }

      // V5.13 (BUGS #14b): `nsw`/`nuw` make overflow poison, so the
      // IR does not guarantee two's-complement wrapping. Emitting
      // "integer_modular" for such an add would overstate its
      // semantics; refuse the region and let the runtime fall back.
      // (A future stage may model the stronger flag explicitly.)
      if (add->hasNoSignedWrap() || add->hasNoUnsignedWrap()) {
        llvm::errs() << "indirect-update: skipping region: reduction add "
                        "carries nsw/nuw (wrapping unproven)\n";
        continue;
      }

      RegionInfo info;
      info.indexBase = baseName(indexGep->getOperand(0), "index", F);
      info.outputBase = baseName(outGep->getOperand(0), "A", F);
      info.function = &F;
      info.functionName = F.getName().str();
      info.unknownCalls = unknownCalls;
      info.tripCount = tripCount;
      info.indexExpr = classifyIndexExpression(
          indexGep->getOperand(indexGep->getNumOperands() - 1), loop, SE);
      info.indexExpr.iv = "iv";
      info.indexExpr.form = indexExpressionForm(info.indexExpr);
      info.noSignedWrap = add->hasNoSignedWrap();
      info.noUnsignedWrap = add->hasNoUnsignedWrap();
      info.indexOutputAlias = relation == AliasRelation::Disjoint
                                  ? "proved_disjoint"
                                  : "required";
      info.requirementsHash = regionHash(info);

      regions.push_back(info);
    }
  }
}

// Module-level driver: collect regions from every function before
// emitting, so a module with several recognized functions produces one
// document with all of them (BUGS #12/#10 multi-function scoping).
struct IndirectUpdateModulePass
    : public llvm::PassInfoMixin<IndirectUpdateModulePass> {
  llvm::PreservedAnalyses run(llvm::Module &M,
                              llvm::ModuleAnalysisManager &MAM) {
    llvm::FunctionAnalysisManager &FAM =
        MAM.getResult<llvm::FunctionAnalysisManagerModuleProxy>(M)
            .getManager();

    std::vector<RegionInfo> regions;
    for (llvm::Function &F : M) {
      collectFunctionRegions(F, FAM, regions);
    }
    if (regions.empty()) {
      // One contract shape always (V5.17): an empty `regions` array is
      // still a valid document and proves that the pass ran.
      const char *envPath = std::getenv("INDIRECT_UPDATE_REQUIREMENTS_OUT");
      const std::string path =
          envPath ? envPath : "contract_from_llvm.json";
      writeJsonFile(path, unifiedJson(regions, nextRegionId));
      llvm::errs() << "indirect-update: regions=0 wrote=" << path << "\n";
      return llvm::PreservedAnalyses::all();
    }

    const char *envPath = std::getenv("INDIRECT_UPDATE_REQUIREMENTS_OUT");
    const std::string path =
        envPath ? envPath : "contract_from_llvm.json";

    // Deterministic ids in module order; the pass instance is reused
    // across modules in a pipeline, so keep the counter per instance.
    const int firstRegionId = nextRegionId;
    nextRegionId += static_cast<int>(regions.size());
    writeJsonFile(path, unifiedJson(regions, firstRegionId));

    for (size_t i = 0; i < regions.size(); ++i) {
      const RegionInfo &info = regions[i];
      const int regionId = firstRegionId + static_cast<int>(i);
      // Every region gets its own custom-section record; the contents
      // match that region's entry in the unified JSON.
      embedRecord(*info.function, regionId,
                  requirementsJson(regionId, info));

      llvm::errs() << "indirect-update: region_id=" << regionId
                   << " function=" << info.functionName
                   << " index=" << info.indexBase
                   << " output=" << info.outputBase
                   << " reduction=addition(integer_modular)"
                   << " trip_count=" << info.tripCount
                   << " unknown_calls="
                   << (info.unknownCalls ? "true" : "false")
                   << " obligations=[bounded_indices,"
                      "distinct_write_indices(if preferred)]"
                   << " wrote=" << path << "\n";
    }

    return llvm::PreservedAnalyses::all();
  }

private:
  int nextRegionId = 1;
};

bool registerPass(const llvm::StringRef &name,
                  llvm::ModulePassManager &MPM,
                  llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
  if (name == "indirect-update") {
    MPM.addPass(IndirectUpdateModulePass());
    return true;
  }
  return false;
}

void registerPlugin(llvm::PassBuilder &PB) {
  PB.registerPipelineParsingCallback(registerPass);
}

} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo
llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "IndirectUpdatePass", "0.1",
          registerPlugin};
}
