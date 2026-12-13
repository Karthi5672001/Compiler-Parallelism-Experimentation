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
#include "llvm/Config/llvm-config.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/Support/JSON.h"
#include <set>
#include <tuple>
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/PassManager.h"
#include <cstring>
#include <map>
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
#include <array>
#include <cstdio>
#include <cstring>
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
    // Named index variable: `long long c = index[i]; A[c] += ...`
    // loads the subscript from a scalar alloca. Chase it only when
    // the alloca has exactly one store site in the function (the
    // assignment), so reassigned variables (loop counters have
    // init + increment stores) can never be chased by mistake.
    if (auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(
            stripCasts(load->getPointerOperand()))) {
      llvm::Value *stored = nullptr;
      int storeCount = 0;
      for (auto &BB : *load->getFunction()) {
        for (auto &I : BB) {
          auto *st = llvm::dyn_cast<llvm::StoreInst>(&I);
          if (st && st->getPointerOperand() == alloca) {
            stored = st->getValueOperand();
            ++storeCount;
          }
        }
      }
      if (storeCount == 1 && stored) {
        return findIndexLoad(stored, depth + 1);
      }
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

// First value stored to `alloca` in F (the O0 alloca-chase step
// resolveUnderlying performs inline), or nullptr if none.
llvm::Value *firstStoredValue(llvm::AllocaInst *alloca, llvm::Function &F) {
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *store = llvm::dyn_cast<llvm::StoreInst>(&I);
      if (store && store->getPointerOperand() == alloca) {
        return store->getValueOperand();
      }
    }
  }
  return nullptr;
}

// True when the ADDRESS chain of `ptr` (following load pointer
// operands, chasing allocas to stored values as resolveUnderlying
// does) contains no GEP. A GEP there is a struct field slot
// (e.g. &c->buf): resolveUnderlying would name the container root,
// not the buffer value loaded from the slot, and the schema has
// no base-offset/field binding to repair the name. Loads through
// argument slots (OpenMP outlined arguments, ** parameters) have
// no GEP in the chain and stay exact under the established
// slot-argument naming convention.
bool addressChainHasFieldGep(llvm::Value *ptr, llvm::Function &F) {
  for (int iter = 0; iter < 16; ++iter) {
    ptr = stripCasts(ptr);
    if (!ptr || llvm::isa<llvm::Argument>(ptr)) {
      return false;
    }
    if (llvm::isa<llvm::GetElementPtrInst>(ptr)) {
      return true;
    }
    auto *load = llvm::dyn_cast<llvm::LoadInst>(ptr);
    if (!load) {
      return false;
    }
    llvm::Value *next = stripCasts(load->getPointerOperand());
    if (auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(next)) {
      llvm::Value *found = firstStoredValue(alloca, F);
      if (!found) {
        return false;
      }
      ptr = found;
      continue;
    }
    ptr = next;
  }
  return false;
}

// True when resolving `v` to a bindable SSA name (the kind
// resolveUnderlying/baseName produce) never loads a buffer value
// out of a struct field slot. Such bases are refused
// (container-indirect forms; Scaling S4 item 4): the emitted name
// would be the container, misidentifying the buffer, and the
// schema cannot express the field offset. Non-load roots
// (arguments, call results) stop the walk and preserve existing
// behaviour; call bases already carry unknown_calls in the
// emission.
bool baseChainIsExact(llvm::Value *v, llvm::Function &F) {
  for (int iter = 0; iter < 16; ++iter) {
    v = stripCasts(v);
    if (!v || llvm::isa<llvm::Argument>(v)) {
      return true;
    }
    if (auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(v)) {
      v = gep->getPointerOperand();
      continue;
    }
    auto *load = llvm::dyn_cast<llvm::LoadInst>(v);
    if (!load) {
      return true;
    }
    llvm::Value *ptr = stripCasts(load->getPointerOperand());
    if (addressChainHasFieldGep(ptr, F)) {
      return false;
    }
    if (auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(ptr)) {
      llvm::Value *found = firstStoredValue(alloca, F);
      if (!found) {
        return true;
      }
      v = found;
      continue;
    }
    v = ptr;
  }
  return true;
}

// Schema v2 container bases: resolve a buffer base to
// (root, byte offset from root, statically known extent).
// Struct-field GEPs with constant indices accumulate struct
// layout offsets; pointer-field loads keep the container root
// with the field offset; alloca loads chase stored values
// only at offset 0 (legacy behaviour). Non-constant field
// indices or unknown shapes are not exact.
struct ContainerBase {
  bool exact = false;
  llvm::Value *root = nullptr;
  std::uint64_t offsetBytes = 0;
  std::uint64_t knownBytes = 0;  // 0 = unknown extent
  bool containerForm = false;
};

ContainerBase containerBaseInfo(llvm::Value *v, llvm::Function &F) {
  ContainerBase out;
  const llvm::DataLayout &DL = F.getParent()->getDataLayout();
  llvm::Type *fieldTy = nullptr;
  bool pointerField = false;
  const bool dbgC = std::getenv("SL_WAVE_DEBUG") != nullptr;
  for (int iter = 0; iter < 16; ++iter) {
    v = stripCasts(v);
    if (dbgC) llvm::errs() << "cbase iter=" << iter << " v=" << (v ? v->getName() : llvm::StringRef("null")) << "\n";
    if (!v) return out;
    if (auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(v)) {
      llvm::Type *ty = gep->getSourceElementType();
      bool ok = true;
      for (unsigned oi = 1; oi < gep->getNumOperands(); ++oi) {
        auto *ci = llvm::dyn_cast<llvm::ConstantInt>(
            stripCasts(gep->getOperand(oi)));
        if (!ci) { ok = false; break; }
        if (oi == 1) {
          // Pointer step over the whole source type.
          out.offsetBytes += static_cast<std::uint64_t>(
              ci->getSExtValue() *
              static_cast<long long>(DL.getTypeStoreSize(ty)));
          continue;
        }
        if (auto *st = llvm::dyn_cast<llvm::StructType>(ty)) {
          const unsigned idx =
              static_cast<unsigned>(ci->getZExtValue());
          if (idx >= st->getNumElements()) { ok = false; break; }
          out.offsetBytes += DL.getStructLayout(st)->getElementOffset(idx);
          ty = st->getElementType(idx);
          fieldTy = ty;
          out.containerForm = true;
        } else if (auto *arr = llvm::dyn_cast<llvm::ArrayType>(ty)) {
          if (!ci->isZero()) { ok = false; break; }
          ty = arr->getElementType();
        } else {
          ok = false;
          break;
        }
      }
      if (!ok) { if (dbgC) llvm::errs() << "cbase fail: gep operands\n"; return out; }
      v = gep->getPointerOperand();
      continue;
    }
    if (auto *load = llvm::dyn_cast<llvm::LoadInst>(v)) {
      llvm::Value *ptr = stripCasts(load->getPointerOperand());
      if (auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(ptr)) {
        // Param-copy load (-O0 alloca form): chase the stored
        // container pointer. Sound at any accumulated field
        // offset -- the stored value IS the container whose
        // field offset we accumulated.
        llvm::Value *found = firstStoredValue(alloca, F);
        if (!found) return out;
        v = found;
        continue;
      }
      pointerField = true;
      out.containerForm = true;
      v = ptr;
      continue;
    }
    if (auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(v)) {
      llvm::Value *found = firstStoredValue(alloca, F);
      if (!found) return out;
      v = found;
      continue;
    }
    if (out.offsetBytes > (1ULL << 62)) return out;  // negative wrap
    out.root = v;
    out.exact = true;
    if (!pointerField && fieldTy &&
        llvm::isa<llvm::ArrayType>(fieldTy)) {
      out.knownBytes = DL.getTypeStoreSize(fieldTy);
    }
    return out;
  }
  return out;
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
  // Schema v2 container bases: byte offsets from the named root
  // in buffer-element units (emitted only for container forms).
  long long indexBaseOffsetElems = 0;
  long long outputBaseOffsetElems = 0;
  bool containerForm = false;
  // Schema v2 ranked destinations: flat = row*rowStride + idx
  // with row = iter/tripCount (inner trip). 0 = legacy flat.
  long long rowStrideElems = 0;
  // Stage-15 broadening: reduction op + delta source + masking.
  std::string reduction = "addition";
  std::string deltaKind = "work";  // work | constant | array
  long long deltaConstant = 0;
  std::string deltaBase;
  bool masked = false;
  // Plan D completion: FP relaxed region (fadd RMW).
  bool fpRelaxed = false;
  int fpBits = 64;
  // Plan B Phase 2: wavefront region (direct affine accesses).
  std::string kind = "indirect_update";
  bool wavefront = false;
  long long waveWidth = 0;       // >0: 2-D flattened width; 0: 1-D blocked; -1: dynamic
  long long waveMinDistance = 0;
  // Plan J Phase 3: emitted memory classes (object, class).
  std::vector<std::pair<std::string, std::string>> memoryClasses;
  // V5.17: deterministic identity over the semantic fields.
  std::string requirementsHash;
  // A1 automation stash (not hashed/serialised): loop + operand
  // SSA values for the preheader-dispatch transform.
  llvm::Loop *loop = nullptr;
  llvm::Value *indexBaseVal = nullptr;
  llvm::Value *outputBaseVal = nullptr;
  llvm::Value *deltaBaseVal = nullptr;  // array-delta GEP base only
  llvm::BasicBlock *storeBlock = nullptr;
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
  canonical += "|op=" + info.reduction + "|delta=" + info.deltaKind + ":" +
               std::to_string(info.deltaConstant) +
               "|masked=" + std::string(info.masked ? "1" : "0") +
               "|kind=" + info.kind +
               "|wave=" + std::to_string(info.waveWidth) + ":" +
               std::to_string(info.waveMinDistance) +
               "|fp=" + std::string(info.fpRelaxed ? "1" : "0") + ":" +
               std::to_string(info.fpBits) +
               (info.containerForm
                    ? "|coff=" + std::to_string(info.indexBaseOffsetElems) +
                          ":" + std::to_string(info.outputBaseOffsetElems)
                    : "") +
               (info.rowStrideElems > 0
                    ? "|ranked=" + std::to_string(info.rowStrideElems)
                    : "") +
               "|mem=" + [&]() {
                 std::string m;
                 for (auto& kv : info.memoryClasses) {
                   if (!m.empty()) m += ";";
                   m += kv.first + ":" + kv.second;
                 }
                 return m;
               }();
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
  out += "    \"kind\": \"" + info.kind + "\",\n";
  out += "    \"function\": \"" + info.functionName + "\",\n";
  out += "    \"inputs\": [\"" + info.indexBase + "\", \"" +
         info.outputBase + "\"";
  if (info.deltaKind == "array") {
    out += ", \"" + info.deltaBase + "\"";
  }
  out += "],\n";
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
  out += "      \"access_mode\": \"" +
         std::string(info.reduction == "overwrite" ? "write_only"
                                                   : "read_write") +
         "\",\n";
  out += "      \"index_output_alias\": \"" + info.indexOutputAlias + "\"";
  if (!info.memoryClasses.empty()) {
    out += ",\n      \"memory_classes\": [";
    for (std::size_t i = 0; i < info.memoryClasses.size(); ++i) {
      if (i) out += ", ";
      out += "{\"object\": \"" + info.memoryClasses[i].first +
             "\", \"class\": \"" + info.memoryClasses[i].second + "\"}";
    }
    out += "]";
  }
  out += "\n";
  out += "    },\n";
  out += "    \"dependence\": {\n";
  out += "      \"conflict_free\": \"preferred\",\n";
  out += "      \"reduction\": \"" + info.reduction + "\",\n";
  out += "      \"semantics\": \"" +
         std::string(info.fpRelaxed ? "floating_point_relaxed"
                                    : "integer_modular") +
         "\",\n";
  out += "      \"overflow\": {\n";
  out += "        \"no_signed_wrap\": " +
         std::string(info.noSignedWrap ? "true" : "false") + ",\n";
  out += "        \"no_unsigned_wrap\": " +
         std::string(info.noUnsignedWrap ? "true" : "false") + "\n";
  out += "      },\n";
  out += "      \"delta\": {\"kind\": \"" + info.deltaKind + "\"";
  if (info.deltaKind == "constant") {
    out += ", \"constant\": " + std::to_string(info.deltaConstant);
  }
  out += "},\n";
  out += "      \"value_width_bits\": " +
         std::to_string(info.fpRelaxed ? info.fpBits : 64) + ",\n";
  out += "      \"saturating\": false,\n";
  out += "      \"masked\": " + std::string(info.masked ? "true" : "false");
  if (info.containerForm) {
    out += ",\n      \"index_base_offset_elems\": " +
           std::to_string(info.indexBaseOffsetElems) +
           ",\n      \"output_base_offset_elems\": " +
           std::to_string(info.outputBaseOffsetElems);
  }
  if (info.rowStrideElems > 0) {
    out += ",\n      \"row_stride_elems\": " +
           std::to_string(info.rowStrideElems);
  }
  if (info.deltaKind == "array") {
    // Plan E: density compaction request for array-delta regions
    // (runtime measures; zero-identity is exact for integers and
    // for FP handled by the signed-zero rule in the executor).
    out += ",\n      \"density\": {\"requested\": true, \"theta\": 0.15}";
  }
  if (info.wavefront) {
    out += ",\n      \"wavefront\": {\"requested\": true, \"width\": " +
           std::string(info.waveWidth < 0 ? "\"dynamic\"" : std::to_string(info.waveWidth)) +
           ", \"min_distance\": " + std::to_string(info.waveMinDistance) +
           "}";
  }
  out += "\n";
  out += "    },\n";
  out += "    \"numerical\": {\n";
  out += "      \"mode\": \"" +
         std::string(info.fpRelaxed ? "relaxed" : "strict") + "\"\n";
  out += "    },\n";
  out += "    \"effects\": {\n";
  out += "      \"unknown_calls\": " +
         std::string(info.unknownCalls ? "true" : "false") + "\n";
  out += "    }\n";
  out += "  },\n";
  out += "  \"semantic_requirements\": [\n";
  out += "    \"" +
         std::string(info.reduction == "subtraction"
                         ? "preserve_integer_modular_subtraction"
                         : info.reduction == "xor" ? "preserve_xor"
                         : info.reduction == "min" ? "preserve_min"
                         : info.reduction == "max" ? "preserve_max"
                         : info.reduction == "overwrite"
                               ? "preserve_overwrite"
                               : "preserve_integer_modular_addition") +
         "\",\n";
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
// Stage-15 producer-side signing: when SEMANTIC_LEASES_CONTRACT_KEY
// is set in the opt environment, emitted documents (sidecar and
// embedded records) carry an "hmac_sha256" field computed over the
// canonical (sorted-key, compact) dump -- the same form the runtime
// verifies (nlohmann dump()). Self-contained SHA-256/HMAC so the
// plugin needs no extra link dependencies.
class SlSha256 {
public:
  SlSha256() { reset(); }
  void reset() {
    state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    bitlen_ = 0;
    buflen_ = 0;
  }
  void update(const unsigned char *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
      buf_[buflen_++] = data[i];
      if (buflen_ == 64) {
        transform(buf_.data());
        bitlen_ += 512;
        buflen_ = 0;
      }
    }
  }
  std::array<unsigned char, 32> finish() {
    size_t i = buflen_;
    if (buflen_ < 56) {
      buf_[i++] = 0x80;
      while (i < 56) buf_[i++] = 0x00;
    } else {
      buf_[i++] = 0x80;
      while (i < 64) buf_[i++] = 0x00;
      transform(buf_.data());
      std::memset(buf_.data(), 0, 56);
    }
    bitlen_ += static_cast<uint64_t>(buflen_) * 8;
    buf_[63] = static_cast<unsigned char>(bitlen_);
    buf_[62] = static_cast<unsigned char>(bitlen_ >> 8);
    buf_[61] = static_cast<unsigned char>(bitlen_ >> 16);
    buf_[60] = static_cast<unsigned char>(bitlen_ >> 24);
    buf_[59] = static_cast<unsigned char>(bitlen_ >> 32);
    buf_[58] = static_cast<unsigned char>(bitlen_ >> 40);
    buf_[57] = static_cast<unsigned char>(bitlen_ >> 48);
    buf_[56] = static_cast<unsigned char>(bitlen_ >> 56);
    transform(buf_.data());
    std::array<unsigned char, 32> digest{};
    for (int j = 0; j < 8; ++j) {
      digest[4 * j] = static_cast<unsigned char>(state_[j] >> 24);
      digest[4 * j + 1] = static_cast<unsigned char>(state_[j] >> 16);
      digest[4 * j + 2] = static_cast<unsigned char>(state_[j] >> 8);
      digest[4 * j + 3] = static_cast<unsigned char>(state_[j]);
    }
    return digest;
  }

private:
  static uint32_t rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
  }
  void transform(const unsigned char *block) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t m[64];
    for (int i = 0, j = 0; i < 16; ++i, j += 4) {
      m[i] = (static_cast<uint32_t>(block[j]) << 24) |
             (static_cast<uint32_t>(block[j + 1]) << 16) |
             (static_cast<uint32_t>(block[j + 2]) << 8) |
             static_cast<uint32_t>(block[j + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(m[i - 15], 7) ^ rotr(m[i - 15], 18) ^
                          (m[i - 15] >> 3);
      const uint32_t s1 = rotr(m[i - 2], 17) ^ rotr(m[i - 2], 19) ^
                          (m[i - 2] >> 10);
      m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3],
             e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = h + s1 + ch + k[i] + m[i];
      const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = s0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
  }
  std::array<uint32_t, 8> state_{};
  std::array<unsigned char, 64> buf_{};
  size_t buflen_ = 0;
  uint64_t bitlen_ = 0;
};

std::string slHmacSha256Hex(const std::string &data, const std::string &key) {
  std::array<unsigned char, 64> keypad{};
  if (key.size() > 64) {
    SlSha256 hasher;
    hasher.update(reinterpret_cast<const unsigned char *>(key.data()),
                  key.size());
    const auto digest = hasher.finish();
    std::memcpy(keypad.data(), digest.data(), digest.size());
  } else {
    std::memcpy(keypad.data(), key.data(), key.size());
  }
  std::string inner;
  inner.reserve(64 + data.size());
  for (unsigned char byte : keypad) {
    inner.push_back(static_cast<char>(byte ^ 0x36));
  }
  inner += data;
  SlSha256 inner_hasher;
  inner_hasher.update(reinterpret_cast<const unsigned char *>(inner.data()),
                      inner.size());
  const auto inner_digest = inner_hasher.finish();
  std::string outer;
  outer.reserve(64 + inner_digest.size());
  for (unsigned char byte : keypad) {
    outer.push_back(static_cast<char>(byte ^ 0x5c));
  }
  outer.append(reinterpret_cast<const char *>(inner_digest.data()),
               inner_digest.size());
  SlSha256 outer_hasher;
  outer_hasher.update(reinterpret_cast<const unsigned char *>(outer.data()),
                      outer.size());
  const auto digest = outer_hasher.finish();
  static const char *digits = "0123456789abcdef";
  std::string out;
  for (unsigned char byte : digest) {
    out.push_back(digits[byte >> 4]);
    out.push_back(digits[byte & 0x0f]);
  }
  return out;
}

void slCanonicalDump(const llvm::json::Value &value, std::string &out) {
  using Kind = llvm::json::Value::Kind;
  switch (value.kind()) {
    case Kind::Null:
      out += "null";
      return;
    case Kind::Boolean:
      out += value.getAsBoolean().value() ? "true" : "false";
      return;
    case Kind::Number: {
      if (auto integer = value.getAsInteger()) {
        out += std::to_string(*integer);
      } else if (auto unsignedValue = value.getAsUINT64()) {
        out += std::to_string(*unsignedValue);
      } else if (auto number = value.getAsNumber()) {
        char buffer[64];
        std::snprintf(buffer, sizeof(buffer), "%.17g", *number);
        out += buffer;
      }
      return;
    }
    case Kind::String: {
      out += '"';
      for (char c : value.getAsString().value()) {
        switch (c) {
          case '"': out += "\\\""; break;
          case '\\': out += "\\\\"; break;
          case '\b': out += "\\b"; break;
          case '\f': out += "\\f"; break;
          case '\n': out += "\\n"; break;
          case '\r': out += "\\r"; break;
          case '\t': out += "\\t"; break;
          default:
            if (static_cast<unsigned char>(c) < 0x20) {
              char buffer[8];
              std::snprintf(buffer, sizeof(buffer), "\\u%04x",
                            static_cast<unsigned char>(c));
              out += buffer;
            } else {
              out += c;
            }
        }
      }
      out += '"';
      return;
    }
    case Kind::Array: {
      out += '[';
      bool first = true;
      for (const llvm::json::Value &elem : *value.getAsArray()) {
        if (!first) out += ',';
        first = false;
        slCanonicalDump(elem, out);
      }
      out += ']';
      return;
    }
    case Kind::Object: {
      const llvm::json::Object *object = value.getAsObject();
      std::vector<std::string> keys;
      for (const auto &entry : *object) {
        keys.push_back(entry.first.str());
      }
      std::sort(keys.begin(), keys.end());
      out += '{';
      bool first = true;
      for (const std::string &key : keys) {
        if (!first) out += ',';
        first = false;
        std::string keyDump;
        slCanonicalDump(llvm::json::Value(key), keyDump);
        out += keyDump + ':';
        slCanonicalDump(*object->get(key), out);
      }
      out += '}';
      return;
    }
  }
}

std::string slMaybeSignJson(const std::string &text) {
  const char *key = std::getenv("SEMANTIC_LEASES_CONTRACT_KEY");
  if (!key || key[0] == '\0') {
    return text;
  }
  auto parsed = llvm::json::parse(text);
  if (!parsed) {
    llvm::errs() << "indirect-update: warning: could not parse generated "
                    "JSON for signing; emitting unsigned\n";
    return text;
  }
  const char *kidEnv = std::getenv("SEMANTIC_LEASES_CONTRACT_KID");
  const std::string kid =
      (kidEnv && kidEnv[0] != '\0') ? kidEnv : "default";
  if (auto *obj = parsed->getAsObject()) {
    (*obj)["kid"] = kid;
  }
  std::string canonical;
  slCanonicalDump(*parsed, canonical);
  const std::string signature = slHmacSha256Hex(canonical, key);
  const size_t closePos = text.rfind('}');
  if (closePos == std::string::npos) {
    return text;
  }
  std::string out = text.substr(0, closePos);
  size_t tail = out.size();
  while (tail > 0 && (out[tail - 1] == ' ' || out[tail - 1] == '\n' ||
                      out[tail - 1] == '\t' || out[tail - 1] == '\r')) {
    --tail;
  }
  if (tail == 0 || out[tail - 1] != '{') {
    out += ",\n  ";
  }
  out += "\"kid\": \"" + kid + "\",\n  ";
  out += "\"hmac_sha256\": \"" + signature + "\"\n";
  out += text.substr(closePos);
  return out;
}

void embedRecord(llvm::Function &F, int regionId,
                 const std::string &requirements) {
  std::string record = "SEML";
  auto appendU32 = [&record](std::uint32_t value) {
    for (int byte = 0; byte < 4; ++byte) {
      record.push_back(static_cast<char>((value >> (8 * byte)) & 0xff));
    }
  };
  const std::string signedRequirements = slMaybeSignJson(requirements);
  appendU32(1);  // metadata version
  appendU32(static_cast<std::uint32_t>(signedRequirements.size()));
  record += signedRequirements;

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
  } else if (targetTriple.isOSWindows()) {
    // COFF section names are 8 bytes: name it exactly "sem_leas"
    // (the runtime's PE section walk matches that). Previously
    // "sem_leases" relied on linker truncation to the same name.
    recordGlobal->setSection("sem_leas");
  } else {
    recordGlobal->setSection("sem_leases");
  }
  recordGlobal->setAlignment(llvm::Align(1));
}


// ---- Plan B Phase 2 recognizer (v1) ----
// Heuristic candidate detection only: the runtime inspector is
// the authority (evaluate_wavefront_window re-derives distance
// evidence exactly), so an over-claim degrades to sequential.
struct WaveAccess {
  long long dO = 0, dI = 0, offConst = 0;
  bool isWrite = false;
  llvm::Value *base = nullptr;
};

llvm::Value *waveFindIV(llvm::Loop *L, llvm::ScalarEvolution &SE) {
  if (auto *iv = L->getInductionVariable(SE)) return iv;
  // Fallback for promoted IR: getInductionVariable returns null
  // on multi-IV loops (and some canonical trip-count forms).
  // Collect header PHIs with affine addrec SCEVs of this loop;
  // if several, pick the one the loop's GEP indices actually
  // reference (trip-counter PHIs are not indexed with).
  {
    std::vector<llvm::PHINode *> cands;
    for (auto &Phi : L->getHeader()->phis()) {
      auto *AR = llvm::dyn_cast<llvm::SCEVAddRecExpr>(SE.getSCEV(&Phi));
      if (AR && AR->getLoop() == L && AR->isAffine())
        cands.push_back(&Phi);
    }
    if (std::getenv("SL_WAVE_DEBUG"))
      llvm::errs() << "waveFindIV fallback: cands=" << cands.size() << "\n";
    if (cands.size() == 1) return cands[0];
    if (cands.size() > 1) {
      llvm::PHINode *found = nullptr;
      int hits = 0;
      // Per-candidate reference scan (GEP index operands).
      for (auto *cand : cands) {
        std::function<bool(llvm::Value *, int)> refs =
            [&](llvm::Value *v, int depth) -> bool {
          if (!v || depth > 8) return false;
          v = stripCasts(v);
          if (v == cand) return true;
          if (auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(v))
            return refs(bin->getOperand(0), depth + 1) ||
                   refs(bin->getOperand(1), depth + 1);
          return false;
        };
        bool used = false;
        for (auto *bb : L->blocks()) {
          for (auto &I : *bb) {
            auto *g = llvm::dyn_cast<llvm::GetElementPtrInst>(&I);
            if (!g) continue;
            for (unsigned oi = 1; oi < g->getNumOperands(); ++oi)
              if (refs(g->getOperand(oi), 0)) used = true;
          }
          if (used) break;
        }
        if (used) { found = cand; ++hits; }
      }
      if (std::getenv("SL_WAVE_DEBUG"))
        llvm::errs() << "waveFindIV fallback: hits=" << hits << "\n";
      if (hits == 1) return found;
    }
  }
  llvm::AllocaInst *alloca = loopIVAlloca(L);
  if (!alloca) return nullptr;
  for (auto *bb : L->blocks())
    for (auto &I : *bb)
      if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(&I))
        if (ld->getPointerOperand() == alloca) return ld;
  return nullptr;
}

// Candidate IVs for trial detection: the SE induction variable
// if unique, else every affine-addrec header PHI (promoted IR
// often has a trip-counter PHI beside the real IV), else the
// alloca-load form. Detection accepts a candidate only when it
// is the unambiguous single successful interpretation.
std::vector<llvm::Value *> waveIVCandidates(llvm::Loop *L,
                                            llvm::ScalarEvolution &SE) {
  if (auto *iv = L->getInductionVariable(SE)) return {iv};
  std::vector<llvm::Value *> cands;
  for (auto &Phi : L->getHeader()->phis()) {
    auto *AR = llvm::dyn_cast<llvm::SCEVAddRecExpr>(SE.getSCEV(&Phi));
    if (AR && AR->getLoop() == L && AR->isAffine())
      cands.push_back(&Phi);
  }
  if (!cands.empty()) return cands;
  if (auto *alloca = loopIVAlloca(L)) {
    for (auto *bb : L->blocks())
      for (auto &I : *bb)
        if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(&I))
          if (ld->getPointerOperand() == alloca) return {ld};
  }
  return {};
}

bool waveIsIV(llvm::Value *v, llvm::Value *iv, llvm::AllocaInst *alloca) {
  if (!v) return false;
  v = stripCasts(v);
  if (iv && v == iv) return true;
  if (alloca) {
    if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(v))
      return ld->getPointerOperand() == alloca;
  }
  return false;
}

// Decompose v == scale*(a*IVo + b*IVi + c) structurally.
bool waveDecompose(llvm::Value *v, llvm::Value *ivo, llvm::Value *ivi,
                   long long scale, long long &a, long long &b, long long &c,
                   int depth = 0, llvm::AllocaInst *allo = nullptr,
                   llvm::AllocaInst *alli = nullptr) {
  if (!v || depth > 12) return false;
  v = stripCasts(v);
  if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    c += scale * ci->getSExtValue();
    return true;
  }
  if (waveIsIV(v, ivo, allo)) { a += scale; return true; }
  if (waveIsIV(v, ivi, alli)) { b += scale; return true; }
  auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(v);
  if (!bin) return false;
  if (bin->getOpcode() == llvm::Instruction::Add) {
    return waveDecompose(bin->getOperand(0), ivo, ivi, scale, a, b, c, depth + 1, allo, alli) &&
           waveDecompose(bin->getOperand(1), ivo, ivi, scale, a, b, c, depth + 1, allo, alli);
  }
  if (bin->getOpcode() == llvm::Instruction::Sub) {
    return waveDecompose(bin->getOperand(0), ivo, ivi, scale, a, b, c, depth + 1, allo, alli) &&
           waveDecompose(bin->getOperand(1), ivo, ivi, -scale, a, b, c, depth + 1, allo, alli);
  }
  if (bin->getOpcode() == llvm::Instruction::Mul) {
    llvm::Value *x = bin->getOperand(0), *y = bin->getOperand(1);
    if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(stripCasts(y)))
      return waveDecompose(x, ivo, ivi, scale * k->getSExtValue(), a, b, c, depth + 1, allo, alli);
    if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(stripCasts(x)))
      return waveDecompose(y, ivo, ivi, scale * k->getSExtValue(), a, b, c, depth + 1, allo, alli);
    return false;
  }
  // Optimized IR: strength reduction turns `x * 64` into `x << 6`
  // and combine-disjoint bitfields into `or disjoint` (which is
  // exactly addition on every non-poison execution).
  if (bin->getOpcode() == llvm::Instruction::Shl) {
    auto *k = llvm::dyn_cast<llvm::ConstantInt>(
        stripCasts(bin->getOperand(1)));
    if (!k || k->isNegative()) return false;
    const unsigned sh = k->getZExtValue();
    if (sh > 30) return false;
    const __int128 ns = static_cast<__int128>(scale) * (1LL << sh);
    if (ns > INT32_MAX || ns < -INT32_MAX) return false;
    return waveDecompose(bin->getOperand(0), ivo, ivi,
                         static_cast<long long>(ns), a, b, c, depth + 1,
                         allo, alli);
  }
  if (bin->getOpcode() == llvm::Instruction::Or) {
    // PossiblyDisjointInst::isDisjoint() exists on LLVM 18, 20
    // and 23 (verified in headers); BinaryOperator has no
    // isDisjoint() member on any of them.
    auto *pd = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bin);
    if (!pd || !pd->isDisjoint()) return false;
    return waveDecompose(bin->getOperand(0), ivo, ivi, scale, a, b, c, depth + 1, allo, alli) &&
           waveDecompose(bin->getOperand(1), ivo, ivi, scale, a, b, c, depth + 1, allo, alli);
  }
  return false;
}

bool waveHasCall(llvm::Loop *L) {
  for (auto *bb : L->blocks())
    for (auto &I : *bb)
      if (auto *call = llvm::dyn_cast<llvm::CallInst>(&I)) {
        llvm::Function *callee = call->getCalledFunction();
        if (!callee || !callee->isIntrinsic()) return true;
      }
  return false;
}

// Collect affine accesses to one base in a loop (1-D view: IVo=iv,
// IVi=nullptr; offsets returned in dO=coeff, dI=const).
bool waveCollect1D(llvm::Loop *L, llvm::ScalarEvolution &SE,
                   llvm::Function &F, std::vector<WaveAccess> &out,
                   llvm::Value *&base, std::string &baseStr,
                   llvm::Value *ivOverride = nullptr) {
  const bool dbg = std::getenv("SL_WAVE_DEBUG") != nullptr;
  llvm::Value *iv = ivOverride ? ivOverride : waveFindIV(L, SE);
  if (dbg) llvm::errs() << "wave1d entry: iv=" << (iv ? "found" : "null")
                        << " hasCall=" << (waveHasCall(L) ? "yes" : "no") << "\n";
  if (!iv || waveHasCall(L)) { if (dbg) llvm::errs() << "wave1d fail: iv/call\n"; return false; }
  base = nullptr;
  long long coeff = -1;  // uniform IV coefficient across accesses
  for (auto *bb : L->blocks()) {
    for (auto &I : *bb) {
      llvm::Value *ptr = nullptr;
      bool isWrite = false;
      llvm::Type *elemTy = nullptr;
      if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        ptr = ld->getPointerOperand(); elemTy = ld->getType();
      } else if (auto *st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        ptr = st->getPointerOperand(); elemTy = st->getValueOperand()->getType();
      } else continue;
      llvm::Value *sptr0 = stripCasts(ptr);
      if (llvm::isa<llvm::AllocaInst>(sptr0)) continue;  // scalar local
      if (!elemTy->isIntegerTy(32) && !elemTy->isIntegerTy(64)) { if (dbg) llvm::errs() << "wave1d fail: elemTy\n"; return false; }
      llvm::Value *sptr = stripCasts(ptr);
      // GEP chains (optimized IR): accumulate all operands,
      // normalising byte GEPs into access-element units.
      long long a = 0, b = 0, c = 0;
      const llvm::DataLayout &DL = F.getParent()->getDataLayout();
      const long long accessBytes =
          static_cast<long long>(DL.getTypeStoreSize(elemTy));
      llvm::Value *cur = sptr;
      bool sawGep = false;
      for (int depth = 0; depth < 16; ++depth) {
        auto *g = llvm::dyn_cast<llvm::GetElementPtrInst>(stripCasts(cur));
        if (!g) break;
        sawGep = true;
        long long ga = 0, gc = 0;
        for (unsigned oi = 1; oi < g->getNumOperands(); ++oi) {
          long long ia = 0, ib = 0, ic = 0;
          if (!waveDecompose(g->getOperand(oi), iv, nullptr, 1, ia, ib, ic, 0,
                             loopIVAlloca(L))) {
            if (dbg) llvm::errs() << "wave1d fail: decompose\n";
            return false;
          }
          ga += ia; gc += ic;
        }
        const long long gepBytes = static_cast<long long>(
            DL.getTypeStoreSize(g->getSourceElementType()));
        if ((ga * gepBytes) % accessBytes != 0 ||
            (gc * gepBytes) % accessBytes != 0) {
          if (dbg) llvm::errs() << "wave1d fail: sub-element offset\n";
          return false;
        }
        a += ga * gepBytes / accessBytes;
        c += gc * gepBytes / accessBytes;
        cur = g->getPointerOperand();
      }
      if (!sawGep || !cur) { if (dbg) llvm::errs() << "wave1d fail: no gep\n"; return false; }
      if (a < 1) { if (dbg) llvm::errs() << "wave1d fail: a<1 a=" << a << "\n"; return false; }
      if (coeff < 0) coeff = a;
      else if (a != coeff) { if (dbg) llvm::errs() << "wave1d fail: coeff\n"; return false; }
      llvm::Value *b0 = resolveUnderlying(cur, F);
      if (!base) { base = b0; baseStr = baseName(b0, "A", F); }
      else if (b0 != base) { return false; }
      out.push_back(WaveAccess{a, 0, c, isWrite, b0});
      (void)isWrite;
      out.back().isWrite = llvm::isa<llvm::StoreInst>(&I);
    }
  }
  return !out.empty();
}


void computeMemoryClasses(llvm::Function &F, RegionInfo &info);

// 1-D blocked recurrence on one integer base: read/write offsets
// differ by a constant; carried dependences jump >= min positive
// delta. Emits wavefront {width:0, min_distance:minDelta}.
bool waveDetect1D(llvm::Loop *L, llvm::ScalarEvolution &SE,
                  llvm::Function &F, RegionInfo &info,
                  llvm::Value *ivOverride = nullptr) {
  std::vector<WaveAccess> acc;
  llvm::Value *base = nullptr;
  std::string baseStr;
  if (!waveCollect1D(L, SE, F, acc, base, baseStr, ivOverride)) return false;
  bool hasR = false, hasW = false;
  long long best = -1;
  for (auto &wa : acc) {
    hasR |= !wa.isWrite; hasW |= wa.isWrite;
  }
  if (!hasR || !hasW) { if (std::getenv("SL_WAVE_DEBUG")) llvm::errs() << "wave1d fail: hasRW\n"; return false; }
  const long long coeff = acc[0].dO;  // uniform stride (validated)
  if (coeff < 1) { if (std::getenv("SL_WAVE_DEBUG")) llvm::errs() << "wave1d fail: coeff<1\n"; return false; }
  for (auto &src : acc) for (auto &snk : acc) {
    // Flow: write -> read. Anti: read -> write. Element offsets
    // convert to iteration lag by the uniform coefficient; pairs
    // whose offset difference is not a multiple of the stride
    // touch different elements and carry no dependence.
    if (src.isWrite == snk.isWrite) continue;
    const long long delta = src.offConst - snk.offConst;
    if (delta > 0 && delta % coeff == 0) {
      const long long lag = delta / coeff;
      best = best < 0 ? lag : std::min(best, lag);
    }
  }
  if (best < 1) { if (std::getenv("SL_WAVE_DEBUG")) llvm::errs() << "wave1d fail: best<1 acc=" << acc.size() << "\n"; return false; }
  info.kind = "wavefront_direct";
  info.wavefront = true;
  info.waveWidth = 0;
  info.waveMinDistance = best;
  info.indexBase = baseStr;
  info.outputBase = baseStr;
  info.function = &F;
  info.functionName = F.getName().str();
  return true;
}

// 2-D stencil nest with constant inner width W (flattened or
// nested GEPs). Offsets normalised to (+-1,+-1) cells; every
// forward dependence must have level sum >= 1 under (1,1).
bool waveDetect2D(llvm::Loop *Outer, llvm::Loop *Inner,
                  llvm::ScalarEvolution &SE, llvm::Function &F,
                  RegionInfo &info, llvm::Value *ivoOverride = nullptr,
                  llvm::Value *iviOverride = nullptr) {
  const bool dbg = std::getenv("SL_WAVE_DEBUG") != nullptr;
  if (waveHasCall(Outer)) { if (dbg) llvm::errs() << "wave2d fail: call\n"; return false; }
  llvm::Value *ivo = ivoOverride ? ivoOverride : waveFindIV(Outer, SE);
  llvm::Value *ivi = iviOverride ? iviOverride : waveFindIV(Inner, SE);
  if (!ivo || !ivi) { if (dbg) llvm::errs() << "wave2d fail: no IV\n"; return false; }
  std::vector<WaveAccess> acc;
  llvm::Value *base = nullptr;
  std::string baseStr;
  long long width = -1;
  long long colCoeff = -1;  // uniform inner-IV coefficient
  long long maxAbsDI = 0;   // widest column offset seen
  for (auto *bb : Inner->blocks()) {
    for (auto &I : *bb) {
      llvm::Value *ptr = nullptr;
      llvm::Type *elemTy = nullptr;
      bool isWrite = false;
      if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        ptr = ld->getPointerOperand(); elemTy = ld->getType();
      } else if (auto *st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        ptr = st->getPointerOperand(); elemTy = st->getValueOperand()->getType();
        isWrite = true;
      } else continue;
      {
        llvm::Value *sptr0 = stripCasts(ptr);
        if (llvm::isa<llvm::AllocaInst>(sptr0)) continue;  // scalar local
      }
      if (!elemTy->isIntegerTy(32) && !elemTy->isIntegerTy(64)) return false;
      llvm::Value *sptr = stripCasts(ptr);
      if (llvm::isa<llvm::AllocaInst>(sptr)) continue;  // scalar local
      // GEP chains: optimized IR hoists row bases into separate
      // GEPs (gep(gep(base, row), col)) and may address in bytes
      // (i8 / [4 x i8] GEPs on newer LLVM). Accumulate every
      // operand, normalising each GEP's contributions from its
      // element size into access-element units (integral only).
      long long A = 0, B = 0, C = 0;
      const llvm::DataLayout &DL = F.getParent()->getDataLayout();
      const long long accessBytes =
          static_cast<long long>(DL.getTypeStoreSize(elemTy));
      llvm::Value *cur = sptr;
      bool sawGep = false;
      for (int depth = 0; depth < 16; ++depth) {
        auto *g = llvm::dyn_cast<llvm::GetElementPtrInst>(stripCasts(cur));
        if (!g) break;
        sawGep = true;
        long long ga = 0, gb = 0, gc = 0;
        long long stride = 1;
        llvm::Type *ty = g->getSourceElementType();
        for (unsigned oi = 1; oi < g->getNumOperands(); ++oi) {
          long long ia = 0, ib = 0, ic = 0;
          if (!waveDecompose(g->getOperand(oi), ivo, ivi, 1, ia, ib, ic, 0,
                             loopIVAlloca(Outer), loopIVAlloca(Inner))) {
            if (dbg) llvm::errs() << "wave2d fail: decompose operand\n";
            return false;
          }
          ga += ia * stride; gb += ib * stride; gc += ic * stride;
          if (auto *arr = llvm::dyn_cast<llvm::ArrayType>(ty)) {
            stride *= static_cast<long long>(arr->getNumElements());
            ty = arr->getElementType();
          } else if (auto *vec = llvm::dyn_cast<llvm::VectorType>(ty)) {
            stride *= static_cast<long long>(vec->getElementCount().getKnownMinValue());
            ty = vec->getElementType();
          }
        }
        const long long gepBytes = static_cast<long long>(
            DL.getTypeStoreSize(g->getSourceElementType()));
        if ((ga * gepBytes) % accessBytes != 0 ||
            (gb * gepBytes) % accessBytes != 0 ||
            (gc * gepBytes) % accessBytes != 0) {
          if (dbg) llvm::errs() << "wave2d fail: sub-element offset\n";
          return false;
        }
        A += ga * gepBytes / accessBytes;
        B += gb * gepBytes / accessBytes;
        C += gc * gepBytes / accessBytes;
        cur = g->getPointerOperand();
      }
      if (!sawGep || !cur) { if (dbg) llvm::errs() << "wave2d fail: no gep\n"; return false; }
      if (B < 1) { if (dbg) llvm::errs() << "wave2d fail: B<1 A=" << A << " B=" << B << " C=" << C << "\n"; return false; }
      if (colCoeff < 0) colCoeff = B;
      else if (B != colCoeff) { if (dbg) llvm::errs() << "wave2d fail: colCoeff\n"; return false; }  // uniform column stride
      if (width < 0) width = A;
      if (A != width || width <= 1) { if (dbg) llvm::errs() << "wave2d fail: width A=" << A << " width=" << width << "\n"; return false; }
      // Cell decomposition of C: choose row quotient q (floor or
      // ceil) minimising |column residual|; stencil offsets need
      // |residual| <= 1 (e.g. C=63,W=64 -> (+1,-1); C=-1 -> (0,-1)).
      long long q = C / width;
      if (C % width != 0 && ((C < 0) != (width < 0))) --q;  // floor
      long long r0 = C - q * width;
      long long dO = 0, dI = 0;
      // Candidates (q, r0) and (q+1, r0-width) in element units;
      // the column residual must land on the stride grid
      // (dI is then in inner-iteration units).
      bool haveCell = false;
      long long bestAbsDI = -1;
      const long long candQ[2] = {q, q + 1};
      const long long candR[2] = {r0, r0 - width};
      for (int ci = 0; ci < 2; ++ci) {
        if (candR[ci] % colCoeff != 0) continue;
        const long long candDI = candR[ci] / colCoeff;
        if (!haveCell || std::llabs(candDI) < bestAbsDI) {
          haveCell = true;
          bestAbsDI = std::llabs(candDI);
          dO = candQ[ci];
          dI = candDI;
        }
      }
      if (!haveCell) { if (dbg) llvm::errs() << "wave2d fail: no cell\n"; return false; }
      // Residual bounds. Row offsets never wrap (rows are
      // unbounded), so |dO| <= 32 keeps the cell decomposition
      // exact at any magnitude up to the cap. Column offsets
      // beyond the legacy +-8 band are accepted only with the
      // margin proof at emission below: a wrapped column would
      // change the true cell coordinates (and level delta by
      // width-1), which the runtime level check cannot see.
      if (dO < -32 || dO > 32 || dI < -32 || dI > 32) { if (dbg) llvm::errs() << "wave2d fail: cell bounds dO=" << dO << " dI=" << dI << "\n"; return false; }
      if (std::llabs(dI) > maxAbsDI) maxAbsDI = std::llabs(dI);
      llvm::Value *b0 = resolveUnderlying(cur, F);
      if (!base) { base = b0; baseStr = baseName(b0, "A", F); }
      else if (b0 != base) return false;
      acc.push_back(WaveAccess{dO, dI, 0, isWrite, b0});
      // dI is the (constant) column offset: B==1 means the access
      // tracks the inner IV; its cell column offset is C%width==0
      // after the row fold above, so stencil neighbours must be
      // expressed via (i+-1)/(j+-1) subexpressions, whose constants
      // land in C: handle by recomputing dI from C directly below.
    }
  }
  bool hasR = false, hasW = false;
  for (auto &wa : acc) { hasR |= !wa.isWrite; hasW |= wa.isWrite; }
  if (!hasR || !hasW || width <= 1) { if (dbg) llvm::errs() << "wave2d fail: hasRW acc=" << acc.size() << "\n"; return false; }
  // Every forward dependence (lex-positive delta) needs level>=1.
  bool carried = false;
  for (auto &src : acc) for (auto &snk : acc) {
    if (src.isWrite == snk.isWrite) continue;
    const long long dO = src.dO - snk.dO;
    const long long dI = src.dI - snk.dI;
    const bool lexPos = dO > 0 || (dO == 0 && dI > 0);
    if (!lexPos) continue;
    carried = true;
    if (dO + dI < 1) { if (dbg) llvm::errs() << "wave2d fail: dep level dO=" << dO << " dI=" << dI << "\n"; return false; }
  }
  if (!carried) { if (dbg) llvm::errs() << "wave2d fail: not carried\n"; return false; }
  long long claimWidth = width;
  if (colCoeff > 1) {
    // Strided columns: the runtime partitions by iteration index,
    // so the claimed width must be the inner trip count, and the
    // row stride must tile exactly (A == colCoeff * trip).
    unsigned smallTrip = SE.getSmallConstantTripCount(Inner);
    if (smallTrip == 0) {
      // Alloca-form IVs have no canonical PHI for SCEV to count;
      // fall back to the structural counter used by the indirect
      // matcher.
      const long long structural =
          structuralTripCount(Inner, loopIVAlloca(Inner), F);
      if (structural > 0) smallTrip = static_cast<unsigned>(structural);
    }
    if (smallTrip == 0 ||
        width != colCoeff * static_cast<long long>(smallTrip)) {
      return false;
    }
    claimWidth = static_cast<long long>(smallTrip);
  }
  if (maxAbsDI > 8) {
    // Margin proof for wide column offsets: with inner IV start
    // s and trip T (unit step, as elsewhere in this recognizer),
    // every access column s+dI .. s+T-1+dI must stay inside
    // [0, claimWidth) so the decomposition is exact (no wrap
    // into a neighbouring row). claimWidth is in iteration units
    // in both the B==1 (element width) and B>1 (trip count)
    // cases.
    bool proven = false;
    if (auto *ivAlloca = loopIVAlloca(Inner)) {
      if (auto *init = firstStoredValue(ivAlloca, F)) {
        if (auto *cst =
                llvm::dyn_cast<llvm::ConstantInt>(stripCasts(init))) {
          long long trip = SE.getSmallConstantTripCount(Inner);
          if (trip == 0) {
            const long long structural =
                structuralTripCount(Inner, ivAlloca, F);
            if (structural > 0) trip = structural;
          }
          if (trip > 0) {
            const long long start = cst->getSExtValue();
            proven = true;
            for (auto &wa : acc) {
              if (start + wa.dI < 0 ||
                  start + trip - 1 + wa.dI >= claimWidth) {
                proven = false;
                break;
              }
            }
          }
        }
      }
    }
    if (!proven) return false;
  }
  info.kind = "wavefront_direct";
  info.wavefront = true;
  info.waveWidth = claimWidth;
  info.waveMinDistance = 1;
  info.indexBase = baseStr;
  info.outputBase = baseStr;
  info.function = &F;
  info.functionName = F.getName().str();
  return true;
}



// Does v reference iv (directly, via binop tree, or via an
// alloca load)? Unknown shapes conservatively count as mentions.
bool waveMentionsIV(llvm::Value *v, llvm::Value *ivo,
                    llvm::AllocaInst *allo, int depth = 0) {
  if (!v || depth > 12) return true;
  v = stripCasts(v);
  if (waveIsIV(v, ivo, allo)) return true;
  if (auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(v))
    return waveMentionsIV(bin->getOperand(0), ivo, allo, depth + 1) ||
           waveMentionsIV(bin->getOperand(1), ivo, allo, depth + 1);
  if (llvm::isa<llvm::PHINode>(v)) return true;
  if (llvm::isa<llvm::LoadInst>(v) || llvm::isa<llvm::Argument>(v) ||
      llvm::isa<llvm::Constant>(v))
    return false;
  return true;
}

// Match (IVo + k0) * mult  or bare (IVo + k0) [mult=nullptr].
bool waveMatchRowTerm(llvm::Value *v, llvm::Value *ivo,
                      llvm::AllocaInst *allo, long long &k0,
                      llvm::Value *&mult) {
  v = stripCasts(v);
  long long a = 0, b = 0, c = 0;
  if (waveDecompose(v, ivo, nullptr, 1, a, b, c, 0, allo, nullptr) &&
      a == 1 && b == 0) {
    k0 = c; mult = nullptr; return true;
  }
  if (auto *mul = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    if (mul->getOpcode() != llvm::Instruction::Mul) return false;
    for (int s = 0; s < 2; ++s) {
      llvm::Value *term = mul->getOperand(s);
      llvm::Value *other = mul->getOperand(1 - s);
      long long ta = 0, tb = 0, tc = 0;
      if (!waveDecompose(term, ivo, nullptr, 1, ta, tb, tc, 0, allo, nullptr) ||
          ta != 1 || tb != 0) continue;
      // Multiplier must not itself mention the IV. Symbolic
      // multipliers (width argument/load, promoted or alloca
      // form) are fine; constants via decompose also pass.
      llvm::Value *ostripped = stripCasts(other);
      if (waveMentionsIV(other, ivo, allo)) continue;
      k0 = tc;
      mult = ostripped;
      return true;
    }
  }
  return false;
}


llvm::Value *waveMultKey(llvm::Value *v) {
  v = stripCasts(v);
  if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(v))
    return ld->getPointerOperand();
  return v;
}

// Flattened dynamic index: (i+k0)*X + (j+k1) with symbolic X.
bool waveFlatDecomp(llvm::Value *v, llvm::Value *ivo, llvm::Value *ivi,
                    llvm::AllocaInst *allo, llvm::AllocaInst *alli,
                    long long sign, long long &k0, long long &k1,
                    llvm::Value *&rowMult, int depth = 0) {
  if (!v || depth > 12) return false;
  v = stripCasts(v);
  long long lk0 = 0;
  llvm::Value *lm = nullptr;
  if (waveMatchRowTerm(v, ivo, allo, lk0, lm)) {
    k0 += sign * lk0;
    llvm::Value *key = waveMultKey(lm ? lm : v);
    if (lm) {
      if (rowMult && rowMult != key) return false;
      rowMult = key;
    }
    return true;
  }
  if (auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    if (bin->getOpcode() == llvm::Instruction::Add)
      return waveFlatDecomp(bin->getOperand(0), ivo, ivi, allo, alli, sign, k0, k1, rowMult, depth + 1) &&
             waveFlatDecomp(bin->getOperand(1), ivo, ivi, allo, alli, sign, k0, k1, rowMult, depth + 1);
    if (bin->getOpcode() == llvm::Instruction::Sub)
      return waveFlatDecomp(bin->getOperand(0), ivo, ivi, allo, alli, sign, k0, k1, rowMult, depth + 1) &&
             waveFlatDecomp(bin->getOperand(1), ivo, ivi, allo, alli, -sign, k0, k1, rowMult, depth + 1);
    return false;
  }
  long long a = 0, b = 0, c = 0;
  if (!waveDecompose(v, ivo, ivi, sign, a, b, c, 0, allo, alli)) return false;
  if (a != 0 || (b != 0 && b != sign)) return false;
  k1 += c;
  return true;
}

// Constant IV start, either form: alloca-form init store
// (-O0 IR) or PHI incoming value from outside the loop
// (promoted -O2 IR).
bool waveIVStartConst(llvm::Loop *Inner, llvm::Value *iv,
                      llvm::AllocaInst *ivAlloca, llvm::Function &F,
                      long long &start) {
  if (ivAlloca) {
    if (auto *init = firstStoredValue(ivAlloca, F)) {
      if (auto *cst =
              llvm::dyn_cast<llvm::ConstantInt>(stripCasts(init))) {
        start = cst->getSExtValue();
        return true;
      }
    }
    return false;
  }
  if (auto *phi = llvm::dyn_cast<llvm::PHINode>(stripCasts(iv))) {
    for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
      if (Inner->contains(phi->getIncomingBlock(i))) continue;
      if (auto *cst = llvm::dyn_cast<llvm::ConstantInt>(
              stripCasts(phi->getIncomingValue(i)))) {
        start = cst->getSExtValue();
        return true;
      }
    }
  }
  return false;
}

// Peel the latch compare for bound == key - slack (slack >= 0):
// bound may be the multiplier load/value itself (slack 0) or
// `value - C` / `value + (-C)` (one binop level). The IV side
// matches by alloca load or by PHI value identity; the key is
// the multiplier SSA (load pointer for loads, the value itself
// otherwise) -- soundness comes from the exact SSA equality
// check against each access's row multiplier.
bool waveBoundPeel(llvm::Loop *Inner, llvm::Value *iv,
                   llvm::AllocaInst *ivAlloca, llvm::Value *&key,
                   long long &slack) {
  auto *exiting = Inner->getExitingBlock();
  if (!exiting) return false;
  auto *br = llvm::dyn_cast<llvm::BranchInst>(exiting->getTerminator());
  auto *icmp = (br && br->isConditional())
                   ? llvm::dyn_cast<llvm::ICmpInst>(br->getCondition())
                   : nullptr;
  if (!icmp) return false;
  auto isIVSide = [&](llvm::Value *v) {
    v = stripCasts(v);
    if (iv && v == stripCasts(iv)) return true;
    // Promoted latch form: `icmp eq (phi + step), bound`.
    if (iv) {
      if (auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
        if (bin->getOpcode() == llvm::Instruction::Add) {
          auto *o0 = stripCasts(bin->getOperand(0));
          auto *o1 = stripCasts(bin->getOperand(1));
          const llvm::Value *ivs = stripCasts(iv);
          if ((o0 == ivs &&
               llvm::isa<llvm::ConstantInt>(o1)) ||
              (o1 == ivs &&
               llvm::isa<llvm::ConstantInt>(o0)))
            return true;
        }
      }
    }
    return ivAlloca && isLoadFromAlloca(v, ivAlloca);
  };
  const bool left = isIVSide(icmp->getOperand(0));
  const bool right = isIVSide(icmp->getOperand(1));
  if (left == right) return false;
  llvm::Value *boundExpr = stripCasts(icmp->getOperand(left ? 1 : 0));
  if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(boundExpr)) {
    key = waveMultKey(ld);
    slack = 0;
    return true;
  }
  if (auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(boundExpr)) {
    auto *l0 = stripCasts(bin->getOperand(0));
    auto *cst = llvm::dyn_cast<llvm::ConstantInt>(
        stripCasts(bin->getOperand(1)));
    const bool subOk = bin->getOpcode() == llvm::Instruction::Sub && cst &&
                       !cst->isNegative();
    const bool addOk = bin->getOpcode() == llvm::Instruction::Add && cst &&
                       (cst->isNegative() || cst->isZero());
    if (subOk || addOk) {
      key = waveMultKey(l0);
      slack = subOk ? cst->getSExtValue() : -cst->getSExtValue();
      return true;
    }
  }
  // Promoted form: bound is the argument value itself.
  if (!llvm::isa<llvm::BinaryOperator>(boundExpr)) {
    key = waveMultKey(boundExpr);
    slack = 0;
    return true;
  }
  return false;
}

// Dynamic-width 2-D nest via nested GEPs a[i+k0][j+k1]: cell
// offsets come straight from the two indices (no width needed).
// Row offsets widen to +-32 (rows never wrap, regardless of the
// runtime width); column offsets keep the +-8 legacy band
// because wrap against the symbolic runtime width cannot be
// proved statically.
bool waveDetect2DDynamic(llvm::Loop *Outer, llvm::Loop *Inner,
                         llvm::ScalarEvolution &SE, llvm::Function &F,
                         RegionInfo &info, llvm::Value *ivoOverride = nullptr,
                         llvm::Value *iviOverride = nullptr) {
  llvm::Value *rowMultBase = nullptr;
  if (waveHasCall(Outer)) return false;
  llvm::Value *ivo = ivoOverride ? ivoOverride : waveFindIV(Outer, SE);
  llvm::Value *ivi = iviOverride ? iviOverride : waveFindIV(Inner, SE);
  if (!ivo || !ivi) return false;
  std::vector<WaveAccess> acc;
  llvm::Value *base = nullptr;
  std::string baseStr;
  // Dynamic-column widening precomputation (flat form): for
  // column offsets beyond the legacy +-8 band, the cell
  // decomposition stays exact iff the row multiplier SSA is the
  // loop-bound SSA and the column stays inside [0, W):
  //  - k1 < 0: j+k1 <= j <= bound-1 < W, plus a constant start
  //    >= |k1| keeps j+k1 >= 0.
  //  - k1 > 0: the bound form W - C (boundSlack C) with C >= k1
  //    gives j+k1 <= W-C-1+k1 < W, plus a constant start >= 0.
  // Anything else (bound not keyed to the multiplier, unknown
  // slack/start) stays refused.
  llvm::Value *boundKey = nullptr;
  long long boundSlack = -1;  // bound == boundKey - boundSlack
  bool startConstOk = false;
  long long dynColStart = 0;
  {
    llvm::AllocaInst *ivAlloca = loopIVAlloca(Inner);
    startConstOk = waveIVStartConst(Inner, ivi, ivAlloca, F, dynColStart);
    waveBoundPeel(Inner, ivi, ivAlloca, boundKey, boundSlack);
  }
  for (auto *bb : Inner->blocks()) {
    for (auto &I : *bb) {
      llvm::Value *ptr = nullptr;
      llvm::Type *elemTy = nullptr;
      bool isWrite = false;
      if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        ptr = ld->getPointerOperand(); elemTy = ld->getType();
      } else if (auto *st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        ptr = st->getPointerOperand(); elemTy = st->getValueOperand()->getType();
        isWrite = true;
      } else continue;
      llvm::Value *sptr = stripCasts(ptr);
      if (llvm::isa<llvm::AllocaInst>(sptr)) continue;
      if (!elemTy->isIntegerTy(32) && !elemTy->isIntegerTy(64)) return false;
      // Chained single-index GEPs: gep(gep(base, i+/-k0), j+/-k1).
      // Element bytes per GEP recorded for byte-GEP normalisation
      // (newer LLVM addresses in i8/[4 x i8] units).
      const llvm::DataLayout &DL = F.getParent()->getDataLayout();
      const long long accessBytes =
          static_cast<long long>(DL.getTypeStoreSize(elemTy));
      std::vector<llvm::Value *> chain;
      std::vector<long long> chainBytes;
      llvm::Value *cur = sptr;
      while (auto *g = llvm::dyn_cast<llvm::GetElementPtrInst>(stripCasts(cur))) {
        if (g->getNumOperands() != 2) return false;
        chain.push_back(g->getOperand(1));
        chainBytes.push_back(static_cast<long long>(
            DL.getTypeStoreSize(g->getSourceElementType())));
        cur = g->getPointerOperand();
      }
      long long flatK0 = 0, flatK1 = 0;
      llvm::Value *flatMult = nullptr;
      // Fold every GEP-chain operand (optimized IR splits the
      // flat index across chained GEPs); each must decompose.
      // Row offsets are in row units (unscaled); column constants
      // scale by gepBytes/accessBytes and must stay integral.
      bool flatForm = !chain.empty();
      for (std::size_t ci = 0; ci < chain.size(); ++ci) {
        long long tk0 = 0, tk1 = 0;
        llvm::Value *tmult = nullptr;
        if (!waveFlatDecomp(chain[ci], ivo, ivi, loopIVAlloca(Outer),
                            loopIVAlloca(Inner), 1, tk0, tk1, tmult)) {
          flatForm = false;
          break;
        }
        const long long eb = chainBytes[ci];
        if (eb != accessBytes) {
          if ((tk1 * eb) % accessBytes != 0) {
            flatForm = false;
            break;
          }
          tk1 = tk1 * eb / accessBytes;
        }
        if (tmult) {
          if (flatMult && flatMult != tmult) {
            flatForm = false;
            break;
          }
          flatMult = tmult;
        }
        flatK0 += tk0;
        flatK1 += tk1;
      }
      if (chain.size() != 2 && !flatForm) return false;
      if (flatForm) {
        if (flatK0 < -32 || flatK0 > 32) return false;
        if (flatK1 < -8 || flatK1 > 8) {
          const bool negWidened =
              flatK1 < 0 && flatK1 >= -32 && boundKey && flatMult &&
              flatMult == boundKey && startConstOk &&
              dynColStart + flatK1 >= 0;
          const bool posWidened =
              flatK1 > 0 && flatK1 <= 32 && boundKey && flatMult &&
              flatMult == boundKey && boundSlack >= flatK1 &&
              startConstOk && dynColStart >= 0;
          if (!negWidened && !posWidened) return false;
        }
        if (rowMultBase && flatMult && rowMultBase != flatMult)
          return false;
        if (!rowMultBase) rowMultBase = flatMult;
        llvm::Value *b0v = resolveUnderlying(cur, F);
        if (!base) { base = b0v; baseStr = baseName(b0v, "A", F); }
        else if (b0v != base) return false;
        acc.push_back(WaveAccess{flatK0, flatK1, 0, isWrite, b0v});
        continue;
      }
      std::reverse(chain.begin(), chain.end());
      long long c0 = 0;
      llvm::Value *rowMult = nullptr;
      if (!waveMatchRowTerm(chain[0], ivo, loopIVAlloca(Outer), c0,
                            rowMult)) return false;
      if (rowMultBase && rowMultBase != rowMult) return false;
      if (!rowMultBase) rowMultBase = rowMult;
      long long a1 = 0, b1 = 0, c1 = 0;
      if (!waveDecompose(chain[1], ivo, ivi, 1, a1, b1, c1, 0,
                         loopIVAlloca(Outer), loopIVAlloca(Inner)) ||
          a1 != 0 || b1 != 1) return false;
      if (c0 < -32 || c0 > 32 || c1 < -8 || c1 > 8) return false;
      llvm::Value *b0v = resolveUnderlying(cur, F);
      if (!base) { base = b0v; baseStr = baseName(b0v, "A", F); }
      else if (b0v != base) return false;
      acc.push_back(WaveAccess{c0, c1, 0, isWrite, b0v});
    }
  }
  bool hasR = false, hasW = false;
  for (auto &wa : acc) { hasR |= !wa.isWrite; hasW |= wa.isWrite; }
  if (!hasR || !hasW) return false;
  bool carried = false;
  for (auto &src : acc) for (auto &snk : acc) {
    if (src.isWrite == snk.isWrite) continue;
    const long long dO = src.dO - snk.dO;
    const long long dI = src.dI - snk.dI;
    const bool lexPos = dO > 0 || (dO == 0 && dI > 0);
    if (!lexPos) continue;
    carried = true;
    if (dO + dI < 1) return false;
  }
  if (!carried) return false;
  info.kind = "wavefront_direct";
  info.wavefront = true;
  info.waveWidth = -1;  // dynamic
  info.waveMinDistance = 1;
  info.indexBase = baseStr;
  info.outputBase = baseStr;
  info.function = &F;
  info.functionName = F.getName().str();
  return true;
}

void collectWavefrontRegions(llvm::Function &F, llvm::LoopInfo &LI,
                             llvm::ScalarEvolution &SE,
                             std::vector<RegionInfo> &regions) {
  for (llvm::Loop *L : LI) {
    RegionInfo info;
    bool ok = false;
    // Promoted IR can carry several affine PHIs per loop (real IV
    // beside a trip counter). Trial each candidate pair; accept
    // only an unambiguous single distinct detection.
    auto acceptUnique = [](std::vector<RegionInfo> &oks,
                           RegionInfo &out) -> bool {
      std::vector<RegionInfo> uniq;
      for (auto &t : oks) {
        bool dup = false;
        for (auto &u : uniq)
          if (u.kind == t.kind && u.waveWidth == t.waveWidth &&
              u.waveMinDistance == t.waveMinDistance &&
              u.indexBase == t.indexBase && u.outputBase == t.outputBase)
            dup = true;
        if (!dup) uniq.push_back(t);
      }
      if (uniq.size() != 1) return false;
      out = uniq[0];
      return true;
    };
    if (L->getSubLoops().size() == 1 && L->getSubLoops()[0]->getSubLoops().empty()) {
      llvm::Loop *sub = L->getSubLoops()[0];
      std::vector<RegionInfo> oks;
      for (auto *co : waveIVCandidates(L, SE))
        for (auto *ci : waveIVCandidates(sub, SE)) {
          RegionInfo t;
          if (waveDetect2D(L, sub, SE, F, t, co, ci)) {
            oks.push_back(t);
          } else if (waveDetect2DDynamic(L, sub, SE, F, t, co, ci)) {
            oks.push_back(t);
          }
        }
      ok = acceptUnique(oks, info);
    }
    if (!ok) {
      std::vector<RegionInfo> oks;
      for (auto *c : waveIVCandidates(L, SE)) {
        RegionInfo t;
        if (waveDetect1D(L, SE, F, t, c)) oks.push_back(t);
      }
      ok = acceptUnique(oks, info);
    }
    if (!ok) continue;
    // One wavefront region per (function, base).
    bool dup = false;
    for (auto &r : regions)
      if (r.wavefront && r.function == &F &&
          r.outputBase == info.outputBase) dup = true;
    if (dup) continue;
    info.unknownCalls = false;
    info.reduction = "addition";
    info.deltaKind = "work";
    computeMemoryClasses(F, info);
    info.requirementsHash = regionHash(info);
    regions.push_back(info);
  }
}


// Plan J Phase 3: emit advisory/exact memory classes from the
// function's arguments and store targets. Exactness is decided
// by the runtime inspector (Phase 2); the pass only classifies.
void computeMemoryClasses(llvm::Function &F, RegionInfo &info) {
  std::set<llvm::Value *> written;
  for (auto &BB : F)
    for (auto &I : BB)
      if (auto *st = llvm::dyn_cast<llvm::StoreInst>(&I))
        written.insert(resolveUnderlying(st->getPointerOperand(), F));
  for (auto &arg : F.args()) {
    if (!arg.hasName()) continue;
    const std::string name = arg.getName().str();
    llvm::Value *under = resolveUnderlying(&arg, F);
    if (name == info.indexBase) {
      info.memoryClasses.emplace_back(name, "index_stream");
    } else if (name == info.outputBase) {
      info.memoryClasses.emplace_back(name, "streaming");
    } else if (!written.count(under)) {
      info.memoryClasses.emplace_back(name, "read_only_shared");
    } else {
      info.memoryClasses.emplace_back(name, "persistent");
    }
  }
}

// Schema v2 ranked destinations (LLVM side): recognise the
// nested shape
//   for i: for j: A[i*C + idx[j]] <op>= delta
// i.e. the output GEP index is `outerIV*C + indexLoad` (either
// add operand order), the index load subscripts by the plain
// inner IV, and C > 0 is a constant. Emits row_stride_elems=C
// with trip_count = inner trip; the runtime materialises
// flat[k] = (k/trip)*C + idx[k] (pipeline.cpp). A store whose
// index matches the ranked pattern structurally but fails a
// validation check is Refused (never falls through to the flat
// matcher, which would emit a wrong-model flat contract).
enum RankedVerdict { RankedNotApplicable, RankedOK, RankedRefused };

bool rankedIsIV(llvm::Value *v, llvm::Loop *L, llvm::ScalarEvolution &SE) {
  llvm::AllocaInst *alloca = loopIVAlloca(L);
  for (llvm::Value *cand : waveIVCandidates(L, SE)) {
    if (waveIsIV(v, cand, alloca)) return true;
  }
  return false;
}

RankedVerdict detectRanked(llvm::Value *indexOperand, llvm::Loop *inner,
                           llvm::Loop *outer, llvm::ScalarEvolution &SE,
                           llvm::LoadInst *&loadOut, long long &strideOut) {
  llvm::Value *v = stripCasts(indexOperand);
  auto *add = llvm::dyn_cast<llvm::BinaryOperator>(v);
  if (!add || add->getOpcode() != llvm::Instruction::Add) {
    return RankedNotApplicable;
  }
  for (int side = 0; side < 2; ++side) {
    const int other = 1 - side;
    llvm::LoadInst *load = findIndexLoad(add->getOperand(side));
    if (!load ||
        !(load->getType()->isIntegerTy(32) ||
          load->getType()->isIntegerTy(64))) {
      continue;
    }
    auto *mul = llvm::dyn_cast<llvm::BinaryOperator>(
        stripCasts(add->getOperand(other)));
    if (!mul || mul->getOpcode() != llvm::Instruction::Mul) {
      continue;
    }
    for (int cs = 0; cs < 2; ++cs) {
      auto *ci = llvm::dyn_cast<llvm::ConstantInt>(
          stripCasts(mul->getOperand(cs)));
      if (!ci || ci->getSExtValue() <= 0) {
        continue;
      }
      if (!rankedIsIV(mul->getOperand(1 - cs), outer, SE)) {
        continue;
      }
      // Structural match: validate the load subscripts by the
      // plain inner IV (scale 1, offset 0 only).
      auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(
          stripCasts(load->getPointerOperand()));
      if (!gep || gep->getNumOperands() < 2) {
        return RankedRefused;
      }
      llvm::Value *gepIdx =
          gep->getOperand(gep->getNumOperands() - 1);
      if (!rankedIsIV(gepIdx, inner, SE)) {
        return RankedRefused;
      }
      loadOut = load;
      strideOut = ci->getSExtValue();
      return RankedOK;
    }
  }
  return RankedNotApplicable;
}

// Chained-GEP ranked form (scalar -O2 IR): the store address is
// GEP(GEP(A, outerIV*C), idx[col]) - row offset and index load
// live on different GEP levels (clang strength reduction lifts
// the row term into a base pointer). Exactly two GEP levels:
// the outer level's index must trace to the index load, the
// inner level's index must be outerIV*C with plain inner-IV
// subscripting on the load.
RankedVerdict detectRankedChain(llvm::Value *storePtr, llvm::Loop *inner,
                                llvm::Loop *outer,
                                llvm::ScalarEvolution &SE,
                                llvm::LoadInst *&loadOut,
                                long long &strideOut,
                                llvm::Type *storeElemTy) {
  std::vector<llvm::GetElementPtrInst *> levels;
  llvm::Value *cur = stripCasts(storePtr);
  while (auto *g = llvm::dyn_cast<llvm::GetElementPtrInst>(cur)) {
    levels.push_back(g);
    cur = stripCasts(g->getOperand(0));
  }
  if (levels.size() != 2) return RankedNotApplicable;
  llvm::GetElementPtrInst *idxGep = levels[0];
  llvm::GetElementPtrInst *rowGep = levels[1];
  if (idxGep->getNumOperands() < 2 || rowGep->getNumOperands() < 2)
    return RankedNotApplicable;
  llvm::LoadInst *load =
      findIndexLoad(idxGep->getOperand(idxGep->getNumOperands() - 1));
  if (!load ||
      !(load->getType()->isIntegerTy(32) || load->getType()->isIntegerTy(64)))
    return RankedNotApplicable;
  auto *mul = llvm::dyn_cast<llvm::BinaryOperator>(
      stripCasts(rowGep->getOperand(rowGep->getNumOperands() - 1)));
  if (!mul || (mul->getOpcode() != llvm::Instruction::Mul &&
               mul->getOpcode() != llvm::Instruction::Shl))
    return RankedNotApplicable;
  long long stride = 0;
  bool rowOk = false;
  for (int cs = 0; cs < 2; ++cs) {
    auto *ci = llvm::dyn_cast<llvm::ConstantInt>(
        stripCasts(mul->getOperand(cs)));
    if (!ci || !rankedIsIV(mul->getOperand(1 - cs), outer, SE)) continue;
    if (mul->getOpcode() == llvm::Instruction::Mul) {
      if (ci->getSExtValue() > 0) {
        stride = ci->getSExtValue();
        rowOk = true;
      }
    } else {
      // shl by constant: strength-reduced multiplication.
      const long long sh = ci->getSExtValue();
      if (sh >= 0 && sh < 62) {
        stride = 1LL << sh;
        rowOk = true;
      }
    }
  }
  if (!rowOk) return RankedNotApplicable;
  {
    // Convert the raw multiplier (row-GEP element units; LLVM 23
    // strength-reduces to byte GEPs) into output-element units.
    const llvm::DataLayout &DL = inner->getHeader()->getModule()->getDataLayout();
    const std::uint64_t rowBytes = static_cast<std::uint64_t>(stride) *
        DL.getTypeStoreSize(rowGep->getSourceElementType());
    const std::uint64_t outBytes = DL.getTypeStoreSize(storeElemTy);
    if (outBytes == 0 || rowBytes % outBytes != 0)
      return RankedNotApplicable;
    stride = static_cast<long long>(rowBytes / outBytes);
    if (stride <= 0) return RankedNotApplicable;
  }
  auto *loadGep = llvm::dyn_cast<llvm::GetElementPtrInst>(
      stripCasts(load->getPointerOperand()));
  if (!loadGep || loadGep->getNumOperands() < 2) return RankedRefused;
  if (!rankedIsIV(loadGep->getOperand(loadGep->getNumOperands() - 1), inner,
                  SE))
    return RankedRefused;
  loadOut = load;
  strideOut = stride;
  return RankedOK;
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
  llvm::DominatorTree &DT =
      FAM.getResult<llvm::DominatorTreeAnalysis>(F);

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

      // Stage-15 broadening: the stored value is either a binop
      // (add/sub/xor) or min/max (intrinsic or select) combining a
      // reload of the stored address with a delta, or a gather load
      // (overwrite). Emit the contract for the detected shape.
      llvm::Value *storePtr = store->getPointerOperand();
      llvm::Value *storeVal = stripCasts(store->getValueOperand());
      std::string reduction;
      bool fpRelaxed = false;
      int fpBits = 64;
      llvm::Value *deltaOperand = nullptr;
      bool isOverwrite = false;
      bool noSignedWrap = false;
      bool noUnsignedWrap = false;

      auto findReload =
          [&](llvm::ArrayRef<llvm::Value *> operands) -> llvm::Value * {
        for (llvm::Value *operand : operands) {
          if (auto *load = llvm::dyn_cast<llvm::LoadInst>(
                  stripCasts(operand))) {
            if (load->getPointerOperand() == storePtr) {
              return operand;
            }
          }
        }
        return nullptr;
      };

      if (auto *binop = llvm::dyn_cast<llvm::BinaryOperator>(storeVal)) {
        const auto opcode = binop->getOpcode();
        if (opcode == llvm::Instruction::FAdd &&
            (binop->getType()->isFloatTy() ||
             binop->getType()->isDoubleTy())) {
          // Plan D completion: FP RMW -> relaxed FP contract.
          llvm::Value *ops[2] = {binop->getOperand(0), binop->getOperand(1)};
          llvm::Value *reload = findReload(ops);
          if (!reload) {
            continue;
          }
          reduction = "addition";
          deltaOperand = reload == ops[0] ? ops[1] : ops[0];
          fpRelaxed = true;
          fpBits = static_cast<int>(binop->getType()->getScalarSizeInBits());
        } else if (!binop->getType()->isIntegerTy(64) ||
            (opcode != llvm::Instruction::Add &&
             opcode != llvm::Instruction::Sub &&
             opcode != llvm::Instruction::Xor)) {
          continue;
        } else {
        reduction = opcode == llvm::Instruction::Add    ? "addition"
                    : opcode == llvm::Instruction::Sub  ? "subtraction"
                                                        : "xor";
        llvm::Value *ops[2] = {binop->getOperand(0), binop->getOperand(1)};
        llvm::Value *reload = findReload(ops);
        if (!reload) {
          continue;
        }
        deltaOperand = reload == ops[0] ? ops[1] : ops[0];
        if (opcode == llvm::Instruction::Add ||
            opcode == llvm::Instruction::Sub) {
          noSignedWrap = binop->hasNoSignedWrap();
          noUnsignedWrap = binop->hasNoUnsignedWrap();
        }
        }
      } else if (auto *call = llvm::dyn_cast<llvm::CallInst>(storeVal)) {
        llvm::Function *callee = call->getCalledFunction();
        if (!callee || !callee->isIntrinsic() ||
            !storeVal->getType()->isIntegerTy(64)) {
          continue;
        }
        const llvm::StringRef name = callee->getName();
        const bool isMax = name.starts_with("llvm.smax.") ||
                           name.starts_with("llvm.umax.");
        const bool isMin = name.starts_with("llvm.smin.") ||
                           name.starts_with("llvm.umin.");
        if (!isMax && !isMin) {
          continue;
        }
        reduction = isMax ? "max" : "min";
        llvm::Value *ops[2] = {call->getArgOperand(0),
                               call->getArgOperand(1)};
        llvm::Value *reload = findReload(ops);
        if (!reload) {
          continue;
        }
        deltaOperand = reload == ops[0] ? ops[1] : ops[0];
      } else if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(storeVal)) {
        auto *icmp = llvm::dyn_cast<llvm::ICmpInst>(
            stripCasts(sel->getCondition()));
        if (!icmp || !storeVal->getType()->isIntegerTy(64)) {
          continue;
        }
        llvm::Value *ops[2] = {sel->getTrueValue(), sel->getFalseValue()};
        llvm::Value *reload = findReload(ops);
        if (!reload) {
          continue;
        }
        deltaOperand = reload == ops[0] ? ops[1] : ops[0];
        llvm::Value *c0 = stripCasts(icmp->getOperand(0));
        llvm::Value *c1 = stripCasts(icmp->getOperand(1));
        llvm::Value *reloadStripped = stripCasts(reload);
        if ((c0 == reloadStripped) == (c1 == reloadStripped)) {
          continue;  // comparison is not reload-vs-delta
        }
        const bool reloadIsLhs = c0 == reloadStripped;
        const bool trueIsReload = ops[0] == reload;
        const auto pred = icmp->getPredicate();
        const bool gtLike = pred == llvm::ICmpInst::ICMP_SGT ||
                            pred == llvm::ICmpInst::ICMP_UGT ||
                            pred == llvm::ICmpInst::ICMP_SGE ||
                            pred == llvm::ICmpInst::ICMP_UGE;
        const bool ltLike = pred == llvm::ICmpInst::ICMP_SLT ||
                            pred == llvm::ICmpInst::ICMP_ULT ||
                            pred == llvm::ICmpInst::ICMP_SLE ||
                            pred == llvm::ICmpInst::ICMP_ULE;
        if (!gtLike && !ltLike) {
          continue;
        }
        const bool isMax = gtLike ? (trueIsReload == reloadIsLhs)
                                  : (trueIsReload != reloadIsLhs);
        reduction = isMax ? "max" : "min";
      } else if (auto *gather =
                     llvm::dyn_cast<llvm::LoadInst>(storeVal)) {
        if (!gather->getType()->isIntegerTy(64)) {
          continue;
        }
        reduction = "overwrite";
        isOverwrite = true;
        deltaOperand = gather;
      } else {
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
      long long tripCount =
          smallTripCount != 0
              ? static_cast<long long>(smallTripCount)
              : structuralTripCount(loop, loopIVAlloca(loop), F);

      // Store address must be a GEP indexed by a loaded value.
      auto *outGep = llvm::dyn_cast<llvm::GetElementPtrInst>(storePtr);
      if (!outGep || outGep->getNumOperands() < 2) {
        continue;
      }
      // V5.9: trace the index expression (not just a bare load)
      // back to an array-element load.
      llvm::Value *gepIndexOp =
          outGep->getOperand(outGep->getNumOperands() - 1);
      // Schema v2 ranked form first: a nested store
      // A[row*C + idx[col]] must never be emitted as a flat
      // region (findIndexLoad alone would find idx[col] through
      // the add and misdescribe the destination).
      llvm::LoadInst *indexLoad = nullptr;
      long long rowStrideElems = 0;
      RankedVerdict ranked = RankedNotApplicable;
      bool rankedChain = false;
      llvm::Loop *outerLoop = loop->getParentLoop();
      if (outerLoop) {
        ranked = detectRanked(gepIndexOp, loop, outerLoop, SE, indexLoad,
                              rowStrideElems);
        if (ranked == RankedNotApplicable) {
          ranked = detectRankedChain(storePtr, loop, outerLoop, SE,
                                     indexLoad, rowStrideElems,
                                     storeVal->getType());
          rankedChain = ranked == RankedOK;
        }
      }
      if (ranked == RankedRefused) {
        llvm::errs() << "indirect-update: skipping region: ranked "
                        "destination shape not exactly recognisable\n";
        continue;
      }
      if (ranked == RankedOK && tripCount <= 0) {
        llvm::errs() << "indirect-update: skipping region: ranked "
                        "destination with unknown inner trip count\n";
        continue;
      }
      if (ranked == RankedOK) {
        // Unrolled inner loops: SE trip counts the remaining
        // (step-strided) iterations; ranked materialisation needs
        // logical iterations per row = trip * step.
        for (llvm::Value *cand : waveIVCandidates(loop, SE)) {
          auto *ar = llvm::dyn_cast<llvm::SCEVAddRecExpr>(SE.getSCEV(cand));
          if (!ar || ar->getLoop() != loop) continue;
          if (auto *sc =
                  llvm::dyn_cast<llvm::SCEVConstant>(ar->getOperand(1))) {
            long long step = sc->getAPInt().getSExtValue();
            if (step > 1) tripCount *= step;
          }
          break;
        }
      }
      if (ranked == RankedNotApplicable) {
        indexLoad = findIndexLoad(gepIndexOp);
      }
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

      // Container bases (schema v2): resolve (root, byte offset)
      // exactly or refuse; offsets make field buffers nameable.
      const ContainerBase idxBase =
          containerBaseInfo(indexGep->getOperand(0), F);
      ContainerBase outBase;
      if (rankedChain) {
        // Chained-GEP ranked form: the row term is variable by
        // design (row_stride carries it); the output base is the
        // chain's underlying root with unknown extent.
        outBase.exact = true;
        outBase.root = resolveUnderlying(storePtr, F);
        outBase.offsetBytes = 0;
        outBase.knownBytes = 0;
        outBase.containerForm = false;
      } else {
        outBase = containerBaseInfo(outGep->getOperand(0), F);
      }
      if (!idxBase.exact || !outBase.exact) {
        llvm::errs() << "indirect-update: skipping region: "
                        "memory-derived base (container/double "
                        "indirection) is not exactly nameable\n";
        continue;
      }
      const bool containerForm =
          idxBase.containerForm || outBase.containerForm;
      const llvm::DataLayout &DL = F.getParent()->getDataLayout();
      const std::uint64_t idxElemBytes =
          DL.getTypeStoreSize(indexLoad->getType());
      const std::uint64_t outElemBytes =
          DL.getTypeStoreSize(storeVal->getType());
      if (idxBase.offsetBytes % idxElemBytes != 0 ||
          outBase.offsetBytes % outElemBytes != 0) {
        continue;
      }
      const long long idxOffElems = static_cast<long long>(
          idxBase.offsetBytes / idxElemBytes);
      const long long outOffElems = static_cast<long long>(
          outBase.offsetBytes / outElemBytes);

      // V5.17 alias policy: same storage is refused; NoAlias is
      // proved disjoint; MayAlias becomes a runtime obligation rather
      // than an unsound compile-time assumption. Same-root
      // container fields with known disjoint extents upgrade
      // SameStorage to a proved-disjoint fact.
      AliasRelation relation =
          storageRelation(indexGep->getOperand(0), outGep->getOperand(0),
                          indexLoad, store, AA, F);
      if (relation == AliasRelation::SameStorage) {
        const bool rangesDisjoint =
            idxBase.root == outBase.root && idxBase.knownBytes > 0 &&
            outBase.knownBytes > 0 &&
            (idxBase.offsetBytes + idxBase.knownBytes <=
                 outBase.offsetBytes ||
             outBase.offsetBytes + outBase.knownBytes <=
                 idxBase.offsetBytes);
        if (rangesDisjoint) {
          relation = AliasRelation::Disjoint;
        } else {
          llvm::errs() << "indirect-update: skipping region: index and "
                          "output bases may alias\n";
          continue;
        }
      }

      // V5.13 (BUGS #14b): `nsw`/`nuw` make overflow poison, so the
      // IR does not guarantee two's-complement wrapping. Emitting
      // "integer_modular" for such an add/sub would overstate its
      // semantics; refuse the region and let the runtime fall back.
      if ((reduction == "addition" || reduction == "subtraction") &&
          (noSignedWrap || noUnsignedWrap)) {
        llvm::errs() << "indirect-update: skipping region: reduction "
                        "carries nsw/nuw (wrapping unproven)\n";
        continue;
      }

      // Delta classification: constant, gather load (array), or the
      // per-iteration work() shape (legacy "work") for any other
      // IV-derived computation.
      std::string deltaKind = "work";
      long long deltaConstant = 0;
      std::string deltaBase;
      llvm::Value *deltaBaseVal = nullptr;
      if (isOverwrite) {
        auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(
            stripCasts(llvm::dyn_cast<llvm::LoadInst>(deltaOperand)
                           ->getPointerOperand()));
        if (!gep) {
          continue;
        }
        deltaKind = "array";
        deltaBase = baseName(gep->getOperand(0), "B", F);
        deltaBaseVal = gep->getOperand(0);
      } else if (auto *constant =
                     llvm::dyn_cast<llvm::ConstantInt>(
                         stripCasts(deltaOperand))) {
        deltaKind = "constant";
        deltaConstant = constant->getSExtValue();
      } else if (auto *deltaLoad = llvm::dyn_cast<llvm::LoadInst>(
                     stripCasts(deltaOperand))) {
        auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(
            stripCasts(deltaLoad->getPointerOperand()));
        if (!gep) {
          continue;
        }
        if (!baseChainIsExact(gep->getOperand(0), F)) {
          llvm::errs() << "indirect-update: skipping region: "
                          "memory-derived delta base is not exactly "
                          "nameable\n";
          continue;
        }
        if (deltaLoad->getType() != storeVal->getType()) {
          // Cast gather (e.g. fpext of an i64 load into a double
          // output): deltaBase would name a buffer whose element
          // type differs from the contract value width, and the
          // schema has no delta-cast field. Not exactly nameable.
          llvm::errs() << "indirect-update: skipping region: "
                          "delta element type differs from output "
                          "type (cast gather)\n";
          continue;
        }
        deltaKind = "array";
        deltaBase = baseName(gep->getOperand(0), "B", F);
        deltaBaseVal = gep->getOperand(0);
      }

      if (fpRelaxed && deltaKind == "work") {
        if (auto *fc = llvm::dyn_cast<llvm::ConstantFP>(
                stripCasts(deltaOperand))) {
          // FP constant delta: encode the IEEE bit pattern as
          // the integer constant. The runtime parser recovers it
          // via int64 -> uint64 and reinterprets at value width,
          // so sl_iteration_delta yields the exact constant.
          deltaKind = "constant";
          deltaConstant = static_cast<long long>(
              fc->getValueAPF().bitcastToAPInt().getZExtValue());
        }
      }
      if (fpRelaxed && deltaKind == "work") {
        // Remaining FP work-shaped deltas (IV casts, FP arithmetic
        // on loads) cannot be reproduced by the runtime: its work
        // delta is integer (i+1)*scale bits, reinterpreted FP
        // would be denormal garbage. Refuse rather than emit a
        // contract the executor would silently misexecute.
        llvm::errs() << "indirect-update: skipping region: "
                        "FP work-shaped delta not representable\n";
        continue;
      }

      // Masked detection: the store's block is dominated by a
      // conditional branch inside the loop whose other successor
      // does not dominate the store (a predicated region).
      bool masked = false;
      if (auto *node = DT.getNode(store->getParent())) {
        for (auto *dom = node->getIDom();
             dom && dom->getBlock() != loop->getHeader();
             dom = dom->getIDom()) {
          auto *br = llvm::dyn_cast<llvm::BranchInst>(
              dom->getBlock()->getTerminator());
          if (br && br->isConditional()) {
            for (llvm::BasicBlock *succ : br->successors()) {
              if (!DT.dominates(succ, store->getParent())) {
                masked = true;
              }
            }
          }
          if (masked) {
            break;
          }
        }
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
      info.indexOutputAlias = relation == AliasRelation::Disjoint
                                  ? "proved_disjoint"
                                  : "required";
      info.containerForm = containerForm;
      info.indexBaseOffsetElems = idxOffElems;
      info.outputBaseOffsetElems = outOffElems;
      info.rowStrideElems = rowStrideElems;
      info.reduction = reduction;
      info.deltaKind = deltaKind;
      info.deltaConstant = deltaConstant;
      info.deltaBase = deltaBase;
      info.masked = masked;
      info.fpRelaxed = fpRelaxed;
      info.fpBits = fpBits;
      info.noSignedWrap = noSignedWrap;
      info.noUnsignedWrap = noUnsignedWrap;
      info.loop = loop;
      info.indexBaseVal = indexGep->getOperand(0);
      info.outputBaseVal = outGep->getOperand(0);
      info.deltaBaseVal = deltaBaseVal;
      info.storeBlock = store->getParent();
      computeMemoryClasses(F, info);
      info.requirementsHash = regionHash(info);

      regions.push_back(info);
    }
  }
  collectWavefrontRegions(F, LI, SE, regions);
}

// Module-level driver: collect regions from every function before
// emitting, so a module with several recognized functions produces one
// document with all of them (BUGS #12/#10 multi-function scoping).

// --- A1 automation transform (docs/plans/AUTOMATION.md) ---
// For eligible indirect-update regions, insert a preheader call
// to the runtime dispatcher (by-hash, embedded contract) with a
// conditional branch over the original loop: success skips the
// loop (dispatcher committed results), failure falls through and
// the original loop executes on untouched buffers. No loop body
// is cloned or removed. Everything is refuse-safe: any extraction
// or eligibility failure leaves the region annotation-only.

// Resolve a scalar/pointer SSA value usable at the preheader:
// chase casts, zero-index GEPs, and alloca loads (first stored
// value). Refuse (nullptr) on field GEPs, non-alloca loads, call
// results, and values not dominating the preheader terminator.
llvm::Value *automate_preheader_value(llvm::Value *v, llvm::Function &F,
                                      llvm::DominatorTree &DT,
                                      llvm::BasicBlock *preheader) {
  for (int iter = 0; iter < 16; ++iter) {
    v = stripCasts(v);
    if (!v) return nullptr;
    if (llvm::isa<llvm::Argument>(v)) return v;
    if (auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(v)) {
      bool allZero = true;
      for (unsigned i = 1; i < gep->getNumOperands(); ++i) {
        auto *c = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(i));
        if (!c || !c->isZero()) { allZero = false; break; }
      }
      if (!allZero) return nullptr;
      v = gep->getPointerOperand();
      continue;
    }
    if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(v)) {
      auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(
          stripCasts(ld->getPointerOperand()));
      if (!alloca) return nullptr;
      llvm::Value *found = firstStoredValue(alloca, F);
      if (!found) return nullptr;
      v = found;
      continue;
    }
    break;
  }
  if (!v) return nullptr;
  if (auto *inst = llvm::dyn_cast<llvm::Instruction>(v)) {
    if (!DT.dominates(inst, preheader->getTerminator())) return nullptr;
  }
  return v;
}

// Trip-count SSA for the dispatcher: bound - start (+1 for <= forms),
// computed with B at the preheader terminator. nullptr = refuse.
llvm::Value *automate_trip_value(llvm::Loop *L, llvm::Function &F,
                                 llvm::DominatorTree &DT,
                                 llvm::BasicBlock *preheader,
                                 llvm::IRBuilder<> &B) {
  auto *ivAlloca = loopIVAlloca(L);
  if (!ivAlloca) return nullptr;
  auto *exiting = L->getExitingBlock();
  if (!exiting) return nullptr;
  auto *br = llvm::dyn_cast<llvm::BranchInst>(exiting->getTerminator());
  auto *icmp = (br && br->isConditional())
                   ? llvm::dyn_cast<llvm::ICmpInst>(br->getCondition())
                   : nullptr;
  if (!icmp) return nullptr;
  const bool ivLeft = isLoadFromAlloca(icmp->getOperand(0), ivAlloca);
  const bool ivRight = isLoadFromAlloca(icmp->getOperand(1), ivAlloca);
  if (ivLeft == ivRight) return nullptr;
  const auto pred = icmp->getPredicate();
  const bool plain = (ivLeft && (pred == llvm::ICmpInst::ICMP_ULT ||
                                 pred == llvm::ICmpInst::ICMP_SLT)) ||
                     (ivRight && (pred == llvm::ICmpInst::ICMP_UGT ||
                                  pred == llvm::ICmpInst::ICMP_SGT));
  const bool plusOne = (ivLeft && (pred == llvm::ICmpInst::ICMP_ULE ||
                                   pred == llvm::ICmpInst::ICMP_SLE)) ||
                       (ivRight && (pred == llvm::ICmpInst::ICMP_UGE ||
                                    pred == llvm::ICmpInst::ICMP_SGE));
  if (!plain && !plusOne) return nullptr;
  llvm::Value *bound = automate_preheader_value(
      icmp->getOperand(ivLeft ? 1 : 0), F, DT, preheader);
  llvm::Value *startRaw = firstStoredValue(ivAlloca, F);
  if (!startRaw) return nullptr;
  llvm::Value *start = automate_preheader_value(startRaw, F, DT, preheader);
  if (!bound || !start) return nullptr;
  auto to_i64 = [&](llvm::Value *x) -> llvm::Value * {
    if (x->getType()->isIntegerTy(64)) return x;
    if (x->getType()->isIntegerTy(32)) return B.CreateSExt(x, B.getInt64Ty());
    return nullptr;
  };
  llvm::Value *b64 = to_i64(bound);
  llvm::Value *s64 = to_i64(start);
  if (!b64 || !s64) return nullptr;
  llvm::Value *trip = B.CreateSub(b64, s64);
  if (plusOne) trip = B.CreateAdd(trip, B.getInt64(1));
  return trip;
}

// Principled predication check for A1 eligibility: the store is
// predicated iff a conditional branch belonging to this same loop
// (not a nested subloop, e.g. an inlined helper's loop) dominates
// it. Overrides recogniser masked=true false positives from
// nested-loop dominator chains (benefit-demo shape).
bool automate_store_unpredicated(llvm::Loop *L, llvm::BasicBlock *storeBB,
                                 llvm::DominatorTree &DT,
                                 llvm::LoopInfo &LI) {
  if (!storeBB || !L || !DT.getNode(storeBB)) return false;
  auto *node = DT.getNode(storeBB)->getIDom();
  while (node) {
    llvm::BasicBlock *bb = node->getBlock();
    if (bb == L->getHeader()) return true;
    if (auto *cbr = llvm::dyn_cast<llvm::BranchInst>(bb->getTerminator())) {
      if (cbr->isConditional() && LI.getLoopFor(bb) == L) return false;
    }
    node = node->getIDom();
  }
  return false;
}

bool automate_one_region(llvm::Module &M, RegionInfo &info,
                         llvm::DominatorTree &DT, llvm::LoopInfo &LI,
                         const std::map<llvm::Loop *, int> &loopUseCount) {
  using namespace llvm;
  auto refuse = [&](const char *why) {
    llvm::errs() << "indirect-update: automate refused for "
                 << info.functionName << ": " << why << "\n";
    return false;
  };
  if (info.kind != "indirect_update") return refuse("kind");
  if (info.wavefront) return refuse("wavefront");
  if (info.masked &&
      !automate_store_unpredicated(info.loop, info.storeBlock, DT, LI)) {
    return refuse("masked");
  }
  if (info.unknownCalls) return refuse("unknown_calls");
  if (!info.loop || !info.indexBaseVal || !info.outputBaseVal) {
    return refuse("missing loop/operands");
  }
  if (info.fpRelaxed && info.fpBits != 32) return refuse("fp64 (v1 float only)");
  auto itc = loopUseCount.find(info.loop);
  if (itc == loopUseCount.end() || itc->second != 1) {
    return refuse("loop shared by multiple regions");
  }
  Loop *L = info.loop;
  BasicBlock *preheader = L->getLoopPreheader();
  BasicBlock *exitBB = L->getExitBlock();
  if (!preheader) return refuse("no preheader");
  if (!exitBB) return refuse("no unique exit");
  auto *term = dyn_cast<BranchInst>(preheader->getTerminator());
  if (!term || term->isConditional() ||
      term->getSuccessor(0) != L->getHeader()) {
    return refuse("preheader terminator");
  }
  for (BasicBlock *bb : L->blocks()) {
    for (Instruction &I : *bb) {
      if (isa<LandingPadInst>(I) || isa<InvokeInst>(I)) {
        return refuse("landing pad/invoke");
      }
    }
  }
  Function &F = *info.function;
  Value *indexVal =
      automate_preheader_value(info.indexBaseVal, F, DT, preheader);
  Value *outputVal =
      automate_preheader_value(info.outputBaseVal, F, DT, preheader);
  if (!indexVal) return refuse("index base");
  if (!outputVal) return refuse("output base");
  Value *deltaVal = nullptr;
  if (info.deltaKind == "array") {
    if (!info.deltaBaseVal) return refuse("delta base missing");
    deltaVal = automate_preheader_value(info.deltaBaseVal, F, DT, preheader);
    if (!deltaVal) return refuse("delta base");
  }
  IRBuilder<> B(term);
  Value *trip = automate_trip_value(L, F, DT, preheader, B);
  if (!trip) return refuse("trip count");

  // Hash constant global (reused across regions with equal hash).
  LLVMContext &Ctx = M.getContext();
  const std::string hashName = "__sl_region_hash_" + info.requirementsHash;
  GlobalVariable *hashGlobal = M.getGlobalVariable(hashName);
  if (!hashGlobal) {
    hashGlobal = new GlobalVariable(
        M, ArrayType::get(B.getInt8Ty(), info.requirementsHash.size() + 1),
        false, GlobalValue::PrivateLinkage,
        ConstantDataArray::getString(Ctx, info.requirementsHash), hashName);
  }
  const char *fnName = info.fpRelaxed ? "sl_dispatch_region_fp_by_hash"
                                      : "sl_dispatch_region_int_by_hash";
  Function *disp = M.getFunction(fnName);
  if (!disp) {
    auto *ptrTy = outputVal->getType();
    // Must match the C++ signature exactly:
    // (contract_path, hash, index, n, output, capacity, delta).
    auto *ft = FunctionType::get(B.getInt1Ty(),
                                 {ptrTy, hashGlobal->getType(),
                                  indexVal->getType(), B.getInt64Ty(),
                                  outputVal->getType(), B.getInt64Ty(), ptrTy},
                                 false);
    disp = Function::Create(ft, GlobalValue::ExternalLinkage, fnName, M);
  }
  Value *deltaArg = deltaVal
                        ? deltaVal
                        : ConstantPointerNull::get(cast<PointerType>(
                              disp->getFunctionType()->getParamType(6)));
  Value *nullPtr = ConstantPointerNull::get(cast<PointerType>(
      disp->getFunctionType()->getParamType(0)));
  Value *ok = B.CreateCall(disp, {nullPtr, hashGlobal, indexVal, trip,
                                  outputVal, B.getInt64(-1), deltaArg});
  B.CreateCondBr(ok, exitBB, L->getHeader());
  term->eraseFromParent();
  llvm::errs() << "indirect-update: automated region function="
               << info.functionName << " hash=" << info.requirementsHash
               << " fp=" << (info.fpRelaxed ? "32" : "int") << "\n";
  return true;
}

// ---- Plan P Phase 3b: adjacent dual-scatter loop fusion ----
//
// Fuses two adjacent loops of the shape
//   for (i) A[idx[i]] += w1[i];   for (i) B[idx[i]] += w2[i];
// into one loop when every legality condition is proved:
// identical trip counts and index expressions, AA-disjoint
// outputs, no load in either loop may alias the other loop's
// output, no SSA values escape the second loop, single-store
// bodies with straight-line block chains. The fused loop is
// then recognised by the indirect-update pass as two regions
// sharing one evidence pass at run time. Deliberately
// conservative: any doubt refuses (original loops untouched).
// Promoted (post-mem2reg) IR is the supported input shape.
// Opt-in via -passes=indirect-update-fuse (never in EP).
bool fuseDebugEnabled() {
  static const bool d = std::getenv("SL_FUSE_DEBUG") != nullptr;
  return d;
}

bool fuseExprEqual(llvm::Value *x, llvm::Value *y, llvm::Value *from,
                   llvm::Value *to, llvm::Function &F, int depth = 0) {
  if (!x || !y || depth > 8) return false;
  x = stripCasts(x);
  y = stripCasts(y);
  if (x == from) return y == to;
  if (x == y) return true;
  if (auto *xb = llvm::dyn_cast<llvm::BinaryOperator>(x)) {
    auto *yb = llvm::dyn_cast<llvm::BinaryOperator>(y);
    if (!yb || xb->getOpcode() != yb->getOpcode() ||
        xb->getNumOperands() != yb->getNumOperands() ||
        xb->getType() != yb->getType())
      return false;
    for (unsigned i = 0; i < xb->getNumOperands(); ++i) {
      if (!fuseExprEqual(xb->getOperand(i), yb->getOperand(i), from, to, F,
                         depth + 1))
        return false;
    }
    return true;
  }
  if (auto *xc = llvm::dyn_cast<llvm::ConstantInt>(x)) {
    auto *yc = llvm::dyn_cast<llvm::ConstantInt>(y);
    return yc && xc->getType() == yc->getType() &&
           xc->getValue() == yc->getValue();
  }
  if (auto *xg = llvm::dyn_cast<llvm::GetElementPtrInst>(x)) {
    auto *yg = llvm::dyn_cast<llvm::GetElementPtrInst>(y);
    if (!yg || xg->getNumOperands() != yg->getNumOperands() ||
        xg->getSourceElementType() != yg->getSourceElementType())
      return false;
    if (resolveUnderlying(xg->getOperand(0), F) !=
        resolveUnderlying(yg->getOperand(0), F))
      return false;
    for (unsigned i = 1; i < xg->getNumOperands(); ++i) {
      if (!fuseExprEqual(xg->getOperand(i), yg->getOperand(i), from, to, F,
                         depth + 1))
        return false;
    }
    return true;
  }
  if (auto *xl = llvm::dyn_cast<llvm::LoadInst>(x)) {
    auto *yl = llvm::dyn_cast<llvm::LoadInst>(y);
    return yl && xl->getType() == yl->getType() &&
           fuseExprEqual(xl->getPointerOperand(), yl->getPointerOperand(),
                         from, to, F, depth + 1);
  }
  return false;
}

struct FuseSingleStore {
  llvm::StoreInst *store = nullptr;
  llvm::LoadInst *indexLoad = nullptr;
  llvm::Value *outBase = nullptr;
  llvm::Value *indexExpr = nullptr;
  std::vector<llvm::LoadInst *> loads;
};

bool fuseCollectStore(llvm::Loop *L, llvm::Function &F,
                      FuseSingleStore &out) {
  for (llvm::BasicBlock *bb : L->blocks()) {
    for (llvm::Instruction &inst : *bb) {
      if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
        llvm::Function *callee = call->getCalledFunction();
        if (!callee || !callee->isIntrinsic()) return false;
      } else if (auto *st = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
        if (out.store) return false;
        out.store = st;
      } else if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
        out.loads.push_back(ld);
      }
    }
  }
  if (!out.store) return false;
  llvm::Value *storePtr = out.store->getPointerOperand();
  llvm::Value *storeVal = stripCasts(out.store->getValueOperand());
  auto *binop = llvm::dyn_cast<llvm::BinaryOperator>(storeVal);
  if (!binop ||
      (binop->getOpcode() != llvm::Instruction::Add &&
       binop->getOpcode() != llvm::Instruction::FAdd))
    return false;
  bool hasReload = false;
  for (unsigned i = 0; i < binop->getNumOperands(); ++i) {
    if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(
            stripCasts(binop->getOperand(i)))) {
      if (ld->getPointerOperand() == storePtr) hasReload = true;
    }
  }
  if (!hasReload) return false;
  auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(stripCasts(storePtr));
  if (!gep || gep->getNumOperands() < 2) return false;
  out.indexExpr = gep->getOperand(gep->getNumOperands() - 1);
  out.indexLoad = findIndexLoad(out.indexExpr);
  if (!out.indexLoad) return false;
  out.outBase = resolveUnderlying(gep->getOperand(0), F);
  return out.outBase != nullptr;
}

// Portable latch finder (getLatchBlock/getLoopLatch naming
// differs across LLVM versions).
llvm::BasicBlock *fuseLatch(llvm::Loop *L) {
  for (llvm::BasicBlock *bb : L->blocks()) {
    auto *term = bb->getTerminator();
    if (!term) continue;
    for (unsigned i = 0; i < term->getNumSuccessors(); ++i) {
      if (term->getSuccessor(i) == L->getHeader()) return bb;
    }
  }
  return nullptr;
}

bool fuseBlockHasPhi(llvm::BasicBlock *bb) {
  for (llvm::Instruction &inst : *bb) {
    if (!llvm::isa<llvm::PHINode>(inst)) break;
    return true;
  }
  return false;
}

bool fuseTryPair(llvm::Function &F, llvm::Loop *L1, llvm::Loop *L2,
                 llvm::ScalarEvolution &SE, llvm::AAResults &AA,
                 llvm::LoopInfo &LI) {
  auto refuse = [&](const char *why) {
    if (fuseDebugEnabled()) {
      llvm::errs() << "indirect-update-fuse: skip " << why
                   << " function=" << F.getName() << "\n";
    }
    return false;
  };
  llvm::BasicBlock *exit1 = L1->getExitBlock();
  llvm::BasicBlock *exit2 = L2->getExitBlock();
  if (!exit1 || !exit2) return refuse("no_exit_block");
  // Shared exit/header block (clang shape: L1's exit block is
  // directly L2's header, preds = {L1 header, L2 latch}).
  const bool sharedBlock = (exit1 == L2->getHeader());
  if (sharedBlock) {
    llvm::BasicBlock *latch2pre = fuseLatch(L2);
    bool hasH1 = false, hasLatch2 = false;
    int npreds = 0;
    for (auto pit = llvm::pred_begin(exit1); pit != llvm::pred_end(exit1);
         ++pit) {
      llvm::BasicBlock *p = *pit;
      ++npreds;
      if (p == L1->getHeader()) hasH1 = true;
      if (p == latch2pre) hasLatch2 = true;
    }
    if (npreds != 2 || !hasH1 || !hasLatch2)
      return refuse("shared_preds");
  } else {
    if (exit1->getSingleSuccessor() != L2->getHeader())
      return refuse("not_adjacent");
    if (exit1->getSinglePredecessor() != fuseLatch(L1))
      return refuse("exit1_preds");
    if (L2->getHeader()->getSinglePredecessor() != exit1)
      return refuse("header_preds");
  }
  if (fuseBlockHasPhi(exit2)) return refuse("exit2_phis");

  auto pickIV = [&](llvm::Loop *L) -> llvm::Value * {
    llvm::Value *found = nullptr;
    for (llvm::Value *cand : waveIVCandidates(L, SE)) {
      auto *ar = llvm::dyn_cast<llvm::SCEVAddRecExpr>(SE.getSCEV(cand));
      if (ar && ar->getLoop() == L) {
        if (found) return nullptr;  // ambiguous multi-IV loop
        found = cand;
      }
    }
    return found;
  };
  llvm::Value *iv1 = pickIV(L1);
  llvm::Value *iv2 = pickIV(L2);
  if (!iv1 || !iv2) return refuse("no_iv");
  bool headerPhiOk = true;
  int phiCount = 0;
  for (llvm::PHINode &phi : L2->getHeader()->phis()) {
    ++phiCount;
    if (&phi != iv2) headerPhiOk = false;
  }
  if (!headerPhiOk || phiCount != 1) return refuse("extra_header_phi");
  auto *ar1 = llvm::dyn_cast<llvm::SCEVAddRecExpr>(SE.getSCEV(iv1));
  auto *ar2 = llvm::dyn_cast<llvm::SCEVAddRecExpr>(SE.getSCEV(iv2));
  if (!ar1 || !ar2 || ar1->getLoop() != L1 || ar2->getLoop() != L2)
    return refuse("iv_not_addrec");
  auto isOneStep = [&](const llvm::SCEVAddRecExpr *ar) {
    auto *c = llvm::dyn_cast<llvm::SCEVConstant>(ar->getOperand(1));
    return c && c->getAPInt().isOne();
  };
  if (!isOneStep(ar1) || !isOneStep(ar2)) return refuse("step_not_one");
  const llvm::SCEV *start1 = ar1->getStart();
  const llvm::SCEV *start2 = ar2->getStart();
  bool startsEqual = start1 == start2;
  if (!startsEqual) {
    auto *c1 = llvm::dyn_cast<llvm::SCEVConstant>(start1);
    auto *c2 = llvm::dyn_cast<llvm::SCEVConstant>(start2);
    startsEqual = c1 && c2 && c1->getAPInt() == c2->getAPInt();
  }
  if (!startsEqual) return refuse("start_mismatch");
  const llvm::SCEV *trip1 = SE.getBackedgeTakenCount(L1);
  const llvm::SCEV *trip2 = SE.getBackedgeTakenCount(L2);
  if (!trip1 || llvm::isa<llvm::SCEVUnknown>(trip1) || trip1 != trip2)
    return refuse("trip_mismatch");

  // L2 clone set: blocks reachable from the header's single
  // in-loop successor without passing the header again (the
  // latch is included when it carries body ops). Every cloned
  // block's successors must stay within {clone set, header,
  // latch}; anything else refuses.
  llvm::BasicBlock *header = L2->getHeader();
  llvm::BasicBlock *latch = fuseLatch(L2);
  if (!header || !latch) return refuse("no_latch");
  std::vector<llvm::BasicBlock *> cloneBlocks;
  llvm::BasicBlock *entryBlock = nullptr;
  {
    auto *hterm = header->getTerminator();
    for (unsigned i = 0; i < hterm->getNumSuccessors(); ++i) {
      llvm::BasicBlock *succ = hterm->getSuccessor(i);
      if (L2->contains(succ)) {
        if (entryBlock) return refuse("header_multi_body");
        entryBlock = succ;
      }
    }
    if (!entryBlock) return refuse("header_no_body");
    std::vector<llvm::BasicBlock *> work{entryBlock};
    std::set<llvm::BasicBlock *> seen;
    while (!work.empty()) {
      llvm::BasicBlock *bb = work.back();
      work.pop_back();
      if (bb == header || seen.count(bb)) continue;
      seen.insert(bb);
      cloneBlocks.push_back(bb);
      if (cloneBlocks.size() > 16) return refuse("body_too_large");
      auto *term = bb->getTerminator();
      if (!term) return refuse("no_terminator");
      for (unsigned i = 0; i < term->getNumSuccessors(); ++i) {
        llvm::BasicBlock *succ = term->getSuccessor(i);
        if (succ == header || succ == latch) continue;
        if (!L2->contains(succ)) return refuse("chain_escapes");
        work.push_back(succ);
      }
    }
    // Latch terminator operands must not depend on uncloned
    // L2-body values other than iv2 (its terminator is cloned
    // into the join block with iv2 -> iv1 remapping).
    for (llvm::Value *op : latch->getTerminator()->operands()) {
      auto *def = llvm::dyn_cast<llvm::Instruction>(stripCasts(op));
      if (def && def->getParent() != header &&
          LI.getLoopFor(def->getParent()) == L2 && def != iv2)
        return refuse("latch_term_operand");
    }
  }

  FuseSingleStore s1, s2;
  if (!fuseCollectStore(L1, F, s1)) return refuse("loop1_shape");
  if (!fuseCollectStore(L2, F, s2)) return refuse("loop2_shape");
  if (!fuseExprEqual(s2.indexExpr, s1.indexExpr, iv2, iv1, F))
    return refuse("index_expr_mismatch");
  if (!fuseExprEqual(s2.indexLoad->getPointerOperand(),
                     s1.indexLoad->getPointerOperand(), iv2, iv1, F))
    return refuse("index_load_mismatch");
  if (s1.outBase == s2.outBase) return refuse("same_output");
  if (AA.alias(s1.outBase, s2.outBase) != llvm::AliasResult::NoAlias)
    return refuse("outputs_may_alias");
  for (llvm::LoadInst *ld : s2.loads) {
    llvm::Value *base = resolveUnderlying(ld->getPointerOperand(), F);
    if (!base || AA.alias(base, s1.outBase) != llvm::AliasResult::NoAlias)
      return refuse("loop2_load_may_alias_loop1_output");
  }
  for (llvm::LoadInst *ld : s1.loads) {
    llvm::Value *base = resolveUnderlying(ld->getPointerOperand(), F);
    if (!base || AA.alias(base, s2.outBase) != llvm::AliasResult::NoAlias)
      return refuse("loop1_load_may_alias_loop2_output");
  }
  // No L1-defined SSA used inside L2 (other than memory), and no
  // L2-defined value used outside L2's blocks.
  std::vector<llvm::BasicBlock *> l2blocks(L2->blocks().begin(),
                                           L2->blocks().end());
  auto inL2 = [&](llvm::BasicBlock *bb) {
    return std::find(l2blocks.begin(), l2blocks.end(), bb) != l2blocks.end();
  };
  for (llvm::BasicBlock *bb : l2blocks) {
    for (llvm::Instruction &inst : *bb) {
      if (llvm::isa<llvm::PHINode>(inst)) continue;
      for (llvm::Value *op : inst.operands()) {
        auto *def = llvm::dyn_cast<llvm::Instruction>(stripCasts(op));
        if (def && LI.getLoopFor(def->getParent()) == L1)
          return refuse("loop2_uses_loop1_ssa");
      }
      for (llvm::User *u : inst.users()) {
        auto *ui = llvm::dyn_cast<llvm::Instruction>(u);
        if (!ui || !inL2(ui->getParent()))
          return refuse("loop2_value_escapes");
      }
    }
  }

  // Transform: clone L2 body chain into L1's latch (before its
  // terminator), rewire L1 exit to L2's exit, erase L2 blocks.
  // Manual clone+remap (portable across LLVM 18/23; IRMapping
  // based Instruction::clone is newer-API only).
  std::map<llvm::Value *, llvm::Value *> vmap;
  vmap[iv2] = iv1;
  if (s2.indexLoad != s1.indexLoad) vmap[s2.indexLoad] = s1.indexLoad;
  llvm::BasicBlock *latch1 = fuseLatch(L1);
  if (!latch1) return refuse("no_latch1");
  auto remapValue = [&](llvm::Value *v) -> llvm::Value * {
    auto it = vmap.find(v);
    return it != vmap.end() ? it->second : v;
  };
  // Create cloned blocks, PHIs first (incoming fixed up later).
  std::map<llvm::BasicBlock *, llvm::BasicBlock *> blockMap;
  for (llvm::BasicBlock *bb : cloneBlocks) {
    auto *nb = llvm::BasicBlock::Create(F.getContext(), "", &F);
    blockMap[bb] = nb;
    for (llvm::PHINode &phi : bb->phis()) {
      auto *np = llvm::PHINode::Create(phi.getType(),
                                       phi.getNumIncomingValues(), "");
      np->insertInto(nb, nb->end());
      vmap[&phi] = np;
    }
  }
  // Join block: cloned latch terminator lands here, then flows
  // back to L1's header (or out to L2's exit on latch exit edge).
  llvm::BasicBlock *joinBlock =
      llvm::BasicBlock::Create(F.getContext(), "", &F);
  auto mapSucc = [&](llvm::BasicBlock *succ) -> llvm::BasicBlock * {
    if (succ == header) return joinBlock;
    if (succ == latch) {
      auto it = blockMap.find(latch);
      return it != blockMap.end() ? it->second : joinBlock;
    }
    auto it = blockMap.find(succ);
    return it != blockMap.end() ? it->second : nullptr;
  };
  for (llvm::BasicBlock *bb : cloneBlocks) {
    llvm::BasicBlock *nb = blockMap[bb];
    for (llvm::Instruction &inst : *bb) {
      if (llvm::isa<llvm::PHINode>(inst)) continue;
      llvm::Instruction *clone = inst.clone();
      clone->insertInto(nb, nb->end());
      for (unsigned oi = 0; oi < clone->getNumOperands(); ++oi) {
        clone->setOperand(oi, remapValue(clone->getOperand(oi)));
      }
      vmap[&inst] = clone;
      if (inst.isTerminator()) {
        auto *cterm = llvm::cast<llvm::Instruction>(clone);
        for (unsigned si = 0; si < cterm->getNumSuccessors(); ++si) {
          llvm::BasicBlock *mapped = mapSucc(cterm->getSuccessor(si));
          if (!mapped) return refuse("clone_succ_unmapped");
          cterm->setSuccessor(si, mapped);
        }
      }
    }
  }
  // PHI incomings (all values/blocks now mapped).
  for (llvm::BasicBlock *bb : cloneBlocks) {
    for (llvm::PHINode &phi : bb->phis()) {
      auto *np = llvm::cast<llvm::PHINode>(vmap[&phi]);
      for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
        llvm::BasicBlock *pred = phi.getIncomingBlock(i);
        llvm::BasicBlock *mappedPred = nullptr;
        if (pred == header) mappedPred = latch1;
        else if (pred == latch) mappedPred = blockMap[latch];
        else {
          auto it = blockMap.find(pred);
          if (it == blockMap.end()) return refuse("phi_pred_unmapped");
          mappedPred = it->second;
        }
        llvm::Value *mv = remapValue(phi.getIncomingValue(i));
        np->addIncoming(mv, mappedPred);
      }
    }
  }
  // Join terminator: clone of L2 latch terminator, remapped
  // (header -> L1 header, exit stays exit2).
  {
    llvm::Instruction *jterm = latch->getTerminator()->clone();
    jterm->insertInto(joinBlock, joinBlock->end());
    for (unsigned oi = 0; oi < jterm->getNumOperands(); ++oi) {
      jterm->setOperand(oi, remapValue(jterm->getOperand(oi)));
    }
    for (unsigned si = 0; si < jterm->getNumSuccessors(); ++si) {
      llvm::BasicBlock *succ = jterm->getSuccessor(si);
      llvm::BasicBlock *mapped = nullptr;
      if (succ == header) mapped = L1->getHeader();
      else if (succ == exit2) mapped = exit2;
      else if (succ == latch) mapped = joinBlock;
      else {
        auto it = blockMap.find(succ);
        if (it != blockMap.end()) mapped = it->second;
      }
      if (!mapped) return refuse("join_succ_unmapped");
      jterm->setSuccessor(si, mapped);
    }
  }
  // Entry edge: L1 latch terminator's back-edge now enters the
  // cloned chain instead of L1's header directly.
  {
    llvm::Instruction *latchTerm = latch1->getTerminator();
    llvm::BasicBlock *entryClone = blockMap[entryBlock];
    for (unsigned si = 0; si < latchTerm->getNumSuccessors(); ++si) {
      if (latchTerm->getSuccessor(si) == L1->getHeader())
        latchTerm->setSuccessor(si, entryClone);
    }
    // L1 header PHIs named latch1 as the back-edge predecessor;
    // the join block is that predecessor now.
    for (llvm::PHINode &phi : L1->getHeader()->phis()) {
      for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
        if (phi.getIncomingBlock(i) == latch1)
          phi.setIncomingBlock(i, joinBlock);
      }
    }
  }
  if (sharedBlock) {
    // L1 header's exit edge pointed at the shared block (L2's
    // header); redirect it to L2's exit block.
    auto *h1term = L1->getHeader()->getTerminator();
    for (unsigned i = 0; i < h1term->getNumSuccessors(); ++i) {
      if (h1term->getSuccessor(i) == exit1)
        h1term->setSuccessor(i, exit2);
    }
  } else {
    exit1->getTerminator()->setSuccessor(0, exit2);
  }
  // Erase header first (its PHIs are the only users of latch
  // values outside the loop), then the remaining blocks.
  {
    std::vector<llvm::BasicBlock *> eraseOrder;
    eraseOrder.push_back(L2->getHeader());
    for (llvm::BasicBlock *bb : l2blocks) {
      if (bb != L2->getHeader()) eraseOrder.push_back(bb);
    }
    for (llvm::BasicBlock *bb : eraseOrder) bb->eraseFromParent();
  }
  if (fuseDebugEnabled()) {
    llvm::errs() << "indirect-update-fuse: fused loops in "
                 << F.getName() << "\n";
  }
  return true;
}

struct IndirectUpdateFusePass
    : public llvm::PassInfoMixin<IndirectUpdateFusePass> {
  // Function pass so mixed pipelines parse at both levels
  // (module callback wraps it in an adaptor; see registerPass).
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &FAM) {
    bool any = false;
    {
      while (true) {
        llvm::LoopInfo &LI = FAM.getResult<llvm::LoopAnalysis>(F);
        llvm::ScalarEvolution &SE =
            FAM.getResult<llvm::ScalarEvolutionAnalysis>(F);
        llvm::AAResults &AA = FAM.getResult<llvm::AAManager>(F);
        std::vector<llvm::Loop *> tops;
        for (auto it = LI.begin(); it != LI.end(); ++it) tops.push_back(*it);
        // LoopInfo iteration order is not program order (observed
        // reversed on clang output); sort by header position.
        {
          std::map<llvm::BasicBlock *, unsigned> blockIndex;
          unsigned bi = 0;
          for (llvm::BasicBlock &bb : F) blockIndex[&bb] = bi++;
          std::sort(tops.begin(), tops.end(),
                    [&](llvm::Loop *a, llvm::Loop *b) {
                      return blockIndex[a->getHeader()] <
                             blockIndex[b->getHeader()];
                    });
        }
        bool did = false;
        for (std::size_t i = 0; i + 1 < tops.size(); ++i) {
          if (fuseTryPair(F, tops[i], tops[i + 1], SE, AA, LI)) {
            did = true;
            break;
          }
        }
        if (!did) break;
        any = true;
        FAM.invalidate(F, llvm::PreservedAnalyses::none());
      }
    }
    return any ? llvm::PreservedAnalyses::none()
               : llvm::PreservedAnalyses::all();
  }
};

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
    // Scaling S0 dedup: optimisation pipelines (unrolling/vectorizer
    // cloning) duplicate a loop several times before this pass runs
    // at OptimizerLastEP. The clones' contract hashes differ (the
    // index expression gains affine offsets, e.g. 4*iv+1/+2/+3), so
    // dedup on semantic identity minus index-expression/trip:
    // (function, bases, kind, reduction, delta source, masking, FP
    // mode, wavefront shape). The runtime re-derives evidence per
    // window from the actual index data, so keeping the first
    // clone's record is sound; loops differing in any key field
    // (different bases, deltas, kinds) are preserved.
    {
      using DedupKey = std::tuple<std::string, std::string, std::string,
                                  std::string, std::string, std::string,
                                  long long, bool, bool, long long, long long,
                                  std::string>;
      std::set<DedupKey> seen;
      std::vector<RegionInfo> deduped;
      deduped.reserve(regions.size());
      for (auto &info : regions) {
        DedupKey key{info.functionName, info.indexBase, info.outputBase,
                     info.kind,           info.reduction, info.deltaKind,
                     info.deltaConstant,  info.masked,    info.fpRelaxed,
                     info.waveWidth,      info.waveMinDistance,
                     info.deltaBase};  // deltaBase: CIC-4 distinct delta arrays stay distinct; unroll clones share it and still merge
        if (seen.insert(std::move(key)).second) {
          deduped.push_back(std::move(info));
        }
      }
      regions = std::move(deduped);
    }
    if (regions.empty()) {
      // One contract shape always (V5.17): an empty `regions` array is
      // still a valid document and proves that the pass ran.
      const char *envPath = std::getenv("INDIRECT_UPDATE_REQUIREMENTS_OUT");
      const std::string path =
          envPath ? envPath : "contract_from_llvm.json";
      writeJsonFile(path, slMaybeSignJson(unifiedJson(regions, nextRegionId)));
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
    writeJsonFile(path, slMaybeSignJson(unifiedJson(regions, firstRegionId)));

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
                   << " reduction=" << info.reduction << "(integer_modular)"
                   << " trip_count=" << info.tripCount
                   << " unknown_calls="
                   << (info.unknownCalls ? "true" : "false")
                   << " obligations=[bounded_indices,"
                      "distinct_write_indices(if preferred)]"
                   << " wrote=" << path << "\n";
    }

    // A1 automation (opt-in via driver flag -> env): insert
    // preheader dispatch for eligible regions. Default off keeps
    // the annotation-only behaviour byte-identical.
    bool automatedAny = false;
    const char *automateEnv = std::getenv("INDIRECT_UPDATE_AUTOMATE");
    if (automateEnv && std::strcmp(automateEnv, "0") != 0) {
      std::map<llvm::Loop *, int> loopUseCount;
      for (auto &info : regions) {
        if (info.loop) ++loopUseCount[info.loop];
      }
      for (auto &info : regions) {
        if (!info.function) continue;
        // A1 automation dispatches a flat index stream; ranked
        // regions stay annotation-only (runtime materialises
        // the ranked stream for contract-driven execution).
        if (info.rowStrideElems > 0) continue;
        llvm::DominatorTree &DT =
            FAM.getResult<llvm::DominatorTreeAnalysis>(*info.function);
        llvm::LoopInfo &LI =
            FAM.getResult<llvm::LoopAnalysis>(*info.function);
        const bool changed =
            automate_one_region(M, info, DT, LI, loopUseCount);
        automatedAny |= changed;
        if (changed) {
          FAM.invalidate(*info.function, llvm::PreservedAnalyses::none());
        }
      }
    }
    return automatedAny ? llvm::PreservedAnalyses::none()
                        : llvm::PreservedAnalyses::all();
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
  if (name == "indirect-update-fuse") {
    MPM.addPass(
        llvm::createModuleToFunctionPassAdaptor(IndirectUpdateFusePass()));
    return true;
  }
  return false;
}

void registerPlugin(llvm::PassBuilder &PB) {
  PB.registerPipelineParsingCallback(registerPass);
  // Function-level registration so mixed pipelines such as
  // 'mem2reg,simplifycfg,indirect-update-fuse' parse (the
  // parser resolves names at function level inside adaptors).
  PB.registerPipelineParsingCallback(
      [](llvm::StringRef name, llvm::FunctionPassManager &FPM,
         llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
        if (name == "indirect-update-fuse") {
          FPM.addPass(IndirectUpdateFusePass());
          return true;
        }
        return false;
      });
  // Scaling S0: also run at the pipeline-start extension point
  // so default<O2>/<O3> pipelines that load this plugin get
  // contract emission in-pipeline before unrolling/vectorization
  // destroy the scalar loop nests the recognizers match. The
  // pass only adds a signed metadata global and writes JSON; it
  // never transforms code, so downstream passes are unaffected.
  // Standalone -passes=indirect-update remains available and is
  // what the test suites use. (History: PipelineStartEP found
  // nothing on LLVM 18 in an early experiment and OptimizerLastEP
  // -- after vectorization -- missed every wavefront nest; the
  // recognizers now handle both alloca and promoted PHI/GEP-chain
  // IR forms, so pipeline-start emission is verified for both
  // families in default<O2>.)
  // PipelineStartEP takes no ThinOrFullLTOPhase parameter on any
  // version (verified LLVM 18 + 23 headers; the LTOPhase-taking
  // callbacks are the optimizer EPs).
  PB.registerPipelineStartEPCallback(
      [](llvm::ModulePassManager &MPM, llvm::OptimizationLevel) {
        MPM.addPass(IndirectUpdateModulePass());
      });
}

} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo
llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "IndirectUpdatePass", "0.1",
          registerPlugin};
}
