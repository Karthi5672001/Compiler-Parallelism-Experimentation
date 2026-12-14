// MLIR pass: recognise indirect-update regions and emit semantic
// requirements.
//
// Recognised shape (inside scf.for or affine.for):
//
//   %idx    = memref.load %index[%i] : memref<...xi32>
//   %idxIx  = arith.index_cast %idx : i32 to index
//   %old    = memref.load %A[%idxIx] : memref<...xi64>
//   %new    = arith.addi %old, %delta : i64
//   memref.store %new, %A[%idxIx] : memref<...xi64>
//
// The index expression may be arbitrary peelable integer arithmetic
// (including affine.apply). Structured loop bounds let the emitted
// contract derive evidence budgets and the parallel threshold from
// the trip count instead of defaulting them.
//
// Each recognised loop is tagged with a `semantic.region_id`
// attribute and gets its own requirement record.

#include "mlir/Config/mlir-config.h"
#include <set>
#include "SemanticLeases/SemanticLeasesPass.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"

#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/JSON.h"
#include <array>
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"

#include <algorithm>
#include <map>
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>

using namespace mlir;

namespace {

bool isPeelableIntegerOp(Operation *op) {
  return isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::AndIOp,
             arith::OrIOp, arith::XOrIOp, arith::ShLIOp, arith::ShRUIOp,
             arith::ShRSIOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
             arith::IndexCastOp, arith::IndexCastUIOp>(op);
}

// Find the array-element load inside an index expression and return the
// memref that is being indexed. Both memref.load and affine.load are
// recognised so the same index expression peeling works for either dialect.
// When `subscript` is non-null it receives the load's first index operand
// (the subscript of the index array itself).
Value findIndexLoad(Value value, Value *subscript = nullptr, int depth = 0) {
  if (!value || depth > 8) {
    return Value();
  }
  if (auto load = value.getDefiningOp<memref::LoadOp>()) {
    if (subscript && !load.getIndices().empty()) {
      *subscript = load.getIndices().front();
    }
    return load.getMemref();
  }
  if (auto load = value.getDefiningOp<affine::AffineLoadOp>()) {
    if (subscript && !load.getIndices().empty()) {
      *subscript = load.getIndices().front();
    }
    return load.getMemref();
  }
  if (auto ext = value.getDefiningOp<tensor::ExtractOp>()) {
    if (subscript && !ext.getIndices().empty()) {
      *subscript = ext.getIndices().front();
    }
    return ext.getTensor();
  }
  if (auto apply = value.getDefiningOp<affine::AffineApplyOp>()) {
    for (Value operand : apply.getOperands()) {
      if (Value found = findIndexLoad(operand, subscript, depth + 1)) {
        return found;
      }
    }
    return Value();
  }
  Operation *def = value.getDefiningOp();
  if (def && isPeelableIntegerOp(def)) {
    for (Value operand : def->getOperands()) {
      if (Value found = findIndexLoad(operand, subscript, depth + 1)) {
        return found;
      }
    }
  }
  return Value();
}

long long constantIndex(Value value, bool &ok) {
  if (auto constant = value.getDefiningOp<arith::ConstantIndexOp>()) {
    return constant.value();
  }
  if (auto constant = value.getDefiningOp<arith::ConstantIntOp>()) {
    return constant.value();
  }
  if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
    if (auto attr = dyn_cast<IntegerAttr>(constant.getValue())) {
      return attr.getInt();
    }
  }
  ok = false;
  return 0;
}

// Classification of the index-array subscript in terms of the loop
// induction variable: index = scale * iv + offset. Mirrors the LLVM
// frontend's index_expression contract (BUGS #15).
struct IndexExpr {
  std::string kind = "unknown";
  std::string iv = "iv";
  std::string form;
  long long scale = 1;
  long long offset = 0;
  bool hasScale = false;
  bool hasOffset = false;
};

std::string indexExpressionForm(const IndexExpr &expr) {
  if (expr.kind == "unknown") {
    return "";
  }
  if (expr.kind == "offset") {
    return expr.hasOffset && expr.offset != 0
               ? "iv" + std::string(expr.offset > 0 ? "+" : "") +
                     std::to_string(expr.offset)
               : "iv";
  }
  if (expr.kind == "scaled") {
    return std::to_string(expr.scale) + "*iv";
  }
  return std::to_string(expr.scale) + "*iv" +
         (expr.offset >= 0 ? "+" : "") + std::to_string(expr.offset);
}

bool matchAffineExpr(AffineExpr expr, long long &scale, long long &offset,
                     int depth = 0) {
  if (!expr || depth > 8) {
    return false;
  }
  if (auto constant = dyn_cast<AffineConstantExpr>(expr)) {
    scale = 0;
    offset = constant.getValue();
    return true;
  }
  if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
    // Only single-dim maps are in scope; position 0 is the loop IV.
    if (dim.getPosition() != 0) {
      return false;
    }
    scale = 1;
    offset = 0;
    return true;
  }
  auto binary = dyn_cast<AffineBinaryOpExpr>(expr);
  if (!binary) {
    return false;
  }
  long long lhsScale = 0, lhsOffset = 0, rhsScale = 0, rhsOffset = 0;
  switch (binary.getKind()) {
  case AffineExprKind::Add:
    if (!matchAffineExpr(binary.getLHS(), lhsScale, lhsOffset, depth + 1) ||
        !matchAffineExpr(binary.getRHS(), rhsScale, rhsOffset, depth + 1)) {
      return false;
    }
    if (lhsScale != 0 && rhsScale != 0 && lhsScale != rhsScale) {
      return false;
    }
    scale = lhsScale + rhsScale;
    offset = lhsOffset + rhsOffset;
    return true;
  case AffineExprKind::Mul:
    for (int constantSide = 0; constantSide < 2; ++constantSide) {
      auto constant = dyn_cast<AffineConstantExpr>(
          constantSide == 0 ? binary.getLHS() : binary.getRHS());
      if (!constant) {
        continue;
      }
      if (!matchAffineExpr(constantSide == 0 ? binary.getRHS()
                                             : binary.getLHS(),
                           lhsScale, lhsOffset, depth + 1)) {
        return false;
      }
      scale = lhsScale * constant.getValue();
      offset = lhsOffset * constant.getValue();
      return true;
    }
    return false;
  default:
    return false;
  }
}

bool matchConstantInt(Value value, long long &out) {
  Operation *def = value.getDefiningOp();
  if (!def) {
    return false;
  }
  if (auto constant = dyn_cast<arith::ConstantIndexOp>(def)) {
    out = constant.value();
    return true;
  }
  if (auto constant = dyn_cast<arith::ConstantIntOp>(def)) {
    out = constant.value();
    return true;
  }
  if (auto constant = dyn_cast<arith::ConstantOp>(def)) {
    if (auto attr = dyn_cast<IntegerAttr>(constant.getValue())) {
      out = attr.getInt();
      return true;
    }
  }
  return false;
}

bool matchAffineValue(Value value, Value inductionVar, long long &scale,
                      long long &offset, int depth = 0) {
  if (!value || depth > 8) {
    return false;
  }
  Operation *def = value.getDefiningOp();
  while (def && isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
                    arith::IndexCastOp, arith::IndexCastUIOp>(def)) {
    value = def->getOperand(0);
    def = value.getDefiningOp();
  }
  if (value == inductionVar) {
    scale = 1;
    offset = 0;
    return true;
  }
  long long constantValue = 0;
  if (matchConstantInt(value, constantValue)) {
    scale = 0;
    offset = constantValue;
    return true;
  }
  if (def) {
    if (auto apply = dyn_cast<affine::AffineApplyOp>(def)) {
      if (apply.getAffineMap().getNumDims() == 1 &&
          apply.getAffineMap().getNumResults() == 1) {
        return matchAffineExpr(apply.getAffineMap().getResult(0), scale,
                               offset, depth + 1);
      }
      return false;
    }
  }
  if (!def || def->getNumOperands() != 2) {
    return false;
  }

  const bool isAdd = isa<arith::AddIOp>(def);
  const bool isSub = isa<arith::SubIOp>(def);
  const bool isMul = isa<arith::MulIOp>(def);
  const bool isShl = isa<arith::ShLIOp>(def);
  if (!isAdd && !isSub && !isMul && !isShl) {
    return false;
  }

  Value lhs = def->getOperand(0);
  Value rhs = def->getOperand(1);
  if (isAdd || isSub) {
    long long lhsScale = 0, lhsOffset = 0, rhsScale = 0, rhsOffset = 0;
    if (!matchAffineValue(lhs, inductionVar, lhsScale, lhsOffset, depth + 1) ||
        !matchAffineValue(rhs, inductionVar, rhsScale, rhsOffset, depth + 1)) {
      return false;
    }
    if (isSub) {
      rhsScale = -rhsScale;
      rhsOffset = -rhsOffset;
    }
    if (lhsScale != 0 && rhsScale != 0 && lhsScale != rhsScale) {
      return false;
    }
    scale = lhsScale + rhsScale;
    offset = lhsOffset + rhsOffset;
    return true;
  }
  if (isMul) {
    for (int constantSide = 0; constantSide < 2; ++constantSide) {
      long long factor = 0;
      if (!matchConstantInt(constantSide == 0 ? lhs : rhs, factor)) {
        continue;
      }
      long long innerScale = 0, innerOffset = 0;
      if (!matchAffineValue(constantSide == 0 ? rhs : lhs, inductionVar,
                            innerScale, innerOffset, depth + 1)) {
        return false;
      }
      scale = innerScale * factor;
      offset = innerOffset * factor;
      return true;
    }
    return false;
  }
  // Shift left by a constant is multiplication by 2^k.
  long long shiftAmount = 0;
  long long innerScale = 0, innerOffset = 0;
  if (!matchConstantInt(rhs, shiftAmount) || shiftAmount < 0 ||
      shiftAmount >= 63 ||
      !matchAffineValue(lhs, inductionVar, innerScale, innerOffset,
                        depth + 1)) {
    return false;
  }
  const long long factor = 1LL << shiftAmount;
  scale = innerScale * factor;
  offset = innerOffset * factor;
  return true;
}

IndexExpr classifyIndexExpression(Value subscript, Value inductionVar) {
  IndexExpr expr;
  long long scale = 0, offset = 0;
  if (!matchAffineValue(subscript, inductionVar, scale, offset)) {
    return expr;
  }
  expr.scale = scale;
  expr.offset = offset;
  expr.hasScale = true;
  expr.hasOffset = true;
  if (scale == 1) {
    expr.kind = "offset";
    expr.hasScale = false;
  } else if (offset == 0) {
    expr.kind = "scaled";
    expr.hasOffset = false;
  } else {
    expr.kind = "affine";
  }
  return expr;
}

// -1 is reserved for an unknown/dynamic bound; 0 means provably empty.
std::optional<long long> scfTripCount(scf::ForOp loop) {
  bool lowerKnown = true;
  bool upperKnown = true;
  bool stepKnown = true;
  const long long lower = constantIndex(loop.getLowerBound(), lowerKnown);
  const long long upper = constantIndex(loop.getUpperBound(), upperKnown);
  const long long step = constantIndex(loop.getStep(), stepKnown);
  if (!lowerKnown || !upperKnown || !stepKnown || step <= 0) {
    return std::nullopt;
  }
  if (upper <= lower) {
    return 0;
  }
  return (upper - lower + step - 1) / step;
}

std::optional<long long> affineTripCount(affine::AffineForOp loop) {
  const std::optional<int64_t> lower = loop.getConstantLowerBound();
  const std::optional<int64_t> upper = loop.getConstantUpperBound();
  const int64_t step = loop.getStepAsInt();
  if (!lower || !upper || step <= 0) {
    return std::nullopt;
  }
  if (*upper <= *lower) {
    return 0;
  }
  return (*upper - *lower + step - 1) / step;
}

struct DetectedRegion {
  Operation *loop = nullptr;
  // Real SSA values backing the index and output buffers. Names are
  // resolved from the IR at emission time (never hardcoded).
  Value indexBaseValue;
  Value outputBaseValue;
  std::string indexBase;
  std::string outputBase;
  // Owning function, so a module-level document is attributable.
  std::string functionName;
  IndexExpr indexExpr;
  bool unknownCalls = false;
  long long tripCount = -1;
  // V5.17: distinct memref arguments can still alias at a call site,
  // so MLIR conservatively emits a runtime obligation unless the
  // shared-base test refuses the region.
  std::string indexOutputAlias = "required";
  // Stage-15 broadening: reduction op + delta source + masking.
  std::string reduction = "addition";
  std::string deltaKind = "work";  // work | constant | array
  // FP relaxed regions (arith.addf RMW; mirrors LLVM pass):
  // semantics/value_width/numerical mode switch on fpRelaxed.
  bool fpRelaxed = false;
  long long fpBits = 64;
  long long deltaConstant = 0;
  Value deltaBaseValue;
  std::string deltaBase;
  bool masked = false;
  std::string kind = "indirect_update";
  bool wavefront = false;
  long long waveWidth = 0;
  long long waveMinDistance = 0;
  // Schema v2 ranked destinations: flat = row*rowStrideElems+idx
  // with row = iter/tripCount (0 = flat legacy).
  long long rowStrideElems = 0;
  std::vector<std::pair<std::string, std::string>> memoryClasses;
  std::string requirementsHash;
};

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

std::string regionHash(const DetectedRegion &info) {
  std::string canonical;
  canonical += info.functionName;
  canonical += "|" + info.indexBase;
  canonical += "|" + info.outputBase;
  canonical += "|trip=" + std::to_string(info.tripCount);
  canonical += "|expr=" + info.indexExpr.kind + ":" +
               std::to_string(info.indexExpr.scale) + ":" +
               std::to_string(info.indexExpr.offset);
  canonical += "|alias=" + info.indexOutputAlias;
  canonical += "|wrap=00";
  canonical += "|unknown_calls=" +
               std::string(info.unknownCalls ? "true" : "false");
  canonical += "|op=" + info.reduction + "|delta=" + info.deltaKind + ":" +
               std::to_string(info.deltaConstant) +
               "|fp=" +
               std::string(info.fpRelaxed ? std::to_string(info.fpBits) : "0") +
               "|masked=" + std::string(info.masked ? "1" : "0") +
               "|kind=" + info.kind +
               "|wave=" + std::to_string(info.waveWidth) + ":" +
               std::to_string(info.waveMinDistance) +
               (info.rowStrideElems > 0
                    ? "|stride=" + std::to_string(info.rowStrideElems)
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

// Print a value using the same SSA spelling the IR printer uses. This
// yields a real symbol reference (e.g. "%arg0", "%alloc") instead of a
// fabricated identifier; an unresolved value is serialized as null.
std::string valueName(Value value, AsmState &state) {
  if (!value) {
    return std::string();
  }
  std::string name;
  llvm::raw_string_ostream os(name);
  value.printAsOperand(os, state);
  return name;
}

std::string jsonStringOrNull(const std::string &value) {
  if (value.empty()) {
    return "null";
  }
  std::string escaped;
  escaped.reserve(value.size() + 2);
  escaped.push_back('"');
  for (char c : value) {
    if (c == '"' || c == '\\') {
      escaped.push_back('\\');
    }
    escaped.push_back(c);
  }
  escaped.push_back('"');
  return escaped;
}

// Resolve memref views (cast/reinterpret/subview/reshape/...) to the
// underlying buffer. Two views with the same base may alias; the
// pass refuses such regions unless their static element ranges are
// provably disjoint (see staticMemrefRange). Distinct bases are
// treated as disjoint-at-runtime-obligation, which is the same
// policy the LLVM frontend documents.
Value resolveMemrefBase(Value value) {
  for (int depth = 0; depth < 16; ++depth) {
    Operation *def = value.getDefiningOp();
    if (!def) {
      break;
    }
    auto view = dyn_cast<ViewLikeOpInterface>(def);
    if (!view) {
      break;
    }
    value = view.getViewSource();
  }
  return value;
}

struct StaticMemrefRange {
  long long begin_bytes;
  long long end_bytes;
};

// V7.0 Tier-2 disjoint-view analysis: the static byte hull of a
// rank-1 memref view, following subview/cast chains with static
// strides (affine composition). Returns nullopt for anything
// dynamic, ranked, or element-type-changing -- conservative
// refusals upstream. Strided views use the hull
// [offset, offset + (size-1)*stride], which is sound (a superset
// of accessed elements) though not exact for interleavings.
std::optional<StaticMemrefRange> staticMemrefRange(Value value) {
  auto outerType = llvm::dyn_cast<MemRefType>(value.getType());
  if (!outerType || outerType.getRank() != 1) {
    return std::nullopt;
  }
  const int bits = outerType.getElementType().getIntOrFloatBitWidth();
  if (bits <= 0) {
    return std::nullopt;
  }
  const long long elemBytes = (bits + 7) / 8;

  auto elemBytesOf = [](Value v) -> std::optional<long long> {
    auto type = llvm::dyn_cast<MemRefType>(v.getType());
    if (!type || type.getRank() != 1) {
      return std::nullopt;
    }
    const int b = type.getElementType().getIntOrFloatBitWidth();
    if (b <= 0) {
      return std::nullopt;
    }
    return (b + 7) / 8;
  };

  // Affine composition through the view chain: an index p into the
  // outermost view maps to base element affineOffset +
  // affineStride * p. Subviews contribute offset/stride factors;
  // only the outermost size bounds p, so inner dynamic sizes do not
  // matter, but every offset/stride on the chain must be static.
  __int128 affineOffset = 0;
  __int128 affineStride = 1;
  std::optional<long long> sizeElems;
  for (int depth = 0; depth < 16; ++depth) {
    Operation *def = value.getDefiningOp();
    if (!def) {
      break;
    }
    if (auto subview = dyn_cast<memref::SubViewOp>(def)) {
      if (elemBytesOf(value) != elemBytes) {
        return std::nullopt;
      }
      const auto strides = subview.getStaticStrides();
      const auto offsets = subview.getStaticOffsets();
      const auto sizes = subview.getStaticSizes();
      if (strides.size() != 1 || strides[0] == ShapedType::kDynamic ||
          strides[0] <= 0 || offsets.size() != 1 ||
          offsets[0] == ShapedType::kDynamic || offsets[0] < 0 ||
          sizes.size() != 1) {
        return std::nullopt;
      }
      if (!sizeElems) {
        if (sizes[0] == ShapedType::kDynamic || sizes[0] <= 0) {
          return std::nullopt;
        }
        sizeElems = sizes[0];
      }
      affineOffset += affineStride * static_cast<__int128>(offsets[0]);
      affineStride *= static_cast<__int128>(strides[0]);
      value = subview.getSource();
      continue;
    }
    if (auto cast = dyn_cast<memref::CastOp>(def)) {
      if (elemBytesOf(value) != elemBytes) {
        return std::nullopt;
      }
      value = cast.getSource();
      continue;
    }
    break;
  }
  if (!sizeElems) {
    auto baseType = llvm::dyn_cast<MemRefType>(value.getType());
    if (!baseType || baseType.getRank() != 1 ||
        baseType.getDimSize(0) == ShapedType::kDynamic) {
      return std::nullopt;
    }
    sizeElems = baseType.getDimSize(0);
  }
  const __int128 beginElems = affineOffset;
  const __int128 endElems =
      affineOffset + affineStride * (*sizeElems - 1) + 1;
  const __int128 kLimit = static_cast<__int128>(9e18);
  if (beginElems < 0 || endElems > kLimit) {
    return std::nullopt;
  }
  return StaticMemrefRange{static_cast<long long>(beginElems * elemBytes),
                           static_cast<long long>(endElems * elemBytes)};
}

bool rangesDisjoint(const StaticMemrefRange &a, const StaticMemrefRange &b) {
  return a.end_bytes <= b.begin_bytes || b.end_bytes <= a.begin_bytes;
}

// -----------------------------------------------------------------
// Dynamic-offset ranges (loose end): affine expressions over SSA
// index values for subview offsets/sizes, composed through the
// same view chain as the static analysis. Disjointness is proven
// only when the gap expression is identically zero (adjacent
// ranges) or a non-negative constant -- both sound for every
// assignment to the symbolic values, no sign assumptions needed.
// Strides must still be static constants; everything else bails.
struct AffineExpr {
  struct ValueLess {
    bool operator()(Value a, Value b) const { return a.getImpl() < b.getImpl(); }
  };
  using Terms = std::map<Value, long long, ValueLess>;
  long long constant = 0;
  Terms terms;

  AffineExpr& operator+=(const AffineExpr& rhs) {
    constant += rhs.constant;
    for (const auto& [v, c] : rhs.terms) {
      long long& slot = terms[v];
      slot += c;
      if (slot == 0) terms.erase(v);
    }
    return *this;
  }
  AffineExpr scaled(long long factor) const {
    AffineExpr out;
    out.constant = constant * factor;
    for (const auto& [v, c] : terms) {
      out.terms[v] = c * factor;
    }
    return out;
  }
  bool isZero() const { return constant == 0 && terms.empty(); }
  bool isConstantNonNegative() const {
    return terms.empty() && constant >= 0;
  }
};

AffineExpr operator-(AffineExpr lhs, const AffineExpr& rhs) {
  lhs.constant -= rhs.constant;
  for (const auto& [v, c] : rhs.terms) {
    long long& slot = lhs.terms[v];
    slot -= c;
    if (slot == 0) lhs.terms.erase(v);
  }
  return lhs;
}

std::optional<AffineExpr> affineOf(Value value) {
  if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
    if (auto intAttr = llvm::dyn_cast<IntegerAttr>(constant.getValueAttr())) {
      AffineExpr out;
      out.constant = intAttr.getInt();
      return out;
    }
    return std::nullopt;
  }
  if (auto add = value.getDefiningOp<arith::AddIOp>()) {
    auto lhs = affineOf(add.getLhs());
    auto rhs = affineOf(add.getRhs());
    if (!lhs || !rhs) return std::nullopt;
    *lhs += *rhs;
    return lhs;
  }
  if (auto sub = value.getDefiningOp<arith::SubIOp>()) {
    auto lhs = affineOf(sub.getLhs());
    auto rhs = affineOf(sub.getRhs());
    if (!lhs || !rhs) return std::nullopt;
    return *lhs - *rhs;
  }
  if (auto mul = value.getDefiningOp<arith::MulIOp>()) {
    auto lhs = affineOf(mul.getLhs());
    auto rhs = affineOf(mul.getRhs());
    if (!lhs || !rhs) return std::nullopt;
    if (lhs->terms.empty()) return rhs->scaled(lhs->constant);
    if (rhs->terms.empty()) return lhs->scaled(rhs->constant);
    return std::nullopt;  // nonlinear
  }
  if (auto cast = value.getDefiningOp<arith::IndexCastOp>()) {
    return affineOf(cast.getOperand());
  }
  AffineExpr atom;
  atom.terms[value] = 1;
  return atom;
}

struct AffineRange {
  AffineExpr begin;  // first accessed element (hull)
  AffineExpr end;    // one past the last accessed element (hull)
  // Atoms proven non-negative in valid executions: a value used
  // directly as a subview size (single-atom size expression), or a
  // memref.dim result. Used to prove symbolic gaps >= 0.
  std::set<Value, AffineExpr::ValueLess> nonNegativeAtoms;
};

std::optional<AffineRange> affineMemrefRange(Value value) {
  auto outerType = llvm::dyn_cast<MemRefType>(value.getType());
  if (!outerType || outerType.getRank() != 1) {
    return std::nullopt;
  }
  auto elemBytesOf = [](Value v) -> std::optional<long long> {
    auto type = llvm::dyn_cast<MemRefType>(v.getType());
    if (!type || type.getRank() != 1) return std::nullopt;
    const int b = type.getElementType().getIntOrFloatBitWidth();
    if (b <= 0) return std::nullopt;
    return (b + 7) / 8;
  };
  const auto outerBytes = elemBytesOf(value);
  if (!outerBytes) return std::nullopt;

  AffineExpr offset;
  long long strideProd = 1;
  std::optional<AffineExpr> sizeExpr;
  for (int depth = 0; depth < 16; ++depth) {
    Operation* def = value.getDefiningOp();
    if (!def) break;
    if (auto subview = dyn_cast<memref::SubViewOp>(def)) {
      if (elemBytesOf(value) != outerBytes) return std::nullopt;
      const auto strides = subview.getStaticStrides();
      if (strides.size() != 1 || strides[0] == ShapedType::kDynamic ||
          strides[0] <= 0 || subview.getOffsets().size() != 1 ||
          subview.getSizes().size() != 1) {
        return std::nullopt;
      }
      auto offsetExpr = affineOf(subview.getOffsets()[0]);
      if (!offsetExpr) return std::nullopt;
      offset += offsetExpr->scaled(strideProd);
      strideProd *= strides[0];
      if (!sizeExpr) {
        sizeExpr = affineOf(subview.getSizes()[0]);
        if (!sizeExpr) return std::nullopt;
      }
      value = subview.getSource();
      continue;
    }
    if (auto cast = dyn_cast<memref::CastOp>(def)) {
      if (elemBytesOf(value) != outerBytes) return std::nullopt;
      value = cast.getSource();
      continue;
    }
    break;
  }
  if (!sizeExpr) {
    auto baseType = llvm::dyn_cast<MemRefType>(value.getType());
    if (!baseType || baseType.getRank() != 1 ||
        baseType.getDimSize(0) == ShapedType::kDynamic) {
      return std::nullopt;
    }
    AffineExpr dim;
    dim.constant = baseType.getDimSize(0);
    sizeExpr = dim;
  }
  AffineRange range;
  range.begin = offset;
  // end = offset + strideProd * (size - 1) + 1
  //     = offset + strideProd * size + (1 - strideProd)
  AffineExpr end = offset;
  end += sizeExpr->scaled(strideProd);
  end.constant += (1 - strideProd);
  range.end = end;
  if (sizeExpr->terms.size() == 1 &&
      sizeExpr->terms.begin()->second == 1) {
    range.nonNegativeAtoms.insert(sizeExpr->terms.begin()->first);
  }
  for (const auto& [atom, coeff] : sizeExpr->terms) {
    (void)coeff;
    if (atom.getDefiningOp<memref::DimOp>()) {
      range.nonNegativeAtoms.insert(atom);
    }
  }
  return range;
}

bool affineRangesDisjoint(const AffineRange& a, const AffineRange& b) {
  const AffineExpr gap1 = b.begin - a.end;
  const AffineExpr gap2 = a.begin - b.end;
  // gap >= 0 for all assignments when its constant is non-negative
  // and every symbolic term has a positive coefficient on an atom
  // proven non-negative (direct size atoms / memref.dim results).
  auto provablyNonNegative = [&](const AffineExpr& gap) {
    if (gap.constant < 0) return false;
    for (const auto& [atom, coeff] : gap.terms) {
      if (coeff <= 0) return false;
      if (!a.nonNegativeAtoms.count(atom) &&
          !b.nonNegativeAtoms.count(atom)) {
        return false;
      }
    }
    return true;
  };
  return gap1.isZero() || gap2.isZero() ||
         gap1.isConstantNonNegative() || gap2.isConstantNonNegative() ||
         provablyNonNegative(gap1) || provablyNonNegative(gap2);
}

// Strip index-width conversions that do not change the address. Used to
// compare a reload with the store it feeds (BUGS #4): the two indices
// may be spelled with different casts but still name the same element.
Value stripIndexCasts(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    if (!isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
             arith::IndexCastOp, arith::IndexCastUIOp>(def)) {
      break;
    }
    value = def->getOperand(0);
  }
  return value;
}

// memref.cast preserves the element addressing; other views may shift
// it, so they are not normalized here (that would be unsound when
// deciding whether a load and a store touch the same element).
Value resolveMemrefIdentity(Value value) {
  while (auto cast = value.getDefiningOp<memref::CastOp>()) {
    value = cast.getSource();
  }
  return value;
}

bool sameAddress(Value lhsMemref, OperandRange lhsIndices, Value rhsMemref,
                 OperandRange rhsIndices) {
  if (resolveMemrefIdentity(lhsMemref) != resolveMemrefIdentity(rhsMemref)) {
    return false;
  }
  if (lhsIndices.size() != rhsIndices.size()) {
    return false;
  }
  for (size_t i = 0; i < lhsIndices.size(); ++i) {
    if (stripIndexCasts(lhsIndices[i]) != stripIndexCasts(rhsIndices[i])) {
      return false;
    }
  }
  return true;
}

bool matchLoop(Operation *loop, Value inductionVar,
               std::optional<long long> tripCount,
               std::vector<DetectedRegion> &infos) {
  if (!isa<scf::ForOp, affine::AffineForOp>(loop)) {
    return false;
  }

  // Calls are scoped to this loop body. Nested loops are handled by
  // their own matchLoop invocation, so do not let a call inside one
  // poison the outer region (BUGS #10).
  bool unknownCalls = false;
  loop->walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
    if (op != loop && isa<scf::ForOp, affine::AffineForOp>(op)) {
      return WalkResult::skip();
    }
    if (isa<func::CallOp, func::CallIndirectOp>(op)) {
      unknownCalls = true;
    }
    return WalkResult::advance();
  });

  bool found = false;
  // Multi-insert loops: distinct output containers in one loop
  // body are independent regions (e.g. two accumulator tensors
  // scattered through one loop). Same-container secondaries stay
  // first-only: interleaved updates to one buffer cannot be
  // certified per-region.
  std::vector<Value> seenRoots;
  auto containerRoot = [](Value v) {
    for (int depth = 0; depth < 16; ++depth) {
      Operation *def = v.getDefiningOp();
      auto ins = def ? dyn_cast<tensor::InsertOp>(def) : nullptr;
      if (!ins) break;
      v = ins.getDest();
    }
    return resolveMemrefBase(v);
  };
  // Walk every block and nested region, not just the first block's
  // top-level operations (BUGS #3). Nested loops are skipped so their
  // stores are attributed to the innermost loop.
  loop->walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
    if (op != loop && isa<scf::ForOp, affine::AffineForOp>(op)) {
      return WalkResult::skip();
    }
    // Unified access abstraction: memref.store and tensor.insert
    // both write storedValue into container at indices. Tensor
    // support covers tensor.extract/insert RMW shapes in scf.for
    // iter_args loops (linalg bodies stay memref-only).
    Value container;
    Value storedValue;
    std::optional<OperandRange> indicesOpt;
    if (auto store = dyn_cast<memref::StoreOp>(op)) {
      container = store.getMemref();
      storedValue = store.getValue();
      indicesOpt = store.getIndices();
    } else if (auto ins = dyn_cast<tensor::InsertOp>(op)) {
      container = ins.getDest();
      storedValue = ins.getOperand(0);  // no getValue() in MLIR 18
      indicesOpt = ins.getIndices();
    } else {
      return WalkResult::advance();
    }
    const OperandRange indices = indicesOpt.value();
    // Ranked (multi-index) destinations (schema v2): exactly 2
    // indices, the second indirect, the first NOT a stream load
    // (outer-IV position), static dim-1 as row stride, and a
    // known inner trip count (the runtime recovers the row as
    // iter/trip). Anything else multi-index stays refused.
    long long rankedStride = 0;
    bool ranked = false;
    if (indices.size() == 2) {
      auto shaped = dyn_cast<ShapedType>(container.getType());
      Value dummySub;
      if (!shaped || shaped.getRank() != 2 || shaped.isDynamicDim(1) ||
          shaped.getDimSize(1) <= 0 ||
          findIndexLoad(indices[0], &dummySub) ||
          !tripCount || *tripCount <= 0) {
        return WalkResult::advance();
      }
      ranked = true;
      rankedStride = static_cast<long long>(shaped.getDimSize(1));
    } else if (indices.size() != 1) {
      return WalkResult::advance();
    }

    // Stage-15 broadening: binop/min/max RMW or gather overwrite.
    Operation *valDef = storedValue.getDefiningOp();
    const Type storeTy = storedValue.getType();
    const bool storeIsI64 = storeTy.isInteger(64);
    const bool storeIsFp = storeTy.isF32() || storeTy.isF64();
    if (!valDef || (!storeIsI64 && !storeIsFp)) {
      return WalkResult::advance();
    }
    const bool fpRelaxed = storeIsFp;
    const int fpBits =
        storeIsFp ? static_cast<int>(storeTy.getIntOrFloatBitWidth()) : 64;
    std::string reduction;
    Value deltaOperand;
    bool isOverwrite = false;
    auto operandIsReload = [&](Value operand) {
      Operation *def = operand.getDefiningOp();
      if (!def) {
        return false;
      }
      if (auto load = dyn_cast<memref::LoadOp>(def)) {
        return sameAddress(load.getMemref(), load.getIndices(),
                           container, indices);
      }
      if (auto load = dyn_cast<affine::AffineLoadOp>(def)) {
        return sameAddress(load.getMemref(), load.getIndices(),
                           container, indices);
      }
      if (auto ext = dyn_cast<tensor::ExtractOp>(def)) {
        return sameAddress(ext.getTensor(), ext.getIndices(), container,
                           indices);
      }
      return false;
    };
    if (fpRelaxed) {
      // FP RMW: only arith.addf has certified segment semantics
      // (mirrors LLVM pass); subf/mulf/overwrite are refused.
      if (!isa<arith::AddFOp>(valDef)) {
        return WalkResult::advance();
      }
      reduction = "addition";
      bool foundReload = false;
      for (Value operand : valDef->getOperands()) {
        if (operandIsReload(operand)) {
          deltaOperand = operand == valDef->getOperand(0)
                             ? valDef->getOperand(1)
                             : valDef->getOperand(0);
          foundReload = true;
        }
      }
      if (!foundReload) {
        return WalkResult::advance();
      }
    } else if (isa<arith::AddIOp, arith::SubIOp, arith::XOrIOp, arith::MinSIOp,
            arith::MinUIOp, arith::MaxSIOp, arith::MaxUIOp>(valDef)) {
      reduction = isa<arith::AddIOp>(valDef)
                      ? "addition"
                      : isa<arith::SubIOp>(valDef)
                            ? "subtraction"
                            : isa<arith::XOrIOp>(valDef)
                                  ? "xor"
                                  : isa<arith::MinSIOp, arith::MinUIOp>(valDef)
                                        ? "min"
                                        : "max";
      bool foundReload = false;
      for (Value operand : valDef->getOperands()) {
        if (operandIsReload(operand)) {
          deltaOperand = operand == valDef->getOperand(0)
                             ? valDef->getOperand(1)
                             : valDef->getOperand(0);
          foundReload = true;
        }
      }
      if (!foundReload) {
        return WalkResult::advance();
      }
    } else if (isa<memref::LoadOp, affine::AffineLoadOp, tensor::ExtractOp>(valDef)) {
      reduction = "overwrite";
      isOverwrite = true;
      deltaOperand = storedValue;
    } else {
      return WalkResult::advance();
    }

    for (std::size_t idxPos = ranked ? 1 : 0; idxPos < indices.size();
         ++idxPos) {
      Value indexValue = indices[idxPos];
      Value indexSubscript;
      Value indexMemref = findIndexLoad(indexValue, &indexSubscript);
      if (!indexMemref) {
        continue;
      }
      // Same underlying buffer: the index read and output write may
      // alias, so refuse this region (BUGS #2/#4) -- unless both
      // views have static ranges that are provably disjoint, in
      // which case the contract carries a proved alias fact.
      std::string alias = "required";
      if (resolveMemrefBase(indexMemref) ==
          resolveMemrefBase(container)) {
        bool proved = false;
        const auto indexRange = staticMemrefRange(indexMemref);
        const auto outputRange = staticMemrefRange(container);
        if (indexRange && outputRange &&
            rangesDisjoint(*indexRange, *outputRange)) {
          proved = true;
        } else {
          // Dynamic offsets/sizes: affine ranges over SSA values,
          // proven only for adjacent (or constant-gap) hulls.
          const auto dynIndex = affineMemrefRange(indexMemref);
          const auto dynOutput = affineMemrefRange(container);
          proved = dynIndex && dynOutput &&
                   affineRangesDisjoint(*dynIndex, *dynOutput);
        }
        if (!proved) {
          continue;
        }
        alias = "proved_disjoint";
      }
      if (fpRelaxed) {
        // FP delta exactness (mirrors LLVM pass): only an FP
        // constant (encoded below as IEEE bits) or a same-type
        // gather load is representable; work-shaped/cast deltas
        // would be misread by the runtime.
        bool okDelta = false;
        if (auto constant =
                deltaOperand.getDefiningOp<arith::ConstantOp>()) {
          okDelta = llvm::isa<FloatAttr>(constant.getValueAttr());
        } else if (auto load =
                       deltaOperand.getDefiningOp<memref::LoadOp>()) {
          if (auto shapedTy =
                  dyn_cast<ShapedType>(load.getMemref().getType())) {
            okDelta = shapedTy.getElementType() == storeTy;
          }
        } else if (auto load =
                       deltaOperand.getDefiningOp<affine::AffineLoadOp>()) {
          if (auto shapedTy =
                  dyn_cast<ShapedType>(load.getMemref().getType())) {
            okDelta = shapedTy.getElementType() == storeTy;
          }
        } else if (auto ext =
                       deltaOperand.getDefiningOp<tensor::ExtractOp>()) {
          if (auto shapedTy =
                  dyn_cast<ShapedType>(ext.getTensor().getType())) {
            okDelta = shapedTy.getElementType() == storeTy;
          }
        }
        if (!okDelta) {
          continue;
        }
      }
      const Value root = containerRoot(container);
      if (llvm::is_contained(seenRoots, root)) {
        continue;
      }
      seenRoots.push_back(root);
      DetectedRegion info;
      info.rowStrideElems = rankedStride;
      info.loop = loop;
      info.indexBaseValue = indexMemref;
      info.outputBaseValue = container;
      info.indexExpr = classifyIndexExpression(indexSubscript, inductionVar);
      info.indexExpr.iv = "iv";
      info.indexExpr.form = indexExpressionForm(info.indexExpr);
      info.indexOutputAlias = alias;
      info.reduction = reduction;
      info.fpRelaxed = fpRelaxed;
      info.fpBits = fpBits;
      if (isOverwrite) {
        info.deltaKind = "array";
        if (auto load = dyn_cast<memref::LoadOp>(valDef)) {
          info.deltaBaseValue = load.getMemref();
        } else if (auto load = dyn_cast<affine::AffineLoadOp>(valDef)) {
          info.deltaBaseValue = load.getMemref();
        } else if (auto ext = dyn_cast<tensor::ExtractOp>(valDef)) {
          info.deltaBaseValue = ext.getTensor();
        }
      } else if (auto constant =
                     deltaOperand.getDefiningOp<arith::ConstantOp>()) {
        if (auto intAttr =
                llvm::dyn_cast<IntegerAttr>(constant.getValueAttr())) {
          info.deltaKind = "constant";
          info.deltaConstant = intAttr.getInt();
        } else if (auto floatAttr = llvm::dyn_cast<FloatAttr>(
                       constant.getValueAttr())) {
          // FP constant delta: IEEE bits as the integer
          // constant (runtime recovers via int64 -> uint64).
          info.deltaKind = "constant";
          info.deltaConstant = static_cast<long long>(
              floatAttr.getValue().bitcastToAPInt().getZExtValue());
        }
      } else if (auto load =
                     deltaOperand.getDefiningOp<memref::LoadOp>()) {
        info.deltaKind = "array";
        info.deltaBaseValue = load.getMemref();
      } else if (auto load =
                     deltaOperand.getDefiningOp<affine::AffineLoadOp>()) {
        info.deltaKind = "array";
        info.deltaBaseValue = load.getMemref();
      } else if (auto ext =
                     deltaOperand.getDefiningOp<tensor::ExtractOp>()) {
        info.deltaKind = "array";
        info.deltaBaseValue = ext.getTensor();
      }
      {
        bool masked = false;
        for (Operation *ancestor = op; ancestor && ancestor != loop;
             ancestor = ancestor->getParentOp()) {
          if (isa<scf::IfOp>(ancestor)) {
            masked = true;
            break;
          }
        }
        info.masked = masked;
      }
      info.unknownCalls = unknownCalls;
      info.tripCount = tripCount.value_or(-1);
      infos.push_back(info);
      found = true;
      return WalkResult::advance();
    }
    return WalkResult::advance();
  });
  return found;
}


// Linalg generic recognizer (Scaling S4): a single-iterator
// parallel linalg.generic whose body is the indirect-update RMW
// shape (load index, load/combine/store on the output). The
// indexing maps are not trusted -- the body pattern is matched
// directly and the runtime inspector re-verifies everything.
bool matchLinalgGeneric(linalg::GenericOp generic, DetectedRegion &info) {
  {
    auto itTypes = generic.getIteratorTypesArray();
    if (itTypes.size() != 1 ||
        itTypes[0] != mlir::utils::IteratorType::parallel) {
      return false;
    }
  }
  if (generic.getInputs().empty() || generic.getOutputs().size() != 1) {
    return false;
  }
  Operation *genericOp = generic.getOperation();
  Region &region = genericOp->getRegion(0);
  if (region.getBlocks().size() != 1) return false;
  Block &body = region.front();
  if (body.getNumArguments() < 1) return false;
  // Peel index casts when comparing against the iterator argument.
  auto peel = [](Value v) {
    while (Operation *def = v.getDefiningOp()) {
      if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(def) &&
          def->getNumOperands() == 1) {
        v = def->getOperand(0);
      } else {
        break;
      }
    }
    return v;
  };
  // Induction value: modern linalg.generic bodies take payload
  // arguments only and materialise iterators via linalg.index;
  // classic bodies pass the induction variable as argument 0.
  Value iterArg;
  genericOp->walk([&](linalg::IndexOp idxOp) {
    if (!iterArg && idxOp.getDim() == 0) iterArg = idxOp.getResult();
  });
  if (!iterArg) {
    if (body.getNumArguments() < 1) return false;
    iterArg = body.getArgument(0);
  }

  bool unknownCalls = false;
  genericOp->walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
    if (isa<func::CallOp, func::CallIndirectOp>(op)) {
      unknownCalls = true;
    }
    return WalkResult::advance();
  });

  bool found = false;
  genericOp->walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
    auto store = dyn_cast<memref::StoreOp>(op);
    if (!store) {
      return WalkResult::advance();
    }
    Operation *valDef = store.getValue().getDefiningOp();
    const Type storeTy = store.getValue().getType();
    const bool storeIsI64 = storeTy.isInteger(64);
    const bool storeIsFp = storeTy.isF32() || storeTy.isF64();
    if (!valDef || (!storeIsI64 && !storeIsFp)) {
      return WalkResult::advance();
    }
    const bool fpRelaxed = storeIsFp;
    const int fpBits =
        storeIsFp ? static_cast<int>(storeTy.getIntOrFloatBitWidth()) : 64;
    std::string reduction;
    Value deltaOperand;
    bool isOverwrite = false;
    auto operandIsReload = [&](Value operand) {
      Operation *def = operand.getDefiningOp();
      if (!def) {
        return false;
      }
      if (auto load = dyn_cast<memref::LoadOp>(def)) {
        return sameAddress(load.getMemref(), load.getIndices(),
                           store.getMemref(), store.getIndices());
      }
      if (auto load = dyn_cast<affine::AffineLoadOp>(def)) {
        return sameAddress(load.getMemref(), load.getIndices(),
                           store.getMemref(), store.getIndices());
      }
      return false;
    };
    if (fpRelaxed) {
      // FP RMW: only arith.addf has certified segment semantics
      // (mirrors LLVM pass); subf/mulf/overwrite are refused.
      if (!isa<arith::AddFOp>(valDef)) {
        return WalkResult::advance();
      }
      reduction = "addition";
      bool foundReload = false;
      for (Value operand : valDef->getOperands()) {
        if (operandIsReload(operand)) {
          deltaOperand = operand == valDef->getOperand(0)
                             ? valDef->getOperand(1)
                             : valDef->getOperand(0);
          foundReload = true;
        }
      }
      if (!foundReload) {
        return WalkResult::advance();
      }
    } else if (isa<arith::AddIOp, arith::SubIOp, arith::XOrIOp, arith::MinSIOp,
            arith::MinUIOp, arith::MaxSIOp, arith::MaxUIOp>(valDef)) {
      reduction = isa<arith::AddIOp>(valDef)
                      ? "addition"
                      : isa<arith::SubIOp>(valDef)
                            ? "subtraction"
                            : isa<arith::XOrIOp>(valDef)
                                  ? "xor"
                                  : isa<arith::MinSIOp, arith::MinUIOp>(valDef)
                                        ? "min"
                                        : "max";
      bool foundReload = false;
      for (Value operand : valDef->getOperands()) {
        if (operandIsReload(operand)) {
          deltaOperand = operand == valDef->getOperand(0)
                             ? valDef->getOperand(1)
                             : valDef->getOperand(0);
          foundReload = true;
        }
      }
      if (!foundReload) {
        return WalkResult::advance();
      }
    } else if (isa<memref::LoadOp, affine::AffineLoadOp>(valDef)) {
      reduction = "overwrite";
      isOverwrite = true;
      deltaOperand = store.getValue();
    } else {
      return WalkResult::advance();
    }

    if (store.getIndices().size() != 1) {
      // Ranked destinations refused (see matchLoop).
      return WalkResult::advance();
    }
    for (Value indexValue : store.getIndices()) {
      Value indexSubscript;
      Value indexMemref = findIndexLoad(indexValue, &indexSubscript);
      if (!indexMemref) {
        continue;
      }
      // The index stream must be the generic's first input,
      // indexed by the iterator argument.
      if (indexMemref != generic.getInputs()[0]) {
        continue;
      }
      if (peel(indexSubscript) != peel(iterArg)) {
        continue;
      }
      if (store.getMemref() != generic.getOutputs()[0]) {
        continue;
      }
      std::string alias = "required";
      if (resolveMemrefBase(indexMemref) ==
          resolveMemrefBase(store.getMemref())) {
        bool proved = false;
        const auto indexRange = staticMemrefRange(indexMemref);
        const auto outputRange = staticMemrefRange(store.getMemref());
        if (indexRange && outputRange &&
            rangesDisjoint(*indexRange, *outputRange)) {
          proved = true;
        } else {
          const auto dynIndex = affineMemrefRange(indexMemref);
          const auto dynOutput = affineMemrefRange(store.getMemref());
          proved = dynIndex && dynOutput &&
                   affineRangesDisjoint(*dynIndex, *dynOutput);
        }
        if (!proved) {
          continue;
        }
        alias = "proved_disjoint";
      }
      if (fpRelaxed) {
        // FP delta exactness (mirrors LLVM pass): only an FP
        // constant (encoded below as IEEE bits) or a same-type
        // gather load is representable; work-shaped/cast deltas
        // would be misread by the runtime.
        bool okDelta = false;
        if (auto constant =
                deltaOperand.getDefiningOp<arith::ConstantOp>()) {
          okDelta = llvm::isa<FloatAttr>(constant.getValueAttr());
        } else if (auto load =
                       deltaOperand.getDefiningOp<memref::LoadOp>()) {
          if (auto shapedTy =
                  dyn_cast<ShapedType>(load.getMemref().getType())) {
            okDelta = shapedTy.getElementType() == storeTy;
          }
        } else if (auto load =
                       deltaOperand.getDefiningOp<affine::AffineLoadOp>()) {
          if (auto shapedTy =
                  dyn_cast<ShapedType>(load.getMemref().getType())) {
            okDelta = shapedTy.getElementType() == storeTy;
          }
        }
        if (!okDelta) {
          continue;
        }
      }
      info.loop = genericOp;
      info.indexBaseValue = indexMemref;
      info.outputBaseValue = store.getMemref();
      info.indexExpr = classifyIndexExpression(indexSubscript, iterArg);
      info.indexExpr.iv = "iv";
      info.indexExpr.form = indexExpressionForm(info.indexExpr);
      info.indexOutputAlias = alias;
      info.reduction = reduction;
      info.fpRelaxed = fpRelaxed;
      info.fpBits = fpBits;
      if (isOverwrite) {
        info.deltaKind = "array";
        if (auto load = dyn_cast<memref::LoadOp>(valDef)) {
          info.deltaBaseValue = load.getMemref();
        } else if (auto load = dyn_cast<affine::AffineLoadOp>(valDef)) {
          info.deltaBaseValue = load.getMemref();
        }
      } else if (auto constant =
                     deltaOperand.getDefiningOp<arith::ConstantOp>()) {
        if (auto intAttr =
                llvm::dyn_cast<IntegerAttr>(constant.getValueAttr())) {
          info.deltaKind = "constant";
          info.deltaConstant = intAttr.getInt();
        } else if (auto floatAttr = llvm::dyn_cast<FloatAttr>(
                       constant.getValueAttr())) {
          // FP constant delta: IEEE bits as the integer
          // constant (runtime recovers via int64 -> uint64).
          info.deltaKind = "constant";
          info.deltaConstant = static_cast<long long>(
              floatAttr.getValue().bitcastToAPInt().getZExtValue());
        }
      } else if (auto load =
                     deltaOperand.getDefiningOp<memref::LoadOp>()) {
        info.deltaKind = "array";
        info.deltaBaseValue = load.getMemref();
      } else if (auto load =
                     deltaOperand.getDefiningOp<affine::AffineLoadOp>()) {
        info.deltaKind = "array";
        info.deltaBaseValue = load.getMemref();
      }
      {
        bool masked = false;
        for (Operation *ancestor = store; ancestor && ancestor != genericOp;
             ancestor = ancestor->getParentOp()) {
          if (isa<scf::IfOp>(ancestor)) {
            masked = true;
            break;
          }
        }
        info.masked = masked;
      }
      info.unknownCalls = unknownCalls;
      if (auto shaped = dyn_cast<ShapedType>(store.getMemref().getType())) {
        if (shaped.getRank() >= 1 &&
            shaped.getDimSize(0) != ShapedType::kDynamic) {
          info.tripCount = shaped.getDimSize(0);
        }
      }
      found = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

std::string requirementsJson(int regionId, const DetectedRegion &info) {
  const long long window =
      info.tripCount > 0 ? std::min<long long>(4096, info.tripCount) : 4096;
  const long long minParallel = std::min<long long>(1024, window);

  std::string out;
  out += "{\n";
  out += "  \"region_id\": " + std::to_string(regionId) + ",\n";
  out += "  \"requirements_hash\": \"" + info.requirementsHash + "\",\n";
  out += "  \"region\": {\n";
  out += "    \"kind\": \"" + info.kind + "\",\n";
  out += "    \"function\": " + jsonStringOrNull(info.functionName) + ",\n";
  out += "    \"inputs\": [" + jsonStringOrNull(info.indexBase) + ", ";
  out += jsonStringOrNull(info.outputBase);
  if (info.deltaKind == "array") {
    out += ", " + jsonStringOrNull(info.deltaBase);
  }
  out += "],\n";
  out += "    \"outputs\": [" + jsonStringOrNull(info.outputBase) + "],\n";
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
  out += "        \"no_signed_wrap\": false,\n";
  out += "        \"no_unsigned_wrap\": false\n";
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
  if (info.rowStrideElems > 0) {
    out += ",\n      \"row_stride_elems\": " +
           std::to_string(info.rowStrideElems);
  }
  if (info.wavefront) {
    out += ",\n      \"wavefront\": {\"requested\": true, \"width\": " +
           std::to_string(info.waveWidth) +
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

// One document per compilation (BUGS #7). `regions` always lists
// every matched region (empty array when none matched); the first
// region's legacy fields are also kept at top level so the V5.16
// runtime, which reads a single-region object, keeps working.
std::string unifiedJson(const std::vector<DetectedRegion> &regions) {
  std::string out;
  out += "{\n";
  out += "  \"schemaVersion\": 2,\n";
  out += "  \"producer\": \"mlir\",\n";
  if (regions.empty()) {
    out += "  \"regions\": []\n";
    out += "}\n";
    return out;
  }

  out += "  \"regions\": [\n";
  for (size_t i = 0; i < regions.size(); ++i) {
    out += requirementsJson(static_cast<int>(i) + 1, regions[i]);
    out += (i + 1 < regions.size()) ? ",\n" : "\n";
  }
  out += "  ],\n";

  // Splice the first region's fields into the top level. The object
  // is "{\n" + body + "}\n"; keep only the body.
  const std::string first = requirementsJson(1, regions.front());
  out += first.substr(2, first.size() - 4);
  out += "}\n";
  return out;
}

// V7.0: embed one requirements record per region in a versioned
// metadata section -- the same record the LLVM frontend emits
// (compiler/indirect_update_pass.cpp embedRecord):
//   record = "SEML" | u32 version | u32 length | JSON bytes
// The global is an LLVM-dialect string constant in the module, so a
// later MLIR -> LLVM IR translation + assembly places the bytes in
//   Mach-O: __DATA,__sem_leases
//   ELF:    sem_leases
// exactly where semantic-leases-v5_16/src/metadata.cpp reads them.
// Records are appended in region order; the runtime selects them
// positionally, so order is part of the contract.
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
  out += "\"hmac_sha256\": \"" + signature + "\"\n";
  out += text.substr(closePos);
  return out;
}

void embedRecord(ModuleOp module, int regionId,
                 const std::string &requirements) {
  MLIRContext *context = module.getContext();
  // The LLVM dialect is loaded lazily; loading it here works in any
  // driver that links the dialect (ours registers it explicitly).
  context->loadDialect<LLVM::LLVMDialect>();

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

  // Section follows the module target triple when present, else the
  // host triple (matching the LLVM pass's Mach-O/ELF choice).
  std::string tripleString;
  if (auto tripleAttr =
          module->getAttrOfType<StringAttr>("llvm.target_triple")) {
    tripleString = tripleAttr.getValue().str();
  } else {
    tripleString = llvm::sys::getDefaultTargetTriple();
  }
  const llvm::Triple triple(tripleString);
  const std::string section =
      triple.isOSDarwin() ? "__DATA,__sem_leases" : "sem_leases";

  OpBuilder builder(context);
  builder.setInsertionPointToEnd(module.getBody());
  const Type elementType = IntegerType::get(context, 8);
  const Type arrayType =
      LLVM::LLVMArrayType::get(elementType, record.size());
  const std::string globalName =
      "__semantic_leases_region_" + std::to_string(regionId);
// Some MLIR packages (e.g. LLVM 20.1.8) do not define
// MLIR_VERSION_MAJOR in mlir-config.h; MLIR majors track LLVM majors.
#if !defined(MLIR_VERSION_MAJOR) && defined(LLVM_VERSION_MAJOR)
#define MLIR_VERSION_MAJOR LLVM_VERSION_MAJOR
#endif
#if MLIR_VERSION_MAJOR >= 23
  LLVM::GlobalOp::create(
      builder, module.getLoc(), arrayType,
      /*constant=*/true, globalName,
      LLVM::Linkage::External,
      /*dso_local=*/false, /*thread_local=*/false,
      /*externally_initialized=*/false, builder.getStringAttr(record),
      builder.getI64IntegerAttr(1),
      /*addr_space=*/0u,
      /*unnamed_addr=*/nullptr, builder.getStringAttr(section),
      /*comdat=*/nullptr, /*dbg_exprs=*/nullptr,
      LLVM::Visibility::Default,
      /*target_specific_attrs=*/nullptr);
#elif MLIR_VERSION_MAJOR >= 20
  // MLIR 20-22: externally_initialized exists, but there is no
  // unified Op::create / target_specific_attrs yet; use the
  // generated build() overload through OpBuilder::create.
  builder.create<LLVM::GlobalOp>(
      module.getLoc(), arrayType,
      /*constant=*/true, globalName,
      LLVM::Linkage::External,
      /*dso_local=*/false, /*thread_local=*/false,
      /*externally_initialized=*/false, builder.getStringAttr(record),
      builder.getI64IntegerAttr(1),
      /*addr_space=*/0u,
      /*unnamed_addr=*/nullptr, builder.getStringAttr(section),
      /*comdat=*/nullptr, /*dbg_expr=*/nullptr,
      LLVM::Visibility::Default);
#else
  // Older MLIR (e.g. distro MLIR 18 on Ubuntu 24.04): no unified
  // Op::create and no externally_initialized attribute yet; use the
  // generated build() overload through OpBuilder::create instead.
  builder.create<LLVM::GlobalOp>(
      module.getLoc(), arrayType,
      /*constant=*/true, globalName,
      LLVM::Linkage::External,
      /*dso_local=*/false, /*thread_local=*/false,
      builder.getStringAttr(record),
      builder.getI64IntegerAttr(1),
      /*addr_space=*/0u,
      /*unnamed_addr=*/nullptr, builder.getStringAttr(section),
      /*comdat=*/nullptr, /*dbg_expr=*/nullptr,
      LLVM::Visibility::Default);
#endif
}


// ---- Plan B Phase 2 (MLIR): wavefront nest detection ----
// Heuristic emission; runtime verification is authoritative.
bool mlirConstInt(Value v, long long &out) {
  auto *def = v.getDefiningOp();
  if (!def) return false;
  if (auto c = dyn_cast<arith::ConstantOp>(def)) {
    if (auto i = dyn_cast<IntegerAttr>(c.getValue())) {
      out = i.getInt();
      return true;
    }
  }
  return false;
}

Value mlirStripIndex(Value v) {
  while (auto *def = v.getDefiningOp()) {
    if (auto cast = dyn_cast<arith::IndexCastOp>(def)) {
      v = def->getOperand(0);
      continue;
    }
    break;
  }
  return v;
}

// v == iv + k  (k in [-inf,inf], checked by caller)
bool mlirDecompIndex(Value v, Value iv, long long &k) {
  v = mlirStripIndex(v);
  if (v == iv) { k = 0; return true; }
  auto *def = v.getDefiningOp();
  if (!def) return false;
  long long c = 0;
  if (auto add = dyn_cast<arith::AddIOp>(def)) {
    Value a = mlirStripIndex(add.getLhs());
    Value b = mlirStripIndex(add.getRhs());
    if (a == iv && mlirConstInt(b, c)) { k = c; return true; }
    if (b == iv && mlirConstInt(a, c)) { k = c; return true; }
    return false;
  }
  if (auto sub = dyn_cast<arith::SubIOp>(def)) {
    Value a = mlirStripIndex(sub.getLhs());
    Value b = mlirStripIndex(sub.getRhs());
    if (a == iv && mlirConstInt(b, c)) { k = -c; return true; }
    return false;
  }
  return false;
}

Value mlirMemrefRoot(Value v) {
  while (Operation *def = v.getDefiningOp()) {
    auto sub = dyn_cast<memref::SubViewOp>(def);
    if (!sub) break;
    v = sub.getSource();
  }
  return v;
}

std::optional<long long> mlirLoopTrip(Operation *op) {
  if (auto aff = dyn_cast<affine::AffineForOp>(op))
    return affineTripCount(aff);
  if (auto scf = dyn_cast<scf::ForOp>(op)) {
    long long lb = 0, ub = 0, step = 1;
    if (!mlirConstInt(scf.getLowerBound(), lb) ||
        !mlirConstInt(scf.getUpperBound(), ub) ||
        !mlirConstInt(scf.getStep(), step) || step <= 0)
      return std::nullopt;
    return (ub - lb + step - 1) / step;
  }
  return std::nullopt;
}

Value mlirInductionVar(Operation *op) {
  if (auto aff = dyn_cast<affine::AffineForOp>(op))
    return aff.getInductionVar();
  if (auto scf = dyn_cast<scf::ForOp>(op)) return scf.getInductionVar();
  return Value();
}

void detectWavefrontMLIR(func::FuncOp function,
                         std::vector<DetectedRegion> &regions) {
  function.walk([&](Operation *op) {
    if (!isa<scf::ForOp, affine::AffineForOp>(op)) return WalkResult::advance();
    // Exactly one nested loop level below this loop.
    std::vector<Operation *> inners;
    op->walk([&](Operation *o) -> WalkResult {
      if (o != op && isa<scf::ForOp, affine::AffineForOp>(o)) {
        inners.push_back(o);
        return WalkResult::skip();
      }
      return WalkResult::advance();
    });
    if (inners.size() != 1) return WalkResult::advance();
    Operation *inner = inners[0];
    bool deeper = false;
    inner->walk([&](Operation *o) {
      if (o != inner && isa<scf::ForOp, affine::AffineForOp>(o)) deeper = true;
    });
    if (deeper) return WalkResult::advance();
    auto tripI = mlirLoopTrip(inner);
    if (!tripI || *tripI <= 1) return WalkResult::advance();
    Value ivo = mlirInductionVar(op);
    Value ivi = mlirInductionVar(inner);
    if (!ivo || !ivi) return WalkResult::advance();
    bool hasCall = false;
    op->walk([&](Operation *o) {
      if (isa<func::CallOp, func::CallIndirectOp>(o)) hasCall = true;
    });
    if (hasCall) return WalkResult::advance();

    struct Acc { long long dO, dI; bool w; };
    std::vector<Acc> acc;
    Value base;
    bool bail = false;
    inner->walk([&](Operation *o) {
      if (bail) return;
      Value mem;
      bool isW = false;
      Type et;
      SmallVector<Value> indices;
      if (auto ld = dyn_cast<memref::LoadOp>(o)) {
        mem = ld.getMemref(); et = ld.getType(); indices = ld.getIndices();
      } else if (auto st = dyn_cast<memref::StoreOp>(o)) {
        mem = st.getMemref(); et = st.getValue().getType();
        isW = true; indices = st.getIndices();
      } else return;
      if (!et.isInteger(32) && !et.isInteger(64)) { bail = true; return; }
      if (indices.size() != 2) { bail = true; return; }
      long long k0 = 0, k1 = 0;
      if (!mlirDecompIndex(indices[0], ivo, k0) ||
          !mlirDecompIndex(indices[1], ivi, k1)) { bail = true; return; }
      if (k0 < -1 || k0 > 1 || k1 < -1 || k1 > 1) { bail = true; return; }
      Value root = mlirMemrefRoot(mem);
      if (!base) base = root;
      else if (root != base) { bail = true; return; }
      acc.push_back(Acc{k0, k1, isW});
    });
    if (bail || acc.empty()) return WalkResult::advance();
    bool hasR = false, hasW = false;
    for (auto &a : acc) { hasR |= !a.w; hasW |= a.w; }
    if (!hasR || !hasW) return WalkResult::advance();
    bool carried = false;
    for (auto &src : acc) for (auto &snk : acc) {
      if (src.w == snk.w) continue;
      const long long dO = src.dO - snk.dO;
      const long long dI = src.dI - snk.dI;
      const bool lexPos = dO > 0 || (dO == 0 && dI > 0);
      if (!lexPos) continue;
      carried = true;
      if (dO + dI < 1) return WalkResult::advance();
    }
    if (!carried) return WalkResult::advance();
    for (auto &r : regions)
      if (r.wavefront && r.outputBaseValue == base) return WalkResult::advance();
    DetectedRegion info;
    info.loop = op;
    info.indexBaseValue = base;
    info.outputBaseValue = base;
    info.kind = "wavefront_direct";
    info.wavefront = true;
    info.waveWidth = *tripI;
    info.waveMinDistance = 1;
    if (auto tripO = mlirLoopTrip(op))
      info.tripCount = *tripO * *tripI;
    info.functionName = function.getSymName().str();
    regions.push_back(info);
    return WalkResult::advance();
  });
}

// Optional host-launch plumbing (P5, env-gated
// SEMANTIC_LEASES_MLIR_GPU_LAUNCH=1): rewrite a recognised plain
// memref scf.for loop into an inline gpu.launch (one thread per
// iteration, cloned body under a bounds if). Detection/emission
// already happened against the original loop; downstream
// gpu-kernel-outlining extracts the kernel. Eligibility is
// conservative: no results, known positive trip, no nested
// loops or calls in the body.
void outlineMemrefLoopToGpuLaunch(scf::ForOp loop, long long trip) {
  if (trip <= 0 || loop.getNumResults() != 0) return;
  loop.getContext()->getOrLoadDialect<gpu::GPUDialect>();
  if (loop.getBodyRegion().empty()) return;
  Block &body = loop.getBodyRegion().front();
  bool bad = false;
  body.walk([&](Operation *op) {
    if (isa<scf::ForOp, affine::AffineForOp, func::CallOp,
            func::CallIndirectOp>(op))
      bad = true;
  });
  if (bad) return;

  OpBuilder builder(loop);
  Location loc = loop.getLoc();
  auto c1 = builder.create<arith::ConstantIndexOp>(loc, 1);
  auto c256 = builder.create<arith::ConstantIndexOp>(loc, 256);
  auto cTrip = builder.create<arith::ConstantIndexOp>(loc, trip);
  auto c255 = builder.create<arith::ConstantIndexOp>(loc, 255);
  Value gridX = builder.create<arith::DivUIOp>(loc,
      builder.create<arith::AddIOp>(loc, cTrip, c255), c256);
  auto launch = builder.create<gpu::LaunchOp>(loc, gridX, c1, c1, c256,
                                      c1, c1);
  // Defensive: create the launch body block when absent
  // (getRegion(0) is the version-stable accessor; LaunchOp has
  // no getBodyRegion() on LLVM 18).
  Region &launchRegion = launch.getOperation()->getRegion(0);
  if (launchRegion.empty()) launchRegion.push_back(new Block());
  Block &launchBody = launchRegion.front();
  builder.setInsertionPointToStart(&launchBody);
  Value tid = builder.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
  Value bid = builder.create<gpu::BlockIdOp>(loc, gpu::Dimension::x);
  Value bdx = builder.create<gpu::BlockDimOp>(loc, gpu::Dimension::x);
  Value iv = builder.create<arith::AddIOp>(
      loc, builder.create<arith::MulIOp>(loc, bid, bdx), tid);
  Value inRange = builder.create<arith::CmpIOp>(loc,
                                        arith::CmpIPredicate::ult, iv,
                                        cTrip);
  auto ifOp = builder.create<scf::IfOp>(loc, inRange, false);
  if (ifOp.getThenRegion().empty())
    ifOp.getThenRegion().push_back(new Block());
  // scf.if builder pre-creates region terminators; drop the
  // then-region yield so cloned ops do not land after it.
  Block &thenBlock = ifOp.getThenRegion().front();
  if (!thenBlock.empty() && isa<scf::YieldOp>(thenBlock.back()))
    thenBlock.back().erase();
  builder.setInsertionPointToStart(&thenBlock);
  IRMapping mapping;
  mapping.map(loop.getInductionVar(), iv);
  for (Operation &op : body) {
    if (isa<scf::YieldOp>(op)) continue;
    builder.clone(op, mapping);
  }
  builder.setInsertionPointToEnd(&ifOp.getThenRegion().front());
  builder.create<scf::YieldOp>(loc);
  builder.setInsertionPointToEnd(&launchBody);
  // Builders pre-create the launch terminator on supported MLIR
  // versions; appending a second one yields invalid IR that
  // newer printers/verifiers reject (hosted macOS segfault).
  if (launchBody.empty() || !isa<gpu::TerminatorOp>(launchBody.back()))
    builder.create<gpu::TerminatorOp>(loc);
  loop.erase();
}

// ---------------------------------------------------------------------------
// MLIR-side loop fusion: port of the LLVM indirect-update-fuse criteria
// (compiler/indirect_update_pass.cpp fuseTryPair) to adjacent scf.for
// pairs. Opt-in via SEMANTIC_LEASES_MLIR_FUSE=1 (never default).
//
// Fuses L1;L2 (adjacent, same block) when:
//   - both step by 1 from equal lower bounds to equal upper bounds
//     (identical SSA values or equal index constants), no iter args;
//   - each body is a single block of memref.load/store + arith ops
//     with exactly one store, whose value is add/addf of a reload
//     from the stored memref (the indirect-update idiom);
//   - the index expressions are structurally equal modulo the IVs,
//     including the index-array load (same memref operand);
//   - outputs differ, and every memref loaded or stored by either
//     loop is a function argument carrying a noalias attribute
//     (llvm.noalias / noalias), with the two loops' memref sets
//     disjoint except the shared read-only index memref -- this is
//     the MLIR analogue of the LLVM AA NoAlias proofs;
//   - L2 uses no value defined in L1's body and no L2 body value
//     escapes.
// Transform: clone L2's body ops into L1's body before its yield
// (IV2 -> IV1), erase L2. Runs before region detection so the
// emitted contract describes the fused loop. Any doubt refuses
// (original loops untouched).
bool mlirFuseEnabled() {
  const char *v = std::getenv("SEMANTIC_LEASES_MLIR_FUSE");
  return v && v[0] && std::strcmp(v, "0") != 0;
}

bool mlirFuseDebug() {
  return std::getenv("SEMANTIC_LEASES_MLIR_FUSE_DEBUG") != nullptr;
}

bool isNoaliasFuncArg(func::FuncOp func, Value v) {
  auto arg = dyn_cast<BlockArgument>(v);
  if (!arg) return false;
  if (arg.getOwner() != &func.getBody().front()) return false;
  auto argAttrs = func.getArgAttrs();
  if (!argAttrs || arg.getArgNumber() >= argAttrs->size()) return false;
  auto dict = (*argAttrs)[arg.getArgNumber()].dyn_cast<DictionaryAttr>();
  if (!dict) return false;
  return dict.get("llvm.noalias") != nullptr ||
         dict.get("noalias") != nullptr;
}

// NOTE: the file-local constantIndex() does not set its ok flag on
// the early-return paths, so fusion uses this self-contained probe.
bool fuseConstantIndex(Value value, long long &out) {
  if (auto constant = value.getDefiningOp<arith::ConstantIndexOp>()) {
    out = constant.value();
    return true;
  }
  if (auto constant = value.getDefiningOp<arith::ConstantIntOp>()) {
    out = constant.value();
    return true;
  }
  if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
    if (auto attr = dyn_cast<IntegerAttr>(constant.getValue())) {
      out = attr.getInt();
      return true;
    }
  }
  return false;
}

bool fuseBoundsEqual(Value a, Value b) {
  if (a == b) return true;
  long long ca = 0, cb = 0;
  return fuseConstantIndex(a, ca) && fuseConstantIndex(b, cb) && ca == cb;
}

bool fuseIsStepOne(Value step) {
  long long v = 0;
  return fuseConstantIndex(step, v) && v == 1;
}

// Structural equality of two index expressions modulo IV mapping
// (ivx <-> ivy). Identical SSA values are equal; peelable arith /
// index-load trees must match op-for-op with equal attributes.
bool fuseExprEqualMLIR(Value x, Value y, Value ivx, Value ivy, int depth = 0) {
  if (depth > 16) return false;
  if (x == ivx && y == ivy) return true;
  if (x == y) return true;
  long long cx = 0, cy = 0;
  bool okx = fuseConstantIndex(x, cx);
  bool oky = fuseConstantIndex(y, cy);
  if (okx || oky) return okx && oky && cx == cy;
  Operation *dx = x.getDefiningOp();
  Operation *dy = y.getDefiningOp();
  if (!dx || !dy) return false;
  if (dx->getName() != dy->getName()) return false;
  if (dx->getNumOperands() != dy->getNumOperands()) return false;
  if (dx->getAttrs() != dy->getAttrs()) return false;
  if (dx->getNumResults() != 1 || dy->getNumResults() != 1) return false;
  if (dx->getResult(0).getType() != dy->getResult(0).getType()) return false;
  for (unsigned i = 0; i < dx->getNumOperands(); ++i) {
    if (!fuseExprEqualMLIR(dx->getOperand(i), dy->getOperand(i), ivx, ivy,
                           depth + 1))
      return false;
  }
  return true;
}

struct MlirFuseShape {
  scf::ForOp loop;
  Value outputMemref;
  Value indexMemref;
  Value indexExpr;
  std::vector<Value> loadMemrefs;
  std::vector<Value> storeMemrefs;
};

bool collectMlirFuseShape(func::FuncOp func, scf::ForOp loop,
                          MlirFuseShape &shape, const char *tag) {
  auto refuse = [&](const char *why) {
    if (mlirFuseDebug())
      llvm::errs() << "semantic-leases-fuse: skip " << tag << " " << why
                   << " in @" << func.getSymName() << "\n";
    return false;
  };
  shape.loop = loop;
  if (loop.getNumResults() != 0 || !loop.getInitArgs().empty())
    return refuse("loop_results");
  Region &region = loop.getBodyRegion();
  if (region.empty()) return refuse("empty_body");
  unsigned nblocks = 0;
  for (Block &b : region) { (void)b; ++nblocks; }
  if (nblocks != 1) return refuse("multi_block_body");
  Block &body = region.front();
  int stores = 0;
  Operation *storeOp = nullptr;
  for (Operation &op : body) {
    if (isa<scf::YieldOp>(&op)) continue;
    if (auto load = dyn_cast<memref::LoadOp>(&op)) {
      if (!llvm::is_contained(shape.loadMemrefs, load.getMemref()))
        shape.loadMemrefs.push_back(load.getMemref());
    } else if (auto store = dyn_cast<memref::StoreOp>(&op)) {
      ++stores;
      storeOp = &op;
      shape.outputMemref = store.getMemref();
      if (!llvm::is_contained(shape.storeMemrefs, store.getMemref()))
        shape.storeMemrefs.push_back(store.getMemref());
      if (store.getIndices().empty()) return refuse("store_no_index");
      shape.indexExpr = store.getIndices().back();
    } else if (op.getName().getStringRef().starts_with("arith.")) {
      continue;
    } else {
      return refuse("body_op");
    }
  }
  if (stores != 1 || !storeOp) return refuse("store_count");
  // Stored value must be add/addf with a reload from the stored memref.
  auto store = cast<memref::StoreOp>(storeOp);
  Value stored = store.getValueToStore();
  Operation *def = stored.getDefiningOp();
  bool isAdd = def && (isa<arith::AddIOp>(def) || isa<arith::AddFOp>(def));
  if (!isAdd) return refuse("store_not_add");
  bool hasReload = false;
  for (Value operand : def->getOperands()) {
    if (auto ld = operand.getDefiningOp<memref::LoadOp>()) {
      if (ld.getMemref() == shape.outputMemref) hasReload = true;
    }
  }
  if (!hasReload) return refuse("no_reload");
  // Index expression must be rooted in an index-array load.
  Value found = findIndexLoad(shape.indexExpr);
  if (!found) return refuse("no_index_load");
  shape.indexMemref = found;
  // Every touched memref must be a noalias function argument.
  std::vector<Value> all = shape.loadMemrefs;
  all.insert(all.end(), shape.storeMemrefs.begin(), shape.storeMemrefs.end());
  for (Value mem : all) {
    if (!isNoaliasFuncArg(func, mem)) return refuse("memref_not_noalias_arg");
  }
  return true;
}

bool tryFuseMlirPair(func::FuncOp func, scf::ForOp l1, scf::ForOp l2) {
  auto refuse = [&](const char *why) {
    if (mlirFuseDebug())
      llvm::errs() << "semantic-leases-fuse: skip pair " << why << " in @"
                   << func.getSymName() << "\n";
    return false;
  };
  if (l1->getBlock() != l2->getBlock()) return refuse("different_block");
  if (l1->getNextNode() != l2.getOperation()) return refuse("not_adjacent");
  if (!fuseIsStepOne(l1.getStep()) || !fuseIsStepOne(l2.getStep()))
    return refuse("step_not_one");
  if (!fuseBoundsEqual(l1.getLowerBound(), l2.getLowerBound()))
    return refuse("lower_mismatch");
  if (!fuseBoundsEqual(l1.getUpperBound(), l2.getUpperBound()))
    return refuse("upper_mismatch");

  MlirFuseShape s1, s2;
  if (!collectMlirFuseShape(func, l1, s1, "loop1")) return false;
  if (!collectMlirFuseShape(func, l2, s2, "loop2")) return false;
  if (s1.outputMemref == s2.outputMemref) return refuse("same_output");
  if (s1.indexMemref != s2.indexMemref) return refuse("index_memref_mismatch");
  if (!fuseExprEqualMLIR(s2.indexExpr, s1.indexExpr, l2.getInductionVar(),
                         l1.getInductionVar()))
    return refuse("index_expr_mismatch");
  // Memref sets disjoint except the shared index memref.
  std::vector<Value> touched1 = s1.loadMemrefs;
  touched1.insert(touched1.end(), s1.storeMemrefs.begin(),
                  s1.storeMemrefs.end());
  std::vector<Value> touched2 = s2.loadMemrefs;
  touched2.insert(touched2.end(), s2.storeMemrefs.begin(),
                  s2.storeMemrefs.end());
  for (Value mem : touched2) {
    if (mem == s1.indexMemref) continue;
    if (llvm::is_contained(touched1, mem)) return refuse("memrefs_overlap");
  }
  // L2 must not use values defined in L1's body; L2 body values
  // must not escape L2.
  Block &body1 = l1.getBodyRegion().front();
  Block &body2 = l2.getBodyRegion().front();
  for (Operation &op : body2) {
    for (Value operand : op.getOperands()) {
      Operation *def = operand.getDefiningOp();
      if (def && def->getBlock() == &body1) return refuse("loop2_uses_loop1");
    }
    for (Value result : op.getResults()) {
      for (Operation *user : result.getUsers()) {
        if (user->getBlock() != &body2) return refuse("loop2_value_escapes");
      }
    }
  }

  // Transform: clone L2 body (minus yield) into L1 before its yield.
  auto yield1 = dyn_cast<scf::YieldOp>(&body1.back());
  if (!yield1) return refuse("loop1_no_yield");
  OpBuilder builder(l1.getContext());
  builder.setInsertionPoint(yield1);
  IRMapping mapping;
  mapping.map(l2.getInductionVar(), l1.getInductionVar());
  for (Operation &op : body2) {
    if (isa<scf::YieldOp>(&op)) continue;
    builder.clone(op, mapping);
  }
  l2.erase();
  llvm::outs() << "semantic-leases-fuse: fused adjacent scf.for pair in @"
               << func.getSymName() << "\n";
  return true;
}

void fuseAdjacentScfForPairs(func::FuncOp func) {
  bool again = true;
  while (again) {
    again = false;
    if (func.getBody().empty()) return;
    std::vector<scf::ForOp> tops;
    for (Operation &op : func.getBody().front()) {
      if (auto loop = dyn_cast<scf::ForOp>(&op)) tops.push_back(loop);
    }
    for (std::size_t i = 0; i + 1 < tops.size(); ++i) {
      if (tryFuseMlirPair(func, tops[i], tops[i + 1])) {
        again = true;
        break;  // loop uses invalidated; rescan
      }
    }
  }
}

struct SemanticLeasesPass
    : public PassWrapper<SemanticLeasesPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SemanticLeasesPass)

  StringRef getArgument() const final { return "semantic-leases"; }
  StringRef getDescription() const final {
    return "Recognise indirect-update regions and emit semantic requirements";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();

    std::vector<DetectedRegion> regions;

    // One document per compilation: walk every function before
    // emitting so a multi-function module does not lose all but the
    // last function's regions (BUGS #7/#10).
    module.walk([&](func::FuncOp function) {
      std::vector<DetectedRegion> functionRegions;

      // Opt-in adjacent-pair fusion (SEMANTIC_LEASES_MLIR_FUSE=1):
      // runs before detection so contracts describe fused loops.
      if (mlirFuseEnabled()) fuseAdjacentScfForPairs(function);

      auto consider = [&](Operation *loop, Value inductionVar,
                          std::optional<long long> tripCount) {
        std::vector<DetectedRegion> infos;
        if (matchLoop(loop, inductionVar, tripCount, infos)) {
          for (auto &info : infos) {
            info.functionName = function.getSymName().str();
            functionRegions.push_back(info);
          }
        }
      };

      function.walk([&](scf::ForOp loop) {
        consider(loop, loop.getInductionVar(), scfTripCount(loop));
      });
      function.walk([&](affine::AffineForOp loop) {
        consider(loop, loop.getInductionVar(), affineTripCount(loop));
      });
      function.walk([&](linalg::GenericOp generic) {
        // Generics nested inside an scf/affine loop are handled by
        // the loop walkers above; only top-level generics are new.
        for (Operation *a = generic.getOperation(); a;
             a = a->getParentOp()) {
          if (isa<scf::ForOp, affine::AffineForOp>(a)) return;
        }
        DetectedRegion info;
        if (matchLinalgGeneric(generic, info)) {
          info.functionName = function.getSymName().str();
          functionRegions.push_back(info);
        }
      });

      detectWavefrontMLIR(function, functionRegions);

      // P5 host-launch plumbing (opt-in): outline recognised
      // plain memref loops into gpu.launch form. Runs after
      // detection/emission data is collected; emission below
      // uses the stored outside-loop SSA values only.
      if (std::getenv("SEMANTIC_LEASES_MLIR_GPU_LAUNCH") != nullptr) {
        // Outlining erases the loop; multi-region infos sharing
        // one loop must not outline it twice (use-after-erase).
        std::set<Operation *> outlinedLoops;
        for (DetectedRegion &info : functionRegions) {
          if (info.kind != "indirect_update" || info.wavefront) continue;
          if (!info.loop || !isa<scf::ForOp>(info.loop)) continue;
          if (outlinedLoops.count(info.loop)) continue;
          if (!isa<MemRefType>(info.outputBaseValue.getType())) continue;
          if (info.tripCount <= 0) continue;
          outlinedLoops.insert(info.loop);
          outlineMemrefLoopToGpuLaunch(
              cast<scf::ForOp>(info.loop), info.tripCount);
          // Outlining erases the loop; drop the dangling pointer
          // so later passes over this info (region-id attr below)
          // cannot dereference freed memory. (Survived on LLVM 18
          // by allocator luck; segfaults on LLVM 23/macOS.)
          info.loop = nullptr;
        }
      }

      // Resolve real buffer names from the SSA values matched above.
      AsmState asmState(function);
      for (DetectedRegion &info : functionRegions) {
        info.indexBase = valueName(info.indexBaseValue, asmState);
        if (info.deltaBaseValue) {
          info.deltaBase = valueName(info.deltaBaseValue, asmState);
        }
        info.outputBase = valueName(info.outputBaseValue, asmState);
        {
          // Plan J Phase 3 (MLIR): classify function arguments by
          // store targets (memref.store roots).
          std::set<void*> written;
          function.walk([&](memref::StoreOp store) {
            Value mem = store.getMemref();
            while (Operation* def = mem.getDefiningOp()) {
              auto sub = dyn_cast<memref::SubViewOp>(def);
              if (!sub) break;
              mem = sub.getSource();
            }
            written.insert(mem.getAsOpaquePointer());
          });
          for (Value arg : function.getArguments()) {
            const std::string name = valueName(arg, asmState);
            if (name.empty() || name == "%null" || arg == info.indexBaseValue) {
              if (arg == info.indexBaseValue)
                info.memoryClasses.emplace_back(name, "index_stream");
              continue;
            }
            if (arg == info.outputBaseValue) {
              info.memoryClasses.emplace_back(name, "streaming");
            } else if (!written.count(arg.getAsOpaquePointer())) {
              info.memoryClasses.emplace_back(name, "read_only_shared");
            } else {
              info.memoryClasses.emplace_back(name, "persistent");
            }
          }
        }
        // Identity is derived only after the function and buffer names
        // are resolved, so two textually identical regions in different
        // functions do not share a hash by accident.
        info.requirementsHash = regionHash(info);
      }

      for (DetectedRegion &info : functionRegions) {
        regions.push_back(std::move(info));
      }
    });

    // Stable per-region identity attached to the IR, numbered across
    // the whole module.
    int regionId = 1;
    for (DetectedRegion &info : regions) {
      // info.loop is null for regions whose loop was outlined
      // (erased) by the gpu.launch plumbing above.
      if (info.loop) {
        info.loop->setAttr(
            "semantic.region_id",
            IntegerAttr::get(IntegerType::get(info.loop->getContext(), 32),
                             regionId));
      }
      ++regionId;
    }

    // V7.0: embed the same per-region records the LLVM frontend
    // embeds, so MLIR-produced modules carry runtime-consumable
    // metadata after translation to LLVM IR/object. Payloads are
    // the per-region requirementsJson strings, in region order.
    for (std::size_t i = 0; i < regions.size(); ++i) {
      embedRecord(module, static_cast<int>(i) + 1,
                  requirementsJson(static_cast<int>(i) + 1, regions[i]));
    }

    const int count = static_cast<int>(regions.size());

    const char *env = std::getenv("SEMANTIC_LEASES_MLIR_OUT");
    const std::string path = env ? env : "contract_from_mlir.json";

    const std::string document = slMaybeSignJson(unifiedJson(regions));
    if (path == "-") {
      llvm::outs() << "semantic-leases: regions=" << count << "\n";
      llvm::outs() << document;
    } else {
      // Always emit exactly one document, even for zero regions
      // (BUGS #7). The legacy first-region fields remain at top level
      // so the V5.16 runtime keeps working.
      std::ofstream out(path);
      out << document;
    }

    module.emitRemark()
        << "semantic-leases: region(s)=" << count
        << " trip-derived-budgets=" << (regions.empty() ? "n/a" : "yes");
  }
};

}  // namespace

std::unique_ptr<Pass> createSemanticLeasesPass() {
  return std::make_unique<SemanticLeasesPass>();
}

void registerSemanticLeasesPasses() {
  registerPass([]() -> std::unique_ptr<Pass> {
    return createSemanticLeasesPass();
  });
}
