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

#include "SemanticLeases/SemanticLeasesPass.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Config/mlir-config.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"

#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <set>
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
// when the gap expression is identically zero (adjacent ranges), a
// non-negative constant, or a non-negative combination of atoms
// known non-negative in valid executions (a value used directly as
// a subview size, or a memref.dim result) with a non-negative
// constant -- sound for every assignment, no further sign
// assumptions. Strides must still be static constants; everything
// else bails.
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
               std::optional<long long> tripCount, DetectedRegion &info) {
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
  // Walk every block and nested region, not just the first block's
  // top-level operations (BUGS #3). Nested loops are skipped so their
  // stores are attributed to the innermost loop.
  loop->walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
    if (op != loop && isa<scf::ForOp, affine::AffineForOp>(op)) {
      return WalkResult::skip();
    }
    auto store = dyn_cast<memref::StoreOp>(op);
    if (!store) {
      return WalkResult::advance();
    }

    auto add = store.getValue().getDefiningOp<arith::AddIOp>();
    if (!add || !add.getType().isInteger(64)) {
      return WalkResult::advance();
    }

    bool reloadsTarget = false;
    for (Value operand : add.getOperands()) {
      Operation *def = operand.getDefiningOp();
      if (!def) {
        continue;
      }
      if (auto load = dyn_cast<memref::LoadOp>(def)) {
        if (sameAddress(load.getMemref(), load.getIndices(),
                        store.getMemref(), store.getIndices())) {
          reloadsTarget = true;
        }
      } else if (auto load = dyn_cast<affine::AffineLoadOp>(def)) {
        if (sameAddress(load.getMemref(), load.getIndices(),
                        store.getMemref(), store.getIndices())) {
          reloadsTarget = true;
        }
      }
    }
    if (!reloadsTarget) {
      return WalkResult::advance();
    }

    for (Value indexValue : store.getIndices()) {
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
          resolveMemrefBase(store.getMemref())) {
        bool proved = false;
        const auto indexRange = staticMemrefRange(indexMemref);
        const auto outputRange = staticMemrefRange(store.getMemref());
        if (indexRange && outputRange &&
            rangesDisjoint(*indexRange, *outputRange)) {
          proved = true;
        } else {
          // Dynamic offsets/sizes: affine ranges over SSA values,
          // proven only for adjacent (or constant-gap) hulls.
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
      info.loop = loop;
      info.indexBaseValue = indexMemref;
      info.outputBaseValue = store.getMemref();
      info.indexExpr = classifyIndexExpression(indexSubscript, inductionVar);
      info.indexExpr.iv = "iv";
      info.indexExpr.form = indexExpressionForm(info.indexExpr);
      info.indexOutputAlias = alias;
      info.unknownCalls = unknownCalls;
      info.tripCount = tripCount.value_or(-1);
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
  out += "    \"kind\": \"indirect_update\",\n";
  out += "    \"function\": " + jsonStringOrNull(info.functionName) + ",\n";
  out += "    \"inputs\": [" + jsonStringOrNull(info.indexBase) + ", " +
         jsonStringOrNull(info.outputBase) + "],\n";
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
  out += "      \"access_mode\": \"read_write\",\n";
  out += "      \"index_output_alias\": \"" + info.indexOutputAlias + "\"\n";
  out += "    },\n";
  out += "    \"dependence\": {\n";
  out += "      \"conflict_free\": \"preferred\",\n";
  out += "      \"reduction\": \"addition\",\n";
  out += "      \"semantics\": \"integer_modular\",\n";
  out += "      \"overflow\": {\n";
  out += "        \"no_signed_wrap\": false,\n";
  out += "        \"no_unsigned_wrap\": false\n";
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
  appendU32(1);  // metadata version
  appendU32(static_cast<std::uint32_t>(requirements.size()));
  record += requirements;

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
#else
  // Older MLIR (e.g. distro MLIR 18 on Ubuntu 24.04): no unified
  // Op::create with the newer GlobalOp signature (externally_initialized
  // and target_specific_attrs do not exist yet); use the generated
  // build() overload through OpBuilder::create instead.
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

      auto consider = [&](Operation *loop, Value inductionVar,
                          std::optional<long long> tripCount) {
        DetectedRegion info;
        if (matchLoop(loop, inductionVar, tripCount, info)) {
          info.functionName = function.getSymName().str();
          functionRegions.push_back(info);
        }
      };

      function.walk([&](scf::ForOp loop) {
        consider(loop, loop.getInductionVar(), scfTripCount(loop));
      });
      function.walk([&](affine::AffineForOp loop) {
        consider(loop, loop.getInductionVar(), affineTripCount(loop));
      });

      // Resolve real buffer names from the SSA values matched above.
      AsmState asmState(function);
      for (DetectedRegion &info : functionRegions) {
        info.indexBase = valueName(info.indexBaseValue, asmState);
        info.outputBase = valueName(info.outputBaseValue, asmState);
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
      info.loop->setAttr(
          "semantic.region_id",
          IntegerAttr::get(IntegerType::get(info.loop->getContext(), 32),
                           regionId));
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

    const std::string document = unifiedJson(regions);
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
