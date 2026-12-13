import pathlib

p = pathlib.Path(r"C:\Users\Karthi\Compiler work\compiler\indirect_update_pass.cpp")
t = p.read_text(encoding="utf-8")

def rep(old, new, label):
    global t
    assert t.count(old) == 1, f"{label}: count={t.count(old)}"
    t = t.replace(old, new, 1)
    print("patched", label)

rep("""  // V5.17: "proved_disjoint" or "required" (runtime must check).
  std::string indexOutputAlias = "required";""",
    """  // V5.17: "proved_disjoint" or "required" (runtime must check).
  std::string indexOutputAlias = "required";
  // Schema v2 container bases: byte offsets from the named root
  // in buffer-element units (emitted only for container forms).
  long long indexBaseOffsetElems = 0;
  long long outputBaseOffsetElems = 0;
  bool containerForm = false;""", "regioninfo fields")

rep("""               "|fp=" + std::string(info.fpRelaxed ? "1" : "0") + ":" +
               std::to_string(info.fpBits) +""",
    """               "|fp=" + std::string(info.fpRelaxed ? "1" : "0") + ":" +
               std::to_string(info.fpBits) +
               (info.containerForm
                    ? "|coff=" + std::to_string(info.indexBaseOffsetElems) +
                          ":" + std::to_string(info.outputBaseOffsetElems)
                    : "") +""", "hash")

rep("""enum class AliasRelation {""",
    """// Schema v2 container bases: resolve a buffer base to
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
  for (int iter = 0; iter < 16; ++iter) {
    v = stripCasts(v);
    if (!v) return out;
    if (auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(v)) {
      llvm::Type *ty = gep->getSourceElementType();
      bool ok = true;
      for (unsigned oi = 1; oi < gep->getNumOperands(); ++oi) {
        auto *ci = llvm::dyn_cast<llvm::ConstantInt>(
            stripCasts(gep->getOperand(oi)));
        if (!ci) { ok = false; break; }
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
      if (!ok) return out;
      v = gep->getPointerOperand();
      continue;
    }
    if (auto *load = llvm::dyn_cast<llvm::LoadInst>(v)) {
      pointerField = true;
      out.containerForm = true;
      v = load->getPointerOperand();
      continue;
    }
    if (auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(v)) {
      if (out.offsetBytes != 0 || pointerField) return out;
      llvm::Value *found = firstStoredValue(alloca, F);
      if (!found) return out;
      v = found;
      continue;
    }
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

enum class AliasRelation {""", "containerBaseInfo")

rep("""      // V5.17 alias policy: same storage is refused; NoAlias is
      // proved disjoint; MayAlias becomes a runtime obligation rather
      // than an unsound compile-time assumption.
      const AliasRelation relation =
          storageRelation(indexGep->getOperand(0), outGep->getOperand(0),
                          indexLoad, store, AA, F);
      if (relation == AliasRelation::SameStorage) {
        llvm::errs() << "indirect-update: skipping region: index and "
                        "output bases may alias\\n";
        continue;
      }

      // Container-indirect exactness: bases reached through loads
      // from non-alloca memory (struct fields, *pp derefs) cannot
      // be named exactly (see baseChainIsExact); refuse rather
      // than emit under the address root's name.
      if (!baseChainIsExact(indexGep->getOperand(0), F) ||
          !baseChainIsExact(outGep->getOperand(0), F)) {
        llvm::errs() << "indirect-update: skipping region: "
                        "memory-derived base (container/double "
                        "indirection) is not exactly nameable\\n";
        continue;
      }""",
    """      // Container bases (schema v2): resolve (root, byte offset)
      // exactly or refuse; offsets make field buffers nameable.
      const ContainerBase idxBase =
          containerBaseInfo(indexGep->getOperand(0), F);
      const ContainerBase outBase =
          containerBaseInfo(outGep->getOperand(0), F);
      if (!idxBase.exact || !outBase.exact) {
        llvm::errs() << "indirect-update: skipping region: "
                        "memory-derived base (container/double "
                        "indirection) is not exactly nameable\\n";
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
                          "output bases may alias\\n";
          continue;
        }
      }""", "site restructure")

rep("""      info.indexOutputAlias = relation == AliasRelation::Disjoint
                                  ? "proved_disjoint"
                                  : "required";""",
    """      info.indexOutputAlias = relation == AliasRelation::Disjoint
                                  ? "proved_disjoint"
                                  : "required";
      info.containerForm = containerForm;
      info.indexBaseOffsetElems = idxOffElems;
      info.outputBaseOffsetElems = outOffElems;""", "info fill")

rep("""  out += "      \\"masked\\": " + std::string(info.masked ? "true" : "false");""",
    """  out += "      \\"masked\\": " + std::string(info.masked ? "true" : "false");
  if (info.containerForm) {
    out += ",\\n      \\"index_base_offset_elems\\": " +
           std::to_string(info.indexBaseOffsetElems) +
           ",\\n      \\"output_base_offset_elems\\": " +
           std::to_string(info.outputBaseOffsetElems);
  }""", "emission")

p.write_text(t, encoding="utf-8")
print("container patch applied")
