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

#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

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

std::string baseName(llvm::Value *base, const char *fallback) {
  llvm::Value *stripped = stripCasts(base);
  std::string name = stripped->getName().str();
  return name.empty() ? fallback : name;
}

struct RegionInfo {
  std::string indexBase;
  std::string outputBase;
  bool unknownCalls = false;
};

std::string requirementsJson(int regionId, const RegionInfo &info) {
  std::string out;
  out += "{\n";
  out += "  \"region_id\": " + std::to_string(regionId) + ",\n";
  out += "  \"region\": {\n";
  out += "    \"kind\": \"indirect_update\",\n";
  out += "    \"inputs\": [\"" + info.indexBase + "\", \"" +
         info.outputBase + "\"],\n";
  out += "    \"outputs\": [\"" + info.outputBase + "\"]\n";
  out += "  },\n";
  out += "  \"requirements\": {\n";
  out += "    \"memory\": {\n";
  out += "      \"bounds\": \"required\",\n";
  out += "      \"access_mode\": \"read_write\"\n";
  out += "    },\n";
  out += "    \"dependence\": {\n";
  out += "      \"conflict_free\": \"preferred\",\n";
  out += "      \"reduction\": \"addition\",\n";
  out += "      \"semantics\": \"integer_modular\"\n";
  out += "    },\n";
  out += "    \"numerical\": {\n";
  out += "      \"mode\": \"strict\"\n";
  out += "    },\n";
  out += "    \"effects\": {\n";
  out += "      \"unknown_calls\": " +
         std::string(info.unknownCalls ? "true" : "false") + "\n";
  out += "    }\n";
  out += "  },\n";
  out += "  \"evidence\": {\n";
  out += "    \"window_size\": 4096,\n";
  out += "    \"max_inspected_elements\": 4096,\n";
  out += "    \"max_certificate_bytes\": 4096\n";
  out += "  },\n";
  out += "  \"scheduling_policy\": {\n";
  out += "    \"minimum_parallel_iterations\": 1024,\n";
  out += "    \"fallback\": \"sequential\"\n";
  out += "  }\n";
  out += "}\n";
  return out;
}

struct IndirectUpdatePass
    : public llvm::PassInfoMixin<IndirectUpdatePass> {
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    if (F.isDeclaration()) {
      return llvm::PreservedAnalyses::all();
    }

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
        llvm::Value *indexValue = stripCasts(
            outGep->getOperand(outGep->getNumOperands() - 1));
        auto *indexLoad = llvm::dyn_cast<llvm::LoadInst>(indexValue);
        if (!indexLoad || !indexLoad->getType()->isIntegerTy(32)) {
          continue;
        }
        auto *indexGep =
            llvm::dyn_cast<llvm::GetElementPtrInst>(
                indexLoad->getPointerOperand());
        if (!indexGep) {
          continue;
        }

        RegionInfo info;
        info.indexBase = baseName(indexGep->getOperand(0), "index");
        info.outputBase = baseName(outGep->getOperand(0), "A");
        info.unknownCalls = unknownCalls;

        static int nextRegionId = 1;
        const int regionId = nextRegionId++;

        const char *envPath =
            std::getenv("INDIRECT_UPDATE_REQUIREMENTS_OUT");
        const std::string path =
            envPath ? envPath : "contract_from_llvm.json";
        std::ofstream out(path);
        out << requirementsJson(regionId, info);

        llvm::errs() << "indirect-update: region_id=" << regionId
                     << " function=" << F.getName()
                     << " index=" << info.indexBase
                     << " output=" << info.outputBase
                     << " reduction=addition(integer_modular)"
                     << " unknown_calls="
                     << (info.unknownCalls ? "true" : "false")
                     << " obligations=[bounded_indices,"
                        "distinct_write_indices(if preferred)]"
                     << " wrote=" << path << "\n";
        return llvm::PreservedAnalyses::all();
      }
    }

    return llvm::PreservedAnalyses::all();
  }
};

bool registerPass(const llvm::StringRef &name,
                  llvm::FunctionPassManager &FPM,
                  llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
  if (name == "indirect-update") {
    FPM.addPass(IndirectUpdatePass());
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
