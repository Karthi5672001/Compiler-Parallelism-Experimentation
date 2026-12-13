# Semantic Leases V5.12 runtime build.
#
#   make            build ./contract_test (with embedded metadata)
#   make gate       rebuild, mirror the contract at the repo root, run it
#   make clean
#
# Portable across macOS (Homebrew LLVM/libomp), Linux, and WSL2.
# CMakeLists.txt provides the CMake alternative.
#
# Overrides:
#   CXX, CXXFLAGS, LLVM_BIN, LLVM_CONFIG, CLANGXX, OPT, EXTRA_INCLUDES,
#   EXTRA_LDFLAGS, LLVM_SOURCE_DIR, PASS_PLUGIN
#
# The Metal adapter is Apple-only. On other platforms the stub is built
# and no Metal/Foundation framework is referenced.

UNAME_S := $(shell uname -s)

# --- Host compiler ------------------------------------------------------
# make predefines CXX, so ?= would not override it. On macOS default to
# the Homebrew clang++ that matches Homebrew LLVM; elsewhere use the
# first clang++/g++ on PATH.
ifeq ($(origin CXX),default)
  ifeq ($(UNAME_S),Darwin)
    CXX := /opt/homebrew/opt/llvm/bin/clang++
  else
    CXX := $(shell command -v clang++ 2>/dev/null || \
                    command -v g++ 2>/dev/null)
  endif
endif

CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -fopenmp
EXTRA_INCLUDES ?=
EXTRA_LDFLAGS ?=
INCLUDES = -Iinclude $(EXTRA_INCLUDES)
LDFLAGS = $(EXTRA_LDFLAGS)

# The NVPTX adapter resolves libcuda at runtime with dlopen (no CUDA
# toolkit link); on Linux that needs libdl (a stub on glibc >= 2.34).
ifeq ($(UNAME_S),Linux)
LDFLAGS += -ldl
endif

# Homebrew prefixes differ between Apple Silicon (/opt/homebrew) and
# Intel (/usr/local). Linux uses the system OpenMP installation.
ifeq ($(UNAME_S),Darwin)
  ifeq ($(wildcard /opt/homebrew/opt/llvm/bin/opt),)
    HOMEBREW_PREFIX ?= /usr/local
    HOMEBREW_LLVM ?= /usr/local/opt/llvm
    HOMEBREW_LIBOMP ?= /usr/local/opt/libomp
  else
    HOMEBREW_PREFIX ?= /opt/homebrew
    HOMEBREW_LLVM ?= /opt/homebrew/opt/llvm
    HOMEBREW_LIBOMP ?= /opt/homebrew/opt/libomp
  endif
  INCLUDES += -I$(HOMEBREW_PREFIX)/include \
              -I$(HOMEBREW_LLVM)/include -I$(HOMEBREW_LIBOMP)/include
  LDFLAGS += -L$(HOMEBREW_LIBOMP)/lib
endif

# --- LLVM tools ---------------------------------------------------------
# Prefer one coherent toolchain: on macOS the Homebrew LLVM that also
# built the plugin; on Linux whatever llvm-config reports. Mixing a
# system clang with a different LLVM's opt produces incompatible IR.
# All values remain overridable.
LLVM_CONFIG ?= $(shell command -v llvm-config 2>/dev/null)
ifneq ($(UNAME_S),Darwin)
LLVM_BIN ?= $(shell $(LLVM_CONFIG) --bindir 2>/dev/null)
endif
ifeq ($(strip $(LLVM_BIN)),)
  ifeq ($(UNAME_S),Darwin)
    ifneq ($(wildcard $(HOMEBREW_LLVM)/bin/opt),)
      LLVM_BIN := $(HOMEBREW_LLVM)/bin
    else
      LLVM_BIN := $(shell $(LLVM_CONFIG) --bindir 2>/dev/null)
    endif
  else
    LLVM_BIN := /usr/bin
  endif
endif
ifeq ($(strip $(LLVM_BIN)),)
  LLVM_BIN := /usr/bin
endif

# The metadata pipeline needs clang++ specifically (g++ cannot emit
# LLVM IR), so do not fall back to g++ here.
CLANGXX ?= $(firstword $(wildcard $(LLVM_BIN)/clang++ $(LLVM_BIN)/clang) \
                     $(shell command -v clang++ 2>/dev/null) \
                     $(shell command -v clang 2>/dev/null))
OPT ?= $(firstword $(wildcard $(LLVM_BIN)/opt) \
                   $(shell command -v opt 2>/dev/null))

# Support both layouts: compiler/ in the working tree, llvm/ in the
# exported archive. Override LLVM_SOURCE_DIR or PASS_PLUGIN if needed.
LLVM_SOURCE_DIR ?= $(firstword $(wildcard ../compiler ../llvm))
ifeq ($(strip $(LLVM_SOURCE_DIR)),)
LLVM_SOURCE_DIR := ../compiler
endif
PLUGIN_SUFFIX ?= $(if $(filter Darwin,$(UNAME_S)),dylib,so)
PASS_PLUGIN ?= $(LLVM_SOURCE_DIR)/IndirectUpdatePass.$(PLUGIN_SUFFIX)
METADATA_SOURCE ?= $(LLVM_SOURCE_DIR)/indirect_update_demo.cpp
METADATA_DIR = metadata
METADATA_LL = $(METADATA_DIR)/indirect_update_demo.ll
METADATA_OPT_LL = $(METADATA_DIR)/indirect_update_demo_opt.ll
METADATA_OBJ = $(METADATA_DIR)/indirect_update_demo_opt.o

SRC = $(wildcard src/*.cpp)
OBJ = $(SRC:.cpp=.o)

# --- Metal adapter (Apple only) ----------------------------------------
# On other platforms the stub in src/metal_backend_stub.cpp supplies
# the unavailable factory, so no Objective-C++ or framework links are
# needed.
ifeq ($(UNAME_S),Darwin)
METAL_OBJ = src/metal_backend.o
METAL_LDFLAGS = -framework Metal -framework Foundation
METAL_TARGET = metal
else
METAL_OBJ =
METAL_LDFLAGS =
METAL_TARGET =
endif

# Sanitised builds must compile the Metal TU with the sanitizer
# flags too: reusing the plain metal_backend.o would leave its
# ASan container annotations inactive (the FP-plan driver copies
# need __sanitizer_annotate_contiguous_container under ASan).
ifeq ($(UNAME_S),Darwin)
METAL_SAN_OBJ = src/metal_backend_san.o
else
METAL_SAN_OBJ =
endif
OBJ += $(METAL_OBJ)

contract_test: $(OBJ) $(METADATA_OBJ)
	$(CXX) $(CXXFLAGS) $(OBJ) $(METADATA_OBJ) -o $@ $(LDFLAGS) $(METAL_LDFLAGS)

# Backward-compatibility demonstration: no metadata section.
contract_test_no_metadata: $(OBJ)
	$(CXX) $(CXXFLAGS) $(OBJ) -o $@ $(LDFLAGS) $(METAL_LDFLAGS)

src/%.o: src/%.cpp include/semantic_leases.hpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

ifeq ($(UNAME_S),Darwin)
src/%.o: src/%.mm include/semantic_leases.hpp
	$(CXX) $(CXXFLAGS) -fobjc-arc $(INCLUDES) -c $< -o $@
endif

src/metal_backend_san.o: src/metal_backend.mm include/semantic_leases.hpp
	$(CXX) -std=c++17 -O1 -g -fopenmp \
	  -fsanitize=address,undefined -fno-omit-frame-pointer \
	  -fobjc-arc $(INCLUDES) -c $< -o $@

$(METADATA_DIR):
	mkdir -p $(METADATA_DIR)

# Fail early with actionable messages instead of an empty $(OPT) path.
check-llvm:
	@test -n "$(CLANGXX)" || { \
	  echo "error: no clang++ found; set CLANGXX or install LLVM"; exit 1; }
	@test -n "$(OPT)" || { \
	  echo "error: no opt found; set LLVM_BIN/OPT or install LLVM"; exit 1; }

$(METADATA_LL): $(METADATA_SOURCE) | $(METADATA_DIR) check-llvm
	$(CLANGXX) -O0 -Xclang -disable-O0-optnone -emit-llvm -S $< -o $@

$(METADATA_OPT_LL): $(METADATA_LL) $(PASS_PLUGIN) | check-llvm
	INDIRECT_UPDATE_REQUIREMENTS_OUT=$(METADATA_DIR)/contract_from_llvm.json \
	  $(OPT) -load-pass-plugin=$(PASS_PLUGIN) \
	  -passes=indirect-update $< -o $@

$(METADATA_OBJ): $(METADATA_OPT_LL) | check-llvm
	$(CLANGXX) -c $< -o $@

# Contract consumer paths are resolved relative to the process cwd, so
# mirror the generated contract at the repository root where the
# documented gate command runs.
sync-contract: $(METADATA_OPT_LL)
	cp $(METADATA_DIR)/contract_from_llvm.json ../contract_from_llvm.json

gate: contract_test sync-contract stage5 executor formal $(METAL_TARGET)

# Nightly tier: 100k-config SEG-CERT bound campaign (~5 s).
campaign: contract_test
	SEG_CERT_CAMPAIGN=100000 ./contract_test --executor-tests
	cd .. && ./semantic-leases-v5_16/contract_test 200000 mixed contract_from_llvm.json

# V5.17 focused runtime tests: parsing/selection, digest-first
# validation, alias evidence, plans, lease binding, cache binding.
stage5: contract_test
	./contract_test --stage5-tests

# V6.0 backend-independent executor and lease-lifecycle tests.
executor: contract_test
	./contract_test --executor-tests

# Exhaustive lease-model invariant checking (INV1-10, deadline/cancel,
# plan safety cross-check). See docs/plans/MECHANISATION_SCOPING.md.
formal: contract_test
	./contract_test --formal-model

# V6.1 narrow Metal conflict-free backend (Apple platforms only).
metal: contract_test
	./contract_test --metal-tests

# Address/undefined-behaviour sanitised build (excludes the embedded
# metadata object, which is not instrumented).
sanitize: $(METAL_SAN_OBJ)
	$(CXX) -std=c++17 -O1 -g -fopenmp \
	  -fsanitize=address,undefined -fno-omit-frame-pointer \
	  $(INCLUDES) $(SRC) $(METAL_SAN_OBJ) -o contract_test_san \
	  $(LDFLAGS) $(METAL_LDFLAGS)

# ThreadSanitizer is a separate build: it cannot be combined with
# AddressSanitizer. Use it for lease-lifecycle/concurrency checks.
tsan:
	$(CXX) -std=c++17 -O1 -g -fopenmp \
	  -fsanitize=thread -fno-omit-frame-pointer \
	  $(INCLUDES) $(SRC) $(METAL_OBJ) -o contract_test_tsan \
	  $(LDFLAGS) $(METAL_LDFLAGS)

# Tier-3 libFuzzer harness for the v2 contract parser. Requires
# clang++ (GCC has no libFuzzer runtime); CLANGXX resolution above
# already prefers clang. Run a campaign with `make fuzz-campaign`
# (seeds are copied to fuzz_corpus_out/ so libFuzzer's generated
# corpus entries never pollute the pristine fuzz_corpus/ seeds).
fuzz-parser: $(SRC) fuzz_parser.cpp include/semantic_leases.hpp
	$(CLANGXX) -std=c++17 -O1 -g -fopenmp \
	  -fsanitize=fuzzer,address -fno-omit-frame-pointer \
	  $(INCLUDES) fuzz_parser.cpp \
	  $(filter-out src/main.cpp,$(SRC)) $(METAL_OBJ) \
	  -o fuzz_parser $(LDFLAGS) $(METAL_LDFLAGS)

# Campaign with hygiene: generated corpus/output stays in
# fuzz_corpus_out/ (gitignored, removed by fuzz-clean); the seed
# corpus in fuzz_corpus/ is never written to.
fuzz-campaign: fuzz-parser
	rm -rf fuzz_corpus_out
	mkdir fuzz_corpus_out
	cp fuzz_corpus/seed_* fuzz_corpus_out/
	./fuzz_parser fuzz_corpus_out -max_total_time=$${FUZZ_SECONDS:-60}

fuzz-clean:
	rm -rf fuzz_corpus_out crash-* leak-* timeout-*

# Stage-15 C ABI shared library (libsemantic_leases.dylib/.so):
# runtime sources minus the CLI entry and test drivers, plus the
# C ABI shim in src/c_api.cpp.
shared: $(SRC) $(METAL_OBJ) include/semantic_leases_c.h
	$(CXX) -std=c++17 -O2 -fPIC -shared -DSL_SHARED_LIB_NO_METADATA $(CXXFLAGS) $(INCLUDES) \
	  $(filter-out src/main.cpp src/metal_tests.cpp src/stage5_tests.cpp src/stage6_tests.cpp src/metadata.cpp,$(SRC)) \
	  $(METAL_OBJ) -o libsemantic_leases.$(PLUGIN_SUFFIX) \
	  $(LDFLAGS) $(METAL_LDFLAGS)

clean:
	rm -f $(OBJ) contract_test contract_test_san contract_test_tsan fuzz_parser libsemantic_leases.*
	rm -rf $(METADATA_DIR) *.dSYM

.PHONY: sanitize tsan clean sync-contract gate stage5 executor metal check-llvm fuzz-parser fuzz-campaign fuzz-clean shared campaign
