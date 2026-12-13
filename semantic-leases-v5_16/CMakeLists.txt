cmake_minimum_required(VERSION 3.20)
project(semantic_leases CXX)

if(APPLE)
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 17)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---- LLVM tools --------------------------------------------------------
# Resolve opt/clang++ through llvm-config instead of assuming Homebrew.
# Both values stay overridable: -DLLVM_BIN=... or -DLLVM_CONFIG=...
find_program(LLVM_CONFIG NAMES llvm-config
  HINTS /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin)
if(LLVM_CONFIG)
  execute_process(COMMAND ${LLVM_CONFIG} --bindir
    OUTPUT_VARIABLE LLVM_CONFIG_BINDIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
endif()
if(NOT LLVM_CONFIG_BINDIR)
  if(APPLE)
    set(LLVM_CONFIG_BINDIR /opt/homebrew/opt/llvm/bin)
  else()
    set(LLVM_CONFIG_BINDIR /usr/bin)
  endif()
endif()
set(LLVM_BIN "${LLVM_CONFIG_BINDIR}" CACHE PATH "LLVM tools directory")

find_program(LLVM_CLANGXX NAMES clang++
  HINTS ${LLVM_BIN} /usr/bin)
find_program(LLVM_OPT NAMES opt
  HINTS ${LLVM_BIN} /usr/bin)

set(LLVM_SOURCE_DIR "" CACHE PATH "LLVM frontend directory (compiler/ or llvm/)")
if(NOT LLVM_SOURCE_DIR)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../compiler/indirect_update_pass.cpp)
    set(LLVM_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../compiler)
  elseif(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../llvm/indirect_update_pass.cpp)
    set(LLVM_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../llvm)
  endif()
endif()
set(PASS_PLUGIN
    ${LLVM_SOURCE_DIR}/IndirectUpdatePass${CMAKE_SHARED_LIBRARY_SUFFIX}
    CACHE FILEPATH "LLVM pass plugin")
set(METADATA_OBJ "")

# Embedded requirements metadata: compile the demo region through the
# LLVM pass and link the emitted section record into the runtime.
if(EXISTS ${PASS_PLUGIN} AND EXISTS ${LLVM_SOURCE_DIR}/indirect_update_demo.cpp
   AND LLVM_CLANGXX AND LLVM_OPT)
  set(METADATA_DIR ${CMAKE_CURRENT_BINARY_DIR}/metadata)
  set(METADATA_OBJ ${METADATA_DIR}/indirect_update_demo_opt.o)
  add_custom_command(
    OUTPUT ${METADATA_OBJ}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${METADATA_DIR}
    COMMAND ${LLVM_CLANGXX} -O0 -Xclang -disable-O0-optnone
            -emit-llvm -S
            ${LLVM_SOURCE_DIR}/indirect_update_demo.cpp
            -o ${METADATA_DIR}/indirect_update_demo.ll
    COMMAND ${CMAKE_COMMAND} -E env
            INDIRECT_UPDATE_REQUIREMENTS_OUT=${METADATA_DIR}/contract_from_llvm.json
            ${LLVM_OPT} -load-pass-plugin=${PASS_PLUGIN}
            -passes=indirect-update
            ${METADATA_DIR}/indirect_update_demo.ll
            -o ${METADATA_DIR}/indirect_update_demo_opt.ll
    COMMAND ${LLVM_CLANGXX} -c
            ${METADATA_DIR}/indirect_update_demo_opt.ll
            -o ${METADATA_OBJ}
    DEPENDS ${PASS_PLUGIN}
    COMMENT "Emitting embedded semantic-lease metadata")
else()
  message(STATUS
    "Semantic-lease metadata skipped (build the LLVM pass plugin first): "
    "${PASS_PLUGIN}")
endif()

# ---- Platform sources --------------------------------------------------
set(PLATFORM_SOURCES src/metal_backend_stub.cpp)
set(PLATFORM_LIBS "")
if(APPLE)
  list(APPEND PLATFORM_SOURCES src/metal_backend.mm)
  set_source_files_properties(src/metal_backend.mm
    PROPERTIES COMPILE_FLAGS "-fobjc-arc")
  list(APPEND PLATFORM_LIBS "-framework Metal" "-framework Foundation")
endif()

set(SL_RUNTIME_SOURCES
  src/evidence.cpp
  src/leases.cpp
  src/execution.cpp
  src/backends.cpp
  src/fp_segment.cpp
  src/nvptx_backend.cpp
  src/pipeline.cpp
  src/metadata.cpp
  src/experiments.cpp
  src/adversarial.cpp
  src/fuzz.cpp
  src/numerical.cpp
  src/formal_model.cpp
  src/dispatcher.cpp
  src/c_api.cpp
)

add_executable(contract_test
  src/main.cpp
  src/stage5_tests.cpp
  src/stage6_tests.cpp
  src/metal_tests.cpp
  src/nvptx_tests.cpp
  ${SL_RUNTIME_SOURCES}
  ${PLATFORM_SOURCES}
  ${METADATA_OBJ}
)

# Stage-15 C ABI shared library (no CLI entry, no test drivers, no
# embedded-metadata object -- getsectiondata would target the host
# executable header, which is meaningless inside a shared library).
set(SL_SHARED_SOURCES ${SL_RUNTIME_SOURCES})
list(REMOVE_ITEM SL_SHARED_SOURCES src/metadata.cpp)
add_library(semantic_leases_shared SHARED
  ${SL_SHARED_SOURCES}
  ${PLATFORM_SOURCES}
)
target_compile_definitions(semantic_leases_shared PRIVATE
  SL_SHARED_LIB_NO_METADATA)
set_target_properties(semantic_leases_shared PROPERTIES
  OUTPUT_NAME semantic_leases)

target_include_directories(contract_test PRIVATE include)
target_include_directories(semantic_leases_shared PRIVATE include)
if(PLATFORM_LIBS)
  target_link_libraries(contract_test PRIVATE ${PLATFORM_LIBS})
  target_link_libraries(semantic_leases_shared PRIVATE ${PLATFORM_LIBS})
endif()

# ---- OpenMP ------------------------------------------------------------
# Required: the shared header includes <omp.h> and the runtime calls
# omp_* APIs, not just pragmas.
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(contract_test PRIVATE OpenMP::OpenMP_CXX)
  target_link_libraries(semantic_leases_shared PRIVATE OpenMP::OpenMP_CXX)
elseif(APPLE)
  # Homebrew libomp fallback (macOS toolchains ship no OpenMP runtime).
  target_compile_options(contract_test PRIVATE -Xpreprocessor -fopenmp
    -I/opt/homebrew/opt/libomp/include -I/opt/homebrew/include)
  target_link_directories(contract_test PRIVATE /opt/homebrew/opt/libomp/lib)
  target_link_libraries(contract_test PRIVATE omp)
  target_compile_options(semantic_leases_shared PRIVATE -Xpreprocessor -fopenmp
    -I/opt/homebrew/opt/libomp/include -I/opt/homebrew/include)
  target_link_directories(semantic_leases_shared PRIVATE /opt/homebrew/opt/libomp/lib)
  target_link_libraries(semantic_leases_shared PRIVATE omp)
else()
  message(FATAL_ERROR
    "OpenMP not found. Install libomp (clang) or libgomp (gcc), e.g. "
    "'sudo apt install libomp-dev', or pass "
    "-DOpenMP_CXX_FLAGS=... -DOpenMP_CXX_LIB_NAMES=... -DOpenMP_omp_LIBRARY=...")
endif()

# ---- JSON --------------------------------------------------------------
find_package(nlohmann_json QUIET)
if(nlohmann_json_FOUND)
  target_link_libraries(contract_test PRIVATE nlohmann_json::nlohmann_json)
  target_link_libraries(semantic_leases_shared PRIVATE nlohmann_json::nlohmann_json)
else()
  find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp
    HINTS /opt/homebrew/include /usr/local/include /usr/include)
  if(NLOHMANN_JSON_INCLUDE_DIR)
    target_include_directories(contract_test PRIVATE
      ${NLOHMANN_JSON_INCLUDE_DIR})
    target_include_directories(semantic_leases_shared PRIVATE
      ${NLOHMANN_JSON_INCLUDE_DIR})
  else()
    message(FATAL_ERROR
      "nlohmann/json.hpp not found. Install nlohmann-json3-dev (Debian/Ubuntu), "
      "nlohmann-json (Homebrew), or set -DNLOHMANN_JSON_INCLUDE_DIR=...")
  endif()
endif()

# ---- Tests (CTest) -----------------------------------------------------
# `ctest --test-dir <build>` runs the gates that need no extra setup:
# executor/stage5 are pure CPU; metal is the hardware gate (SKIP ==
# pass on non-Apple via the stub's exit 0). The differential fuzz
# case is short and only registered when embedded metadata was
# generated (its contract path must exist at test time).
include(CTest)
if(BUILD_TESTING)
  # The NVPTX adapter resolves libcuda at runtime with dlopen (no CUDA
# toolkit link); link libdl where it exists as a separate library.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_library(DL_LIBRARY NAMES dl)
  if(DL_LIBRARY)
    target_link_libraries(contract_test PRIVATE ${DL_LIBRARY})
    target_link_libraries(semantic_leases_shared PRIVATE ${DL_LIBRARY})
  endif()
endif()
  add_test(NAME nvptx COMMAND contract_test --nvptx-tests)
  set_tests_properties(nvptx PROPERTIES LABELS hardware)
add_test(NAME executor COMMAND contract_test --executor-tests)
  add_test(NAME formal COMMAND contract_test --formal-model)
  set_tests_properties(formal PROPERTIES TIMEOUT 120)
  add_test(NAME stage5 COMMAND contract_test --stage5-tests)
  add_test(NAME metal COMMAND contract_test --metal-tests)
  set_tests_properties(metal PROPERTIES LABELS hardware)
  if(METADATA_OBJ)
    add_test(NAME fuzz_short
      COMMAND contract_test --fuzz 50
              ${METADATA_DIR}/contract_from_llvm.json 12345)
    set_tests_properties(fuzz_short PROPERTIES TIMEOUT 120)
  endif()
endif()

# ---- Install (scripts/install.sh one-command installer) ----
include(GNUInstallDirs)
install(TARGETS semantic_leases_shared
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/semantic-leases)
