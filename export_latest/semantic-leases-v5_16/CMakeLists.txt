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

add_executable(contract_test
  src/main.cpp
  src/evidence.cpp
  src/leases.cpp
  src/execution.cpp
  src/backends.cpp
  src/pipeline.cpp
  src/metadata.cpp
  src/experiments.cpp
  src/adversarial.cpp
  src/fuzz.cpp
  src/numerical.cpp
  src/formal_model.cpp
  src/stage5_tests.cpp
  src/stage6_tests.cpp
  src/metal_tests.cpp
  src/nvptx_backend.cpp
  src/nvptx_tests.cpp
  ${PLATFORM_SOURCES}
  ${METADATA_OBJ}
)

target_include_directories(contract_test PRIVATE include)
if(PLATFORM_LIBS)
  target_link_libraries(contract_test PRIVATE ${PLATFORM_LIBS})
endif()

# The NVPTX adapter resolves libcuda at runtime with dlopen (no CUDA
# toolkit link); link libdl where it exists as a separate library.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_library(DL_LIBRARY NAMES dl)
  if(DL_LIBRARY)
    target_link_libraries(contract_test PRIVATE ${DL_LIBRARY})
  endif()
endif()

# ---- OpenMP ------------------------------------------------------------
# Required: the shared header includes <omp.h> and the runtime calls
# omp_* APIs, not just pragmas.
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(contract_test PRIVATE OpenMP::OpenMP_CXX)
elseif(APPLE)
  # Homebrew libomp fallback (macOS toolchains ship no OpenMP runtime).
  target_compile_options(contract_test PRIVATE -Xpreprocessor -fopenmp
    -I/opt/homebrew/opt/libomp/include -I/opt/homebrew/include)
  target_link_directories(contract_test PRIVATE /opt/homebrew/opt/libomp/lib)
  target_link_libraries(contract_test PRIVATE omp)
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
else()
  find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp
    HINTS /opt/homebrew/include /usr/local/include /usr/include)
  if(NLOHMANN_JSON_INCLUDE_DIR)
    target_include_directories(contract_test PRIVATE
      ${NLOHMANN_JSON_INCLUDE_DIR})
  else()
    message(FATAL_ERROR
      "nlohmann/json.hpp not found. Install nlohmann-json3-dev (Debian/Ubuntu), "
      "nlohmann-json (Homebrew), or set -DNLOHMANN_JSON_INCLUDE_DIR=...")
  endif()
endif()
