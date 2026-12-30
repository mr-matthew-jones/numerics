# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2026 Matthew Jones
# The headers as CUDA code, tested without a GPU. Included by CMakeLists.txt with -DMMJ_NUMERICS_TEST_CUDA=ON.
# See README.md in this directory.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80)
endif()
if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
    set(CMAKE_CUDA_HOST_COMPILER ${CMAKE_CXX_COMPILER})   # one compiler for the whole build
endif()
enable_language(CUDA)
set(CUDA_TESTS ${CMAKE_CURRENT_LIST_DIR})

# 1. Every function compiles for a GPU. NDEBUG, because an assert in a kernel becomes a call that prints a message.
add_library(mmj_numerics_cuda_kernels OBJECT ${CUDA_TESTS}/kernels.cu)
target_link_libraries(mmj_numerics_cuda_kernels PRIVATE mmj::numerics)
target_compile_features(mmj_numerics_cuda_kernels PRIVATE cuda_std_20)
target_compile_definitions(mmj_numerics_cuda_kernels PRIVATE MMJ_COMPILE_ONLY NDEBUG)
if(MMJ_NUMERICS_WARNINGS_AS_ERRORS)
    target_compile_options(mmj_numerics_cuda_kernels PRIVATE "SHELL:-Werror all-warnings")
endif()

# 2. The instructions generated for the GPU, translated to C++ and run on the CPU.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_library(mmj_numerics_cuda_ptx OBJECT ${CUDA_TESTS}/kernels.cu)
target_link_libraries(mmj_numerics_cuda_ptx PRIVATE mmj::numerics)
target_compile_features(mmj_numerics_cuda_ptx PRIVATE cuda_std_20)
target_compile_definitions(mmj_numerics_cuda_ptx PRIVATE NDEBUG)
target_compile_options(mmj_numerics_cuda_ptx PRIVATE -O3)
set_target_properties(mmj_numerics_cuda_ptx PROPERTIES CUDA_PTX_COMPILATION ON)
set(translated ${CMAKE_CURRENT_BINARY_DIR}/cuda/ptx_kernels.inc)
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/cuda)
add_custom_command(OUTPUT ${translated}
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/tools/cuda/ptx_to_cpp.py
            $<TARGET_OBJECTS:mmj_numerics_cuda_ptx> ${translated}
    DEPENDS mmj_numerics_cuda_ptx $<TARGET_OBJECTS:mmj_numerics_cuda_ptx> ${PROJECT_SOURCE_DIR}/tools/cuda/ptx_to_cpp.py
    COMMENT "Translating the GPU instructions to C++"
    VERBATIM)
mmj_numerics_gtest(cuda.accuracy_test SOURCES ${CUDA_TESTS}/accuracy_test.cpp ${translated} LABELS unit cuda)
target_include_directories(mmj_numerics_cuda.accuracy_test PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/cuda)
if(NOT MSVC)
    # The GPU's fused multiply-adds are explicit, so the compiler must not add any.
    target_compile_options(mmj_numerics_cuda.accuracy_test PRIVATE -ffp-contract=off)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        target_compile_options(mmj_numerics_cuda.accuracy_test PRIVATE -mfma)   # else std::fma is a slow library call
    endif()
endif()

# 3. The unit tests, compiled by nvcc and run on the CPU: the same functions, called from the CPU side of a CUDA program.
function(mmj_numerics_cuda_cpu_test name source)
    set(target mmj_numerics_cuda.${name})
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE mmj::numerics GTest::gtest_main)
    target_compile_features(${target} PRIVATE cuda_std_20)
    # The generators in these tests are CPU functions, which nvcc warns about in a function that a GPU could call too.
    target_compile_options(${target} PRIVATE "SHELL:-diag-suppress 20011,20014")
    set_target_properties(${target} PROPERTIES OUTPUT_NAME cuda.${name})
    add_test(NAME cuda.${name} COMMAND ${target})
    set_tests_properties(cuda.${name} PROPERTIES LABELS "unit;cuda" TIMEOUT 600)
endfunction()

foreach(test conversion/round_cast_test conversion/fixed_point_test transform/endpoints_test
        sampling/sphere_test sampling/normal_test sampling/params_test)
    get_filename_component(name ${test} NAME)
    set(source ${CMAKE_CURRENT_BINARY_DIR}/cuda/${name}.cu)
    file(CONFIGURE OUTPUT ${source} @ONLY CONTENT "// Written by tests/numerics/cuda/tests.cmake.\n#include \"${TS}/${test}.cpp\"\n")
    mmj_numerics_cuda_cpu_test(${name} ${source})
endforeach()

# 4. CUDA's own inverse normal functions, whose CPU versions are an independent check of Normal::reference.
mmj_numerics_cuda_cpu_test(builtins_test ${CUDA_TESTS}/builtins_test.cu)

# All of the above, without the other tests.
get_property(targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
list(FILTER targets INCLUDE REGEX "^mmj_numerics_cuda")
add_custom_target(mmj_numerics_cuda_tests DEPENDS ${targets})
