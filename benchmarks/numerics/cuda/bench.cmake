# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2026 Matthew Jones
# The GPU benchmark. Included by CMakeLists.txt with -DMMJ_NUMERICS_BUILD_GPU_BENCHMARKS=ON.
# tools/bench/run_gpu_benchmarks.py configures this, for the GPU in the machine.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80)
endif()
if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND NOT MSVC)
    set(CMAKE_CUDA_HOST_COMPILER ${CMAKE_CXX_COMPILER})   # one compiler for the whole build
endif()
enable_language(CUDA)
find_package(Threads REQUIRED)
add_executable(mmj_numerics_gpu_bench ${CMAKE_CURRENT_LIST_DIR}/gpu_bench.cu)
target_link_libraries(mmj_numerics_gpu_bench PRIVATE mmj::numerics Threads::Threads)
target_compile_features(mmj_numerics_gpu_bench PRIVATE cuda_std_20)
# NDEBUG in every build, because an assert in a kernel becomes a call that prints a message.
target_compile_definitions(mmj_numerics_gpu_bench PRIVATE NDEBUG)
if(MSVC)
    target_compile_definitions(mmj_numerics_gpu_bench PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
    target_compile_options(mmj_numerics_gpu_bench PRIVATE "SHELL:-Xcompiler=/utf-8 -Xcompiler=/Zc:__cplusplus")
endif()
set_target_properties(mmj_numerics_gpu_bench PROPERTIES OUTPUT_NAME gpu_bench)
