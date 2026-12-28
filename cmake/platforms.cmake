# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2026 Matthew Jones
# The platforms that the distributions and samplers are measured on: each instruction set, with and without
# -ffast-math. They are x86-64, AVX2 and AVX-512, or on 64-bit Arm the baseline, which includes NEON. With it, compilers vectorise the square roots and logarithms, with less accurate vector
# versions, so speed and accuracy both change. That makes it a platform of its own.
#
# MMJ_PLATFORMS                 the platforms this compiler can build, such as avx2_fast
# MMJ_PLATFORM_<name>_FLAGS     compile options
# MMJ_PLATFORM_<name>_CPU       a C++ expression: whether the processor can run it
# MMJ_PLATFORM_LIBS             what a program using any of them links
#
# Only the platforms of the target architecture are listed, and none for MSVC. All platforms are built with -O3, whatever the
# build type is. The flags are not given to the linker, where -ffast-math would also make the whole program
# treat subnormal numbers as zero.
include_guard(DIRECTORY)   # not GLOBAL: the tests and the benchmarks each need the variables
include(CheckCXXCompilerFlag)

set(MMJ_PLATFORMS "")
set(MMJ_PLATFORM_LIBS "")
if(MSVC)
    set(MMJ_ISAS "")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    set(MMJ_ISAS x86_64 avx2 avx512)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    set(MMJ_ISAS arm64)
else()
    set(MMJ_ISAS "")
endif()
if(MMJ_ISAS)
    set(MMJ_FAST_FLAGS -ffast-math)
    # GCC finds glibc's vector logarithm by itself; Clang has to be told.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND "x86_64" IN_LIST MMJ_ISAS)
        check_cxx_compiler_flag(-fveclib=libmvec MMJ_NUMERICS_HAS_LIBMVEC)
        if(MMJ_NUMERICS_HAS_LIBMVEC)
            list(APPEND MMJ_FAST_FLAGS -fveclib=libmvec)
            set(MMJ_PLATFORM_LIBS mvec m)
        endif()
    endif()

    set(MMJ_ISA_x86_64_FLAGS "")
    set(MMJ_ISA_x86_64_CPU "true")
    set(MMJ_ISA_arm64_FLAGS "")
    set(MMJ_ISA_arm64_CPU "true")
    set(MMJ_ISA_avx2_FLAGS -mavx2 -mfma)
    set(MMJ_ISA_avx2_CPU "(__builtin_cpu_supports(\"avx2\") && __builtin_cpu_supports(\"fma\"))")
    set(MMJ_ISA_avx512_FLAGS -mavx512f -mavx512dq -mavx512bw -mavx512vl -mfma -mprefer-vector-width=512)
    set(MMJ_ISA_avx512_CPU "(__builtin_cpu_supports(\"avx512dq\") && __builtin_cpu_supports(\"avx512bw\") && __builtin_cpu_supports(\"avx512vl\"))")

    foreach(isa IN LISTS MMJ_ISAS)
        string(REPLACE ";" " " flags "${MMJ_ISA_${isa}_FLAGS}")
        check_cxx_compiler_flag("${flags}" MMJ_NUMERICS_HAS_${isa})
        if(MMJ_NUMERICS_HAS_${isa})
            list(APPEND MMJ_PLATFORMS ${isa} ${isa}_fast)
            set(MMJ_PLATFORM_${isa}_FLAGS -O3 ${MMJ_ISA_${isa}_FLAGS})
            set(MMJ_PLATFORM_${isa}_fast_FLAGS -O3 ${MMJ_ISA_${isa}_FLAGS} ${MMJ_FAST_FLAGS})
            set(MMJ_PLATFORM_${isa}_CPU "${MMJ_ISA_${isa}_CPU}")
            set(MMJ_PLATFORM_${isa}_fast_CPU "${MMJ_ISA_${isa}_CPU}")
        endif()
    endforeach()
endif()
