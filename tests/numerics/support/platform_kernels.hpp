// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// The distribution functions built for one platform, as loops over consecutive inputs.
//
// A platform is an instruction set, with or without -ffast-math (see cmake/platforms.cmake). Each one compiles
// platform_kernels.cpp with its own flags. The functions run in a loop there, because a compiler that
// vectorises the loop can also use a different logarithm, and that is the one to measure.
#pragma once

#include <cstddef>
#include <cstdint>

struct PlatformKernel {
    const char* distribution;   // such as "Exponential"
    const char* version;        // such as "accurate", or "language" for the C++ standard library's
    void (*evaluate)(std::uint32_t first, std::size_t n, float* out);   // inputs first, first + 1, ...; see fixed_input.hpp
};

struct PlatformKernels {
    const PlatformKernel* begin;
    const PlatformKernel* end;
};
