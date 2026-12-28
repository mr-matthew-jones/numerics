// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// std::exponential_distribution<float> as a function of one 32-bit input, so that it can be timed and swept
// over every input like the versions of Exponential. It is the version called "language" in the results,
// the one that C++ itself provides, and is not part of this library.
//
// The C++ standard fixes the distribution but not the algorithm, so the results are those of one standard
// library. libstdc++ 13 computes -log(1 - u) in float, as Exponential::standard does, except that it rounds
// u to nearest, and replaces a u of 1 by the float below 1. libstdc++ 16 rounds the same way, but discards a u of 1
// and asks the generator again. That happens for the last 128 inputs.
#pragma once

#include <cstdint>
#include <limits>
#include <random>

// In an unnamed namespace on purpose. The standard library's templates are instantiated with OneValue, which
// makes those instances local to each source file too. Otherwise the linker could merge the ones that
// platform_kernels.cpp compiles for different platforms, and keep any one of them.
namespace {

// A generator that returns a chosen value, and counts how often it is asked. If it is asked again, the value was
// discarded for rounding to 1, so it returns the largest value that does not. Returning the same one would never end.
struct OneValue {
    using result_type = std::uint32_t;
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }

    result_type value;
    unsigned draws = 0;

    result_type operator()()
    {
        return draws++ == 0 ? value : 0xffff'ff00u;
    }
};

inline float std_exponential(std::uint32_t x)
{
    OneValue bits{x};
    return std::exponential_distribution<float>{}(bits);
}

} // namespace
