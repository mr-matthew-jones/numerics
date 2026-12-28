// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// The input of a distribution function for each 32-bit x, which stands for u = x * 2^-32.
//
// Most classes take x itself. The classes with a float input get u rounded to nearest, as a sampler would pass it.
// Many x then give the same float, and trying every x makes the inputs uniform in value. Trying every float bit
// pattern once would not: most of them are tiny numbers that a sampler almost never produces.
#pragma once

#include <cstdint>
#include <type_traits>

// In an unnamed namespace on purpose, for the reason given in std_exponential.hpp.
namespace {

template <class Input>
inline Input fixed_input(std::uint32_t x)
{
    if constexpr (std::is_same_v<Input, float>)
        return static_cast<float>(x) * 0x1p-32f;
    else
        return x;
}

} // namespace
