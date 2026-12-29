// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// The baseline in support/std_exponential.hpp is a fair one: std::exponential_distribution<float> uses exactly
// one 32-bit value, in the same direction as Exponential.
#include <gtest/gtest.h>

#include <cstdint>
#include <random>

#include "../support/std_exponential.hpp"
#include <mmj/numerics/distribution/exponential.hpp>

using mmj::numerics::distribution::Exponential;

TEST(StdExponential, UsesOneValue)
{
    for (std::uint32_t x : {0u, 1u, 0x8000'0000u, 0xffff'ff7fu})
    {
        OneValue bits{x};
        static_cast<void>(std::exponential_distribution<float>{}(bits));
        EXPECT_EQ(bits.draws, 1u) << x;
    }
}

// These round to 1 as float. The library may use the float below 1, or discard them and ask again.
TEST(StdExponential, LastInputsGiveTheLargestOutput)
{
    for (std::uint32_t x : {0xffff'ff80u, 0xffff'ffffu})
        EXPECT_EQ(std_exponential(x), std_exponential(0xffff'ff00u)) << x;
}

TEST(StdExponential, SameFunctionAsExponential)
{
    // Away from both ends, where the standard library's version loses precision.
    for (std::uint32_t i = 1; i < 16; ++i)
    {
        const std::uint32_t x = i << 28;
        EXPECT_NEAR(std_exponential(x), Exponential::reference(x), 1e-6f) << x;
    }
}
