// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>
#include <cmath>

#include "../support/accuracy_analysis.hpp"
#include <mmj/numerics/conversion/round_cast.hpp>
#include <mmj/numerics/conversion/fixed_point.hpp>
#include <mmj/numerics/distribution/normal.hpp>

using namespace mmj::numerics;

TEST(NormalPolar, Standard)
{
    uint32_t rangeStart = 0xf000'0001;
    uint32_t rangeEnd = 0xffff'ffff;

    analyse_parallel("Normal Polar Standard", distribution::NormalPolar::standard, distribution::NormalPolar::reference, rangeStart, rangeEnd);
}

TEST(NormalPolar, Accurate)
{
    uint32_t rangeStart = 0x0000'0001;
    uint32_t rangeEnd = 0xffff'ffff;

    auto result = analyse_parallel("Normal Polar Accurate", distribution::NormalPolar::accurate, distribution::NormalPolar::reference, rangeStart, rangeEnd);
    EXPECT_LE(result.ulp_err.max, 2.0);
    EXPECT_TRUE(result.finite);
}

TEST(NormalPolarModified, Standard)
{
    uint32_t rangeStart = 0x0000'0001;
    uint32_t rangeEnd = 0x7fff'ffff;

    analyse_parallel("Normal Polar Modified Standard", distribution::NormalPolarModified::standard, distribution::NormalPolarModified::reference, rangeStart, rangeEnd);
}

TEST(NormalPolarModified, Accurate)
{
    uint32_t rangeStart = 0x0000'0001;
    uint32_t rangeEnd = 0xffff'ffff;

    auto result = analyse_parallel("Normal Polar Modified Accurate", distribution::NormalPolarModified::accurate, distribution::NormalPolarModified::reference, rangeStart, rangeEnd);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}
