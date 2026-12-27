// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>
#include <cmath>

#include "../support/accuracy_analysis.hpp"
#include <mmj/numerics/conversion/round_cast.hpp>
#include <mmj/numerics/conversion/fixed_point.hpp>
#include <mmj/numerics/distribution/normal_polar.hpp>

using namespace mmj::numerics;

TEST(NormalPolarClassical, Standard)
{
    uint32_t rangeStart = 0x0000'0001;
    uint32_t rangeEnd = 0xffff'ffff;

    sweep<distribution::NormalPolarClassical, distribution::Accuracy::Standard>("Normal Polar Classical Standard", rangeStart, rangeEnd);
}

TEST(NormalPolarClassical, Accurate)
{
    uint32_t rangeStart = 0x0000'0001;
    uint32_t rangeEnd = 0xffff'ffff;

    auto result = sweep<distribution::NormalPolarClassical, distribution::Accuracy::Accurate>("Normal Polar Classical Accurate", rangeStart, rangeEnd);
    EXPECT_LE(result.ulp_err.max, 2.0);
    EXPECT_TRUE(result.finite);
}

TEST(NormalPolarModified, Standard)
{
    uint32_t rangeStart = 0x0000'0001;
    uint32_t rangeEnd = 0xffff'ffff;

    sweep<distribution::NormalPolarModified, distribution::Accuracy::Standard>("Normal Polar Modified Standard", rangeStart, rangeEnd);
}

TEST(NormalPolarModified, Accurate)
{
    uint32_t rangeStart = 0x0000'0001;
    uint32_t rangeEnd = 0xffff'ffff;

    auto result = sweep<distribution::NormalPolarModified, distribution::Accuracy::Accurate>("Normal Polar Modified Accurate", rangeStart, rangeEnd);
    EXPECT_LE(result.ulp_err.max, 2.0);
    EXPECT_TRUE(result.finite);
}
