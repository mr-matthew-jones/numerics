// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>
#include <cmath>

#include "../support/accuracy_analysis.hpp"
#include <mmj/numerics/conversion/round_cast.hpp>
#include <mmj/numerics/conversion/fixed_point.hpp>
#include <mmj/numerics/distribution/normal_polar_scale.hpp>

using namespace mmj::numerics;

TEST(NormalPolarScaleClassical, Standard)
{
    uint32_t rangeStart = 0x0000'0001;
    uint32_t rangeEnd = 0xffff'ffff;

    sweep<distribution::NormalPolarScaleClassical, distribution::Accuracy::Standard>("Normal Polar Scale Classical Standard", rangeStart, rangeEnd);
}

TEST(NormalPolarScaleClassical, Accurate)
{
    uint32_t rangeStart = 0x0000'0001;
    uint32_t rangeEnd = 0xffff'ffff;

    auto result = sweep<distribution::NormalPolarScaleClassical, distribution::Accuracy::Accurate>("Normal Polar Scale Classical Accurate", rangeStart, rangeEnd);
    EXPECT_LE(result.ulp_err.max, 2.0);
    EXPECT_TRUE(result.finite);
}

TEST(NormalPolarScaleModified, Standard)
{
    uint32_t rangeStart = 0x0000'0001;
    uint32_t rangeEnd = 0xffff'ffff;

    sweep<distribution::NormalPolarScaleModified, distribution::Accuracy::Standard>("Normal Polar Scale Modified Standard", rangeStart, rangeEnd);
}

TEST(NormalPolarScaleModified, Accurate)
{
    uint32_t rangeStart = 0x0000'0001;
    uint32_t rangeEnd = 0xffff'ffff;

    auto result = sweep<distribution::NormalPolarScaleModified, distribution::Accuracy::Accurate>("Normal Polar Scale Modified Accurate", rangeStart, rangeEnd);
    EXPECT_LE(result.ulp_err.max, 2.0);
    EXPECT_TRUE(result.finite);
}
