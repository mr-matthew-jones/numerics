// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>
#include <cmath>

#include "../support/accuracy_analysis.hpp"
#include <mmj/numerics/conversion/round_cast.hpp>
#include <mmj/numerics/conversion/fixed_point.hpp>
#include <mmj/numerics/distribution/uniform_sphere.hpp>

using namespace mmj::numerics;


TEST(UniformSphere, Standard)
{
    uint32_t rangeStart = 0x0000'0000;
    uint32_t rangeEnd = 0xffff'ffff;


    sweep<distribution::UniformSphere, distribution::Accuracy::Standard>("Uniform Sphere Standard", rangeStart, rangeEnd);
}

TEST(UniformSphere, Improved)
{
    auto result = sweep<distribution::UniformSphere, distribution::Accuracy::Improved>("Uniform Sphere Improved");

    EXPECT_GT(result.quality, 75.0);
    EXPECT_GT(result.exactness, 70.0);
    EXPECT_LE(result.loss, 7.5);
    EXPECT_LE(result.ulp_err.mean, 0.3);
    EXPECT_LE(result.ulp_err.rms, 0.6);
    EXPECT_LE(result.ulp_err.max, 2.0);
}

TEST(UniformSphere, Accurate)
{
    uint32_t rangeStart = 0x0000'0000;
    uint32_t rangeEnd = 0xffff'ffff;

    auto result = sweep<distribution::UniformSphere, distribution::Accuracy::Accurate>("Uniform Sphere Accurate", rangeStart, rangeEnd);
    EXPECT_LE(result.ulp_err.max, 2.0);
    EXPECT_TRUE(result.finite);
}
