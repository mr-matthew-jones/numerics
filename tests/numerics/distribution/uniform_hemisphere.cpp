// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>
#include <cmath>

#include "../support/accuracy_analysis.hpp"
#include <mmj/numerics/conversion/round_cast.hpp>
#include <mmj/numerics/conversion/fixed_point.hpp>
#include <mmj/numerics/distribution/uniform_hemisphere.hpp>

using namespace mmj::numerics;

TEST(UniformHemisphere, Standard)
{
    analyse_parallel("Uniform Hemisphere Standard", distribution::UniformHemisphere::standard, distribution::UniformHemisphere::reference);
}

TEST(UniformHemisphere, Improved)
{
    analyse_parallel("Uniform Hemisphere Improved", distribution::UniformHemisphere::improved, distribution::UniformHemisphere::reference);
}

TEST(UniformHemisphere, Accurate)
{
    auto result = analyse_parallel("Uniform Hemisphere Accurate", distribution::UniformHemisphere::accurate, distribution::UniformHemisphere::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

TEST(UniformHemisphereFloat, Standard)
{
    analyse_parallel_float("Uniform Hemisphere Standard (Float Input)", distribution::UniformHemisphereFloat::standard, distribution::UniformHemisphereFloat::reference);
}

TEST(UniformHemisphereFloat, Accurate)
{
    auto result = analyse_parallel_float("Uniform Hemisphere Accurate (Float Input)", distribution::UniformHemisphereFloat::accurate, distribution::UniformHemisphereFloat::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

TEST(UniformHemisphereReverseFloat, Standard)
{
    analyse_parallel_float("Reverse Circle Standard Float Input", distribution::UniformHemisphereReverseFloat::standard, distribution::UniformHemisphereReverseFloat::reference);
}

TEST(UniformHemisphereReverseFloat, Accurate)
{
    auto result = analyse_parallel_float("Reverse Circle Accurate Float Input", distribution::UniformHemisphereReverseFloat::accurate, distribution::UniformHemisphereReverseFloat::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

