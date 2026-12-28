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
    sweep<distribution::UniformHemisphere, distribution::Accuracy::Standard>("Uniform Hemisphere Standard");
}

TEST(UniformHemisphere, Improved)
{
    sweep<distribution::UniformHemisphere, distribution::Accuracy::Improved>("Uniform Hemisphere Improved");
}

TEST(UniformHemisphere, Accurate)
{
    auto result = sweep<distribution::UniformHemisphere, distribution::Accuracy::Accurate>("Uniform Hemisphere Accurate");
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

TEST(UniformHemisphereFloat, Standard)
{
    sweep<distribution::UniformHemisphereFloat, distribution::Accuracy::Standard>("Uniform Hemisphere Standard (Float Input)");
}

TEST(UniformHemisphereFloat, Accurate)
{
    auto result = sweep<distribution::UniformHemisphereFloat, distribution::Accuracy::Accurate>("Uniform Hemisphere Accurate (Float Input)");
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

// The sweeps above try inputs that a sampler produces. These two also cover tiny inputs.
TEST(UniformHemisphereFloat, AccurateEveryFloat)
{
    using D = distribution::UniformHemisphereFloat;
    auto result = analyse_parallel_float("Uniform Hemisphere Accurate (Every Float)", D::accurate, D::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

TEST(UniformHemisphereReverseFloat, AccurateEveryFloat)
{
    using D = distribution::UniformHemisphereReverseFloat;
    auto result = analyse_parallel_float("Reverse Circle Accurate (Every Float)", D::accurate, D::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

TEST(UniformHemisphereReverseFloat, Standard)
{
    sweep<distribution::UniformHemisphereReverseFloat, distribution::Accuracy::Standard>("Reverse Circle Standard Float Input");
}

TEST(UniformHemisphereReverseFloat, Accurate)
{
    auto result = sweep<distribution::UniformHemisphereReverseFloat, distribution::Accuracy::Accurate>("Reverse Circle Accurate Float Input");
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

