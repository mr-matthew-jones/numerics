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

TEST(UniformHemisphereF, Standard)
{
    sweep<distribution::UniformHemisphereF, distribution::Accuracy::Standard>("Uniform Hemisphere Standard (Float Input)");
}

TEST(UniformHemisphereF, Accurate)
{
    auto result = sweep<distribution::UniformHemisphereF, distribution::Accuracy::Accurate>("Uniform Hemisphere Accurate (Float Input)");
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

// The sweeps above try inputs that a sampler produces. These two also cover tiny inputs.
TEST(UniformHemisphereF, AccurateEveryFloat)
{
    using D = distribution::UniformHemisphereF;
    auto result = analyse_parallel_float("Uniform Hemisphere Accurate (Every Float)", D::accurate, D::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

TEST(UniformHemisphereComplementF, AccurateEveryFloat)
{
    using D = distribution::UniformHemisphereComplementF;
    auto result = analyse_parallel_float("Uniform Hemisphere Complement Accurate (Every Float)", D::accurate, D::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

TEST(UniformHemisphereComplementF, Standard)
{
    sweep<distribution::UniformHemisphereComplementF, distribution::Accuracy::Standard>("Uniform Hemisphere Complement Standard (Float Input)");
}

TEST(UniformHemisphereComplementF, Accurate)
{
    auto result = sweep<distribution::UniformHemisphereComplementF, distribution::Accuracy::Accurate>("Uniform Hemisphere Complement Accurate (Float Input)");
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

