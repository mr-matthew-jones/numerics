// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>

#include "../support/accuracy_analysis.hpp"
#include <mmj/numerics/distribution/normal.hpp>

using namespace mmj::numerics;

TEST(Normal, Standard)
{
    sweep<distribution::Normal, distribution::Accuracy::Standard>("Normal Standard");
}

TEST(Normal, Improved)
{
    auto result = sweep<distribution::Normal, distribution::Accuracy::Improved>("Normal Improved");
    EXPECT_LE(result.ulp_err.max, 6.0);
    EXPECT_TRUE(result.finite);
}

TEST(Normal, Accurate)
{
    auto result = sweep<distribution::Normal, distribution::Accuracy::Accurate>("Normal Accurate");
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

// x / 2^32 rounds to 0 only for x = 0, and to 1 for the last 128 inputs. The result is infinite there, as it should be, so
// these two leave them out.
TEST(NormalF, Standard)
{
    auto result = sweep<distribution::NormalF, distribution::Accuracy::Standard>("Normal Standard (Float Input)", 1, 0xffff'ff7fu);
    EXPECT_LE(result.ulp_err.max, 6.0);
    EXPECT_TRUE(result.finite);
}

TEST(NormalF, Accurate)
{
    auto result = sweep<distribution::NormalF, distribution::Accuracy::Accurate>("Normal Accurate (Float Input)", 1, 0xffff'ff7fu);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

// The sweeps above try inputs that a sampler produces. These two also cover tiny inputs, down to 2^-149, and the far
// tail of AS 241 that they need. The last input is 1, so there is one infinity.
TEST(NormalF, StandardEveryFloat)
{
    using D = distribution::NormalF;
    auto result = analyse_parallel_float("Normal Standard (Every Float)", D::standard, D::reference);
    EXPECT_LE(result.ulp_err.max, 7.0);
    EXPECT_EQ(result.infinity, 1u);
    EXPECT_EQ(result.nan, 0u);
}

TEST(NormalF, AccurateEveryFloat)
{
    using D = distribution::NormalF;
    auto result = analyse_parallel_float("Normal Accurate (Every Float)", D::accurate, D::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_EQ(result.infinity, 1u);
    EXPECT_EQ(result.nan, 0u);
}
