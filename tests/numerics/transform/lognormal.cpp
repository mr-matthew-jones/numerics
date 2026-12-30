// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>

#include "../support/accuracy_analysis.hpp"
#include <mmj/numerics/transform/lognormal.hpp>

using namespace mmj::numerics;

TEST(Lognormal, Standard)
{
    sweep<transform::Lognormal, transform::Accuracy::Standard>("Lognormal Standard");
}

TEST(Lognormal, Improved)
{
    auto result = sweep<transform::Lognormal, transform::Accuracy::Improved>("Lognormal Improved");
    EXPECT_LE(result.ulp_err.max, 23.0);
    EXPECT_LE(result.ulp_err.mean, 0.6);
    EXPECT_TRUE(result.finite);
}

TEST(Lognormal, Accurate)
{
    auto result = sweep<transform::Lognormal, transform::Accuracy::Accurate>("Lognormal Accurate");
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_GT(result.exactness, 95.0);
    EXPECT_TRUE(result.finite);
}
