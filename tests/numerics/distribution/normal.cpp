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
