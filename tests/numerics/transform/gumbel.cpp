// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>

#include "../support/accuracy_analysis.hpp"
#include <mmj/numerics/transform/gumbel.hpp>

using namespace mmj::numerics;

TEST(Gumbel, Standard)
{
    sweep<transform::Gumbel, transform::Accuracy::Standard>("Gumbel Standard");
}

TEST(Gumbel, Accurate)
{
    auto result = sweep<transform::Gumbel, transform::Accuracy::Accurate>("Gumbel Accurate");
    EXPECT_LE(result.ulp_err.max, 3.0);
    EXPECT_LE(result.ulp_err.mean, 0.6);
    EXPECT_TRUE(result.finite);
}
