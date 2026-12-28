// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>

#include "../support/accuracy_analysis.hpp"
#include <mmj/numerics/distribution/normal.hpp>

using namespace mmj::numerics;

namespace {

// Normal::quantile<float> under the name that sweep() looks for.
struct NormalFloat
{
    static float accurate(uint32_t x) { return distribution::Normal::quantile<float>(x); }
    static float reference(uint32_t x) { return distribution::Normal::reference(x); }
};

} // namespace

TEST(Normal, Standard)
{
    sweep<distribution::Normal, distribution::Accuracy::Standard>("Normal Standard");
}

TEST(Normal, Accurate)
{
    auto result = sweep<distribution::Normal, distribution::Accuracy::Accurate>("Normal Accurate");
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

TEST(Normal, AccurateInFloat)
{
    auto result = sweep<NormalFloat, distribution::Accuracy::Accurate>("Normal Accurate (Float)");
    EXPECT_LE(result.ulp_err.max, 6.0);
    EXPECT_TRUE(result.finite);
}
