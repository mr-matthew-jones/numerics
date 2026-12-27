// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>

#include "../support/accuracy_analysis.hpp"
#include <mmj/numerics/distribution/normal_inverse_cdf.hpp>

using namespace mmj::numerics;

namespace {

// NormalInverseCdf::quantile<float> under the name that sweep() looks for.
struct NormalInverseCdfFloat
{
    static float accurate(uint32_t x) { return distribution::NormalInverseCdf::quantile<float>(x); }
    static float reference(uint32_t x) { return distribution::NormalInverseCdf::reference(x); }
};

} // namespace

TEST(NormalInverseCdf, Standard)
{
    sweep<distribution::NormalInverseCdf, distribution::Accuracy::Standard>("Normal Inverse CDF Standard");
}

TEST(NormalInverseCdf, Accurate)
{
    auto result = sweep<distribution::NormalInverseCdf, distribution::Accuracy::Accurate>("Normal Inverse CDF Accurate");
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

TEST(NormalInverseCdf, AccurateInFloat)
{
    auto result = sweep<NormalInverseCdfFloat, distribution::Accuracy::Accurate>("Normal Inverse CDF Accurate (Float)");
    EXPECT_LE(result.ulp_err.max, 6.0);
    EXPECT_TRUE(result.finite);
}
