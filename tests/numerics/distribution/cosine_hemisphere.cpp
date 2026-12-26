// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>
#include <cmath>

#include "../support/accuracy_analysis.hpp"
#include <mmj/numerics/conversion/round_cast.hpp>
#include <mmj/numerics/conversion/fixed_point.hpp>
#include <mmj/numerics/distribution/cosine_hemisphere.hpp>

using namespace mmj::numerics;


TEST(CosineHemisphere, Standard)
{
    sweep<distribution::CosineHemisphere, distribution::Accuracy::Standard>("Cosine Hemisphere Standard");
}

TEST(CosineHemisphere, Improved)
{
    sweep<distribution::CosineHemisphere, distribution::Accuracy::Improved>("Cosine Hemisphere Improved");
}

TEST(CosineHemisphere, Accurate)
{
    auto result = sweep<distribution::CosineHemisphere, distribution::Accuracy::Accurate>("Cosine Hemisphere Accurate");
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}
