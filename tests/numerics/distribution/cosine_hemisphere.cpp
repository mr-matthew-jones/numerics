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
    analyse_parallel("Cosine Hemisphere Standard", distribution::CosineHemisphere::standard, distribution::CosineHemisphere::reference);
}

TEST(CosineHemisphere, Improved)
{
    analyse_parallel("Cosine Hemisphere Improved", distribution::CosineHemisphere::improved, distribution::CosineHemisphere::reference);
}

TEST(CosineHemisphere, Accurate)
{
    auto result = analyse_parallel("Cosine Hemisphere Accurate", distribution::CosineHemisphere::accurate, distribution::CosineHemisphere::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}
