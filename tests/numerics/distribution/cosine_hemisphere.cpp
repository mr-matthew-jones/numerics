#include <gtest/gtest.h>
#include <cmath>

#include "../support/accuracy_analysis.hpp"
#include "numerics/round_cast.hpp"
#include "numerics/fixed_point.hpp"
#include "numerics/distribution/cosine_hemisphere.hpp"

using namespace mmj::numerics;


TEST(CosineHemisphere, Standard)
{
    analyse_parallel("Cosine Hemisphere Standard", CosineHemisphere::standard, CosineHemisphere::reference);
}

TEST(CosineHemisphere, Improved)
{
    analyse_parallel("Cosine Hemisphere Improved", CosineHemisphere::improved, CosineHemisphere::reference);
}

TEST(CosineHemisphere, Accurate)
{
    auto result = analyse_parallel("Cosine Hemisphere Accurate", CosineHemisphere::accurate, CosineHemisphere::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}
