#include <gtest/gtest.h>
#include <cmath>

#include "../support/accuracy_analysis.hpp"
#include "numerics/conversion/round_cast.hpp"
#include "numerics/conversion/fixed_point.hpp"
#include "numerics/distribution/cosine_hemisphere.hpp"

using namespace mmj::numerics;


TEST(CosineHemisphere, Standard)
{
    analyse_parallel("Cosine Hemisphere Standard", distribution::cosine_hemisphere::standard, distribution::cosine_hemisphere::reference);
}

TEST(CosineHemisphere, Improved)
{
    analyse_parallel("Cosine Hemisphere Improved", distribution::cosine_hemisphere::improved, distribution::cosine_hemisphere::reference);
}

TEST(CosineHemisphere, Accurate)
{
    auto result = analyse_parallel("Cosine Hemisphere Accurate", distribution::cosine_hemisphere::accurate, distribution::cosine_hemisphere::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}
