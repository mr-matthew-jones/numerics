#include <gtest/gtest.h>
#include <cmath>

#include "../support/accuracy_analysis.hpp"
#include "numerics/conversion/round_cast.hpp"
#include "numerics/conversion/fixed_point.hpp"
#include "numerics/distribution/uniform_hemisphere.hpp"

using namespace mmj::numerics;

TEST(UniformHemisphere, Standard)
{
    analyse_parallel("Uniform Hemisphere Standard", distribution::uniform_hemisphere::standard, distribution::uniform_hemisphere::reference);
}

TEST(UniformHemisphere, Improved)
{
    analyse_parallel("Uniform Hemisphere Improved", distribution::uniform_hemisphere::improved, distribution::uniform_hemisphere::reference);
}

TEST(UniformHemisphere, Accurate)
{
    auto result = analyse_parallel("Uniform Hemisphere Accurate", distribution::uniform_hemisphere::accurate, distribution::uniform_hemisphere::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

TEST(UniformHemisphereFloat, Standard)
{
    analyse_parallel_float("Uniform Hemisphere Standard (Float Input)", distribution::uniform_hemisphere_float::standard, distribution::uniform_hemisphere_float::reference);
}

TEST(UniformHemisphereFloat, Accurate)
{
    auto result = analyse_parallel_float("Uniform Hemisphere Accurate (Float Input)", distribution::uniform_hemisphere_float::accurate, distribution::uniform_hemisphere_float::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

TEST(UniformHemisphereReverseFloat, Standard)
{
    analyse_parallel_float("Reverse Circle Standard Float Input", distribution::uniform_hemisphere_reverse_float::standard, distribution::uniform_hemisphere_reverse_float::reference);
}

TEST(UniformHemisphereReverseFloat, Accurate)
{
    auto result = analyse_parallel_float("Reverse Circle Accurate Float Input", distribution::uniform_hemisphere_reverse_float::accurate, distribution::uniform_hemisphere_reverse_float::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

