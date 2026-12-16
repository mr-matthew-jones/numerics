#include <gtest/gtest.h>
#include <cmath>

#include "../../include/convert.hh"

#include "../../benchmark.hpp"
#include "../../include/round_cast.hpp"
#include "../../include/fixed_point.hpp"
#include "../../include/distribution/uniform_hemisphere.hpp"

using namespace mmj;

TEST(UniformHemisphere, Standard)
{
    analyse_parallel("Uniform Hemisphere Standard", UniformHemisphere::standard, UniformHemisphere::reference);
}

TEST(UniformHemisphere, Improved)
{
    analyse_parallel("Uniform Hemisphere Improved", UniformHemisphere::improved, UniformHemisphere::reference);
}

TEST(UniformHemisphere, Accurate)
{
    auto result = analyse_parallel("Uniform Hemisphere Accurate", UniformHemisphere::accurate, UniformHemisphere::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

TEST(UniformHemisphereFloat, Standard)
{
    analyse_parallel_float("Uniform Hemisphere Standard (Float Input)", UniformHemisphereFloat::standard, UniformHemisphereFloat::reference);
}

TEST(UniformHemisphereFloat, Accurate)
{
    auto result = analyse_parallel_float("Uniform Hemisphere Accurate (Float Input)", UniformHemisphereFloat::accurate, UniformHemisphereFloat::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

TEST(UniformHemisphereReverseFloat, Standard)
{
    analyse_parallel_float("Reverse Circle Standard Float Input", UniformHemisphereReverseFloat::standard, UniformHemisphereReverseFloat::reference);
}

TEST(UniformHemisphereReverseFloat, Accurate)
{
    auto result = analyse_parallel_float("Reverse Circle Accurate Float Input", UniformHemisphereReverseFloat::accurate, UniformHemisphereReverseFloat::reference);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}

