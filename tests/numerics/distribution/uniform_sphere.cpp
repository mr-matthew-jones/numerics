#include <gtest/gtest.h>
#include <cmath>

#include "../support/accuracy_analysis.hpp"
#include "numerics/conversion/round_cast.hpp"
#include "numerics/conversion/fixed_point.hpp"
#include "numerics/distribution/uniform_sphere.hpp"

using namespace mmj::numerics;


TEST(UniformSphere, Standard)
{
    uint32_t rangeStart = 0x0000'0000;
    uint32_t rangeEnd = 0xffff'ffff;


    analyse_parallel("Uniform Sphere Standard", distribution::uniform_sphere::standard, distribution::uniform_sphere::reference, rangeStart, rangeEnd);
}

TEST(UniformSphere, Improved)
{
    auto result = analyse_parallel("Uniform Sphere Improved", distribution::uniform_sphere::improved, distribution::uniform_sphere::reference);

    EXPECT_GT(result.quality, 75.0);
    EXPECT_GT(result.exactness, 70.0);
    EXPECT_LE(result.loss, 7.5);
    EXPECT_LE(result.ulp_err.mean, 0.3);
    EXPECT_LE(result.ulp_err.rms, 0.6);
    EXPECT_LE(result.ulp_err.max, 2.0);
}

TEST(UniformSphere, Accurate)
{
    uint32_t rangeStart = 0x0000'0000;
    uint32_t rangeEnd = 0xffff'ffff;

    auto result = analyse_parallel("Uniform Sphere Accurate", distribution::uniform_sphere::accurate, distribution::uniform_sphere::reference, rangeStart, rangeEnd);
    EXPECT_LE(result.ulp_err.max, 2.0);
    EXPECT_TRUE(result.finite);
}
