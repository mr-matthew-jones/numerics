#include <gtest/gtest.h>
#include <cmath>

#include "../../include/convert.hh"

#include "../../benchmark.hpp"
#include "../../include/round_cast.hpp"
#include "../../include/fixed_point.hpp"
#include "../../include/distribution/uniform_sphere.hpp"

using namespace mmj;


TEST(UniformSphere, Standard)
{
    uint32_t rangeStart = 0x0000'0000;
    uint32_t rangeEnd = 0xffff'ffff;


    analyse_parallel("Uniform Sphere Standard", UniformSphere::standard, UniformSphere::reference, rangeStart, rangeEnd);
}

TEST(UniformSphere, Improved)
{
    auto result = analyse_parallel("Uniform Sphere Improved", UniformSphere::improved, UniformSphere::reference);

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

    auto result = analyse_parallel("Uniform Sphere Accurate", UniformSphere::accurate, UniformSphere::reference, rangeStart, rangeEnd);
    EXPECT_LE(result.ulp_err.max, 2.0);
    EXPECT_TRUE(result.finite);
}
