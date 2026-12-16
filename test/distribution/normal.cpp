#include <gtest/gtest.h>
#include <cmath>

#include "../../include/convert.hh"

#include "../../benchmark.hpp"
#include "../../include/round_cast.hpp"
#include "../../include/fixed_point.hpp"
#include "../../include/distribution/normal.hpp"

using namespace mmj;

TEST(NormalPolar, Standard)
{
    uint32_t rangeStart = 0xf000'0001;
    uint32_t rangeEnd = 0xffff'ffff;

    analyse_parallel("Normal Polar Standard", NormalPolar::standard, NormalPolar::reference, rangeStart, rangeEnd);
}

TEST(NormalPolar, Accurate)
{
    uint32_t rangeStart = 0x0000'0001;
    uint32_t rangeEnd = 0xffff'ffff;

    auto result = analyse_parallel("Normal Polar Accurate", NormalPolar::accurate, NormalPolar::reference, rangeStart, rangeEnd);
    EXPECT_LE(result.ulp_err.max, 2.0);
    EXPECT_TRUE(result.finite);
}

TEST(NormalPolarModified, Standard)
{
    uint32_t rangeStart = 0x0000'0001;
    uint32_t rangeEnd = 0x7fff'ffff;

    analyse_parallel("Normal Polar Modified Standard", NormalPolarModified::standard, NormalPolarModified::reference, rangeStart, rangeEnd);
}

TEST(NormalPolarModified, Accurate)
{
    uint32_t rangeStart = 0x0000'0001;
    uint32_t rangeEnd = 0xffff'ffff;

    auto result = analyse_parallel("Normal Polar Modified Accurate", NormalPolarModified::accurate, NormalPolarModified::reference, rangeStart, rangeEnd);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}
