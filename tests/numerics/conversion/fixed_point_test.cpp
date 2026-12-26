#include <gtest/gtest.h>
#include <cmath>

#include "numerics/conversion/fixed_point.hpp"

using namespace mmj::numerics;

template<typename Float>
Float FloatAfter(Float x)
{
    return std::nextafter(x, +std::numeric_limits<Float>::max());
}

template<typename Float>
Float FloatBefore(Float x)
{
    return std::nextafter(x, -std::numeric_limits<Float>::max());
}

template<typename Float, typename Fixed>
void CheckRange()
{
    auto min = std::numeric_limits<Fixed>::min();
    auto max = std::numeric_limits<Fixed>::max();
    auto mid = min + (max - min) / 2 + 1;
    auto mid_ = mid - 1;

    EXPECT_EQ((fixed_point_cast<Float, fixed_range::unit>(min)), +0.0f);
    EXPECT_EQ((fixed_point_cast<Float, fixed_range::unit>(mid_)), FloatBefore(+0.5f));
    EXPECT_EQ((fixed_point_cast<Float, fixed_range::unit>(mid)), +0.5f);
    EXPECT_EQ((fixed_point_cast<Float, fixed_range::unit>(max)), FloatBefore(+1.0f));

    EXPECT_EQ((fixed_point_cast<Float, fixed_range::full>(min)), -1.0f);
    EXPECT_LT((fixed_point_cast<Float, fixed_range::full>(mid_)),-0.0f);
    EXPECT_EQ((fixed_point_cast<Float, fixed_range::full>(mid)), +0.0f);
    EXPECT_EQ((fixed_point_cast<Float, fixed_range::full>(max)), FloatBefore(+1.0f));

    EXPECT_EQ((fixed_point_cast<Float, fixed_range::half>(min)), -0.5f);
    EXPECT_LT((fixed_point_cast<Float, fixed_range::half>(mid_)),-0.0f);
    EXPECT_EQ((fixed_point_cast<Float, fixed_range::half>(mid)), +0.0f);
    EXPECT_EQ((fixed_point_cast<Float, fixed_range::half>(max)), FloatBefore(+0.5f));

    EXPECT_EQ((fixed_point_cast<Float, fixed_range::split>(min)),+0.0f);
    EXPECT_EQ((fixed_point_cast<Float, fixed_range::split>(mid_)), FloatBefore(+0.5f));
    EXPECT_EQ((fixed_point_cast<Float, fixed_range::split>(mid)), -0.5f);
    EXPECT_LT((fixed_point_cast<Float, fixed_range::split>(max)), -0.0f);
}

TEST(FixedPoint, Range32)
{
    CheckRange<float, uint32_t>();
}

TEST(FixedPoint, Range8)
{
    //CheckRange<float, uint8_t>();
}

TEST(FixedPoint, Range16)
{
    //  CheckRange<float, uint16_t>();
}

TEST(FixedPoint, Limits)
{
    EXPECT_EQ(fixed_point_cast<float>(0x00000000u), 0.0f);
    EXPECT_LT(fixed_point_cast<float>(0x7fffffffu), 0.5f);
    EXPECT_EQ(fixed_point_cast<float>(0x80000000u), 0.5f);
    EXPECT_LT(fixed_point_cast<float>(0xffffffffu), 1.0f);
}

TEST(FixedPoint, Range)
{
}
