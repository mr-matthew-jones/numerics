// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <mmj/numerics/conversion/fixed_point.hpp>
#include "../support/round_cast_reference.hpp"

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

    EXPECT_EQ((fixed_point_cast<Float, FixedRange::Unit>(min)), +0.0f);
    EXPECT_EQ((fixed_point_cast<Float, FixedRange::Unit>(mid_)), FloatBefore(+0.5f));
    EXPECT_EQ((fixed_point_cast<Float, FixedRange::Unit>(mid)), +0.5f);
    EXPECT_EQ((fixed_point_cast<Float, FixedRange::Unit>(max)), FloatBefore(+1.0f));

    EXPECT_EQ((fixed_point_cast<Float, FixedRange::Full>(min)), -1.0f);
    EXPECT_LT((fixed_point_cast<Float, FixedRange::Full>(mid_)),-0.0f);
    EXPECT_EQ((fixed_point_cast<Float, FixedRange::Full>(mid)), +0.0f);
    EXPECT_EQ((fixed_point_cast<Float, FixedRange::Full>(max)), FloatBefore(+1.0f));

    EXPECT_EQ((fixed_point_cast<Float, FixedRange::Half>(min)), -0.5f);
    EXPECT_LT((fixed_point_cast<Float, FixedRange::Half>(mid_)),-0.0f);
    EXPECT_EQ((fixed_point_cast<Float, FixedRange::Half>(mid)), +0.0f);
    EXPECT_EQ((fixed_point_cast<Float, FixedRange::Half>(max)), FloatBefore(+0.5f));

    EXPECT_EQ((fixed_point_cast<Float, FixedRange::Split>(min)),+0.0f);
    EXPECT_EQ((fixed_point_cast<Float, FixedRange::Split>(mid_)), FloatBefore(+0.5f));
    EXPECT_EQ((fixed_point_cast<Float, FixedRange::Split>(mid)), -0.5f);
    EXPECT_LT((fixed_point_cast<Float, FixedRange::Split>(max)), -0.0f);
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

// ---- every range with every rounding direction ----

namespace {

// Every value within 64 of a multiple of 1/8, where the ranges start, end and cross zero, and random
// values of every length.
template<typename Fixed>
std::vector<Fixed> FixedInputs()
{
    constexpr int bits = std::numeric_limits<Fixed>::digits;
    std::vector<Fixed> inputs;
    for (int eighth = 0; eighth < 8; ++eighth)
        for (int offset = -64; offset <= 64; ++offset)
            inputs.push_back((Fixed(eighth) << (bits - 3)) + Fixed(offset));

    std::mt19937_64 rng(1);
    for (int length = 1; length <= bits; ++length)
        for (int i = 0; i < 2000; ++i)
        {
            const Fixed x = Fixed(rng()) >> (bits - length);
            inputs.push_back(x);
            inputs.push_back(~x);
        }
    return inputs;
}

// The definition of each range, in long double, where every step is exact.
template<FixedRange Range, typename Fixed>
long double ExactValue(Fixed x)
{
    const long double f = std::ldexp(static_cast<long double>(x), -std::numeric_limits<Fixed>::digits);
    switch (Range)
    {
    case FixedRange::Unit: return f;
    case FixedRange::Full: return 2 * f - 1;
    case FixedRange::Half: return f - 0.5L;
    case FixedRange::Split: return f < 0.5L ? f : f - 1;
    }
    return f;
}

template<typename Float, RoundDirection Rounding>
Float RoundExact(long double exact)
{
    constexpr long double infinity = std::numeric_limits<long double>::infinity();
    const bool down = Rounding == RoundDirection::Down || (Rounding == RoundDirection::Truncate && exact >= 0);
    const Float nearest = static_cast<Float>(exact);
    if (Rounding == RoundDirection::Nearest)
        return nearest;
    if (down)
        return round_step_ref<Float>(nearest, exact, -infinity, [](Float a, long double e) { return a <= e; });
    return round_step_ref<Float>(nearest, exact, infinity, [](Float a, long double e) { return a >= e; });
}

template<typename Float, typename Fixed, FixedRange Range, RoundDirection Rounding>
void CheckCombination()
{
    SCOPED_TRACE(::testing::Message() << "range " << int(Range) << ", rounding " << int(Rounding));

    // The largest input for the range: just below the midpoint for Split, else the largest integer.
    constexpr Fixed max = std::numeric_limits<Fixed>::max();
    constexpr Fixed last = Range == FixedRange::Split ? max / 2 : max;
    constexpr Float end = Range == FixedRange::Unit || Range == FixedRange::Full ? Float(1) : Float(0.5);
    constexpr bool open = Rounding == RoundDirection::Down || Rounding == RoundDirection::Truncate;
    EXPECT_EQ((fixed_point_cast<Float, Range, Rounding>(last)), open ? FloatBefore(end) : end);

    if constexpr (std::numeric_limits<long double>::digits >= std::numeric_limits<Fixed>::digits)
    {
        for (Fixed x : FixedInputs<Fixed>())
            ASSERT_EQ((fixed_point_cast<Float, Range, Rounding>(x)), (RoundExact<Float, Rounding>(ExactValue<Range>(x))))
                << "input " << x;
    }
}

template<typename Float, typename Fixed, FixedRange Range>
void CheckRoundings()
{
    CheckCombination<Float, Fixed, Range, RoundDirection::Down>();
    CheckCombination<Float, Fixed, Range, RoundDirection::Nearest>();
    CheckCombination<Float, Fixed, Range, RoundDirection::Truncate>();
    CheckCombination<Float, Fixed, Range, RoundDirection::Up>();
}

template<typename Float, typename Fixed>
void CheckCombinations()
{
    CheckRoundings<Float, Fixed, FixedRange::Unit>();
    CheckRoundings<Float, Fixed, FixedRange::Full>();
    CheckRoundings<Float, Fixed, FixedRange::Half>();
    CheckRoundings<Float, Fixed, FixedRange::Split>();
}

} // namespace

TEST(FixedPoint, EveryRangeAndRounding32ToFloat) { CheckCombinations<float, std::uint32_t>(); }
TEST(FixedPoint, EveryRangeAndRounding64ToFloat) { CheckCombinations<float, std::uint64_t>(); }
TEST(FixedPoint, EveryRangeAndRounding64ToDouble) { CheckCombinations<double, std::uint64_t>(); }
