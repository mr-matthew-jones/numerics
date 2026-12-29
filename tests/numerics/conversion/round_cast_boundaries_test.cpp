// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>
#include <cmath>

#include <cstdint>
#include <limits>

#include <mmj/numerics/conversion/fixed_point.hpp>
#include <mmj/numerics/conversion/round_cast.hpp>

// Boundary tests for round_cast and fixed_point_cast, ported from the tests
// of the earlier convert.hh API (uint_to_float_*, fixed_to_float_*).

using namespace mmj::numerics;

namespace {

constexpr float oneMinusEpsilon = 0x1.fffffep-1f;

float fixed_to_float_down(uint32_t x) { return fixed_point_cast<float, FixedRange::Unit, RoundDirection::Down>(x); }
float fixed_to_float_up(uint32_t x)   { return fixed_point_cast<float, FixedRange::Unit, RoundDirection::Up>(x); }

} // namespace

// The value as it is in memory. MSVC 19.44 at /O2 turns uint64_t(double(n)) into n, although the double cannot hold every
// n, so without this the test would see the integer from before the conversion instead of the rounded result.
template<typename Float>
Float stored(Float value) {
	const volatile Float memory = value;
	return memory;
}

template<typename Float, typename Int>
void TestRoundDownUp() {
	const Float large = std::numeric_limits<Float>::infinity();

  constexpr unsigned precision = std::numeric_limits<Float>::digits;
	constexpr unsigned bits = sizeof(Float) * 8;

	constexpr unsigned exponentBits = bits - precision;
  constexpr unsigned exponentMax = std::numeric_limits<Float>::max_exponent;

	// For Float32 with 8-bit exponent, prefix ranges [0x80, 0xff]
	// For Float64 with 11-bit exponent, prefix ranges [0x400, 0x7ff]
	constexpr unsigned prefixMin = exponentMax;
	constexpr unsigned prefixMax = exponentMax * 2 - 1;

	for (Int shift = 0; shift < bits; ++shift)
		for (Int hi = prefixMin; hi <= prefixMax; ++hi)
			for (Int page : {0,1,2,0x80,0xfe,0xff,0xffff})
				for (Int lo : {0x00u, 0x01u, prefixMin - 1, prefixMin, prefixMin + 1, prefixMax - 1, prefixMax})
				{
					Int input = (hi << precision) | (page << exponentBits) | lo;
					input >>= shift;

		// Verify that round down output is less or equal to input
		Float lower = stored(round_down<Float>(input));
		uint64_t lowerI = static_cast<uint64_t>(lower);
		EXPECT_LE(lowerI, input) << std::hex << lowerI << " " << input;

		// Verify that round up output is greater or equal to input
		Float upper = stored(round_up<Float>(input));
		uint64_t upperI = static_cast<uint64_t>(upper);
		EXPECT_GE(upperI, input) << std::hex << upperI << " " << input;

		// The round down output should be less-equal to the round up output in
		// both integer and float domains.
		EXPECT_LE(lower, upper);
		EXPECT_LE(lowerI, upperI);

		// Verify that the round down and round up results are either equal,
		// or are neighbouring floats.
		bool equal = lower == upper;
		auto next = std::nexttoward(lower, +large);
		bool neighbour = next == upper;
		EXPECT_TRUE(equal || neighbour);

		// There are two possibilities:
		//
		// 1) The input is exactly representable as a float, therefore
		//    the lower and upper values both equal the input value:
		//    lower = value = upper
		// 2) The input is not exactly representable as a float, therefore
		//    the lower and upper values both differ from the input value:
		//    lower < value < upper

		bool exact = (lowerI == input) && (input == upperI);
		bool inexact = (lowerI < input) && (input < upperI);
		EXPECT_TRUE(exact || inexact);
		EXPECT_FALSE(exact && inexact);
	}
}

TEST(FloatTest, RoundDownUp32)
{
	TestRoundDownUp<float, uint32_t>();
}

TEST(FloatTest, RoundDownUp64)
{
	TestRoundDownUp<double, uint64_t>();
}

TEST(FloatTest, RoundUpOverflow)
{
	constexpr float TwoPower32 = 0x1.0p32;
	EXPECT_LT(round_up<float>(uint32_t(0xffffff00)), TwoPower32);
	EXPECT_EQ(round_up<float>(uint32_t(0xffffff01)), TwoPower32);
	EXPECT_EQ(round_up<float>(uint32_t(0xffffff7f)), TwoPower32);
	EXPECT_EQ(round_up<float>(uint32_t(0xffffff80)), TwoPower32);
	EXPECT_EQ(round_up<float>(uint32_t(0xffffff81)), TwoPower32);
	EXPECT_EQ(round_up<float>(uint32_t(0xffffffff)), TwoPower32);
}

TEST(FloatTest, RoundUpLarge)
{
	constexpr float TwoPower32 = 0x1.0p32;
	EXPECT_LT(round_up<float>(uint32_t(0xfeffff00)), TwoPower32);
	EXPECT_LT(round_up<float>(uint32_t(0xfeffff01)), TwoPower32);
	EXPECT_LT(round_up<float>(uint32_t(0xfeffff7f)), TwoPower32);
	EXPECT_LT(round_up<float>(uint32_t(0xfeffff80)), TwoPower32);
	EXPECT_LT(round_up<float>(uint32_t(0xfeffff81)), TwoPower32);
	EXPECT_LT(round_up<float>(uint32_t(0xfeffffff)), TwoPower32);
}

TEST(FloatTest, OneMinusEpsilon)
{
	EXPECT_EQ(oneMinusEpsilon, std::nextafter(1.0f, 0.0f));
}

TEST(FloatTest, Minimum)
{
	EXPECT_EQ(fixed_to_float_down(0u), 0.0f);
	EXPECT_GT(fixed_to_float_down(1u), 0.0f);
}

TEST(FloatTest, Maximum)
{
	EXPECT_EQ(fixed_to_float_down(UINT32_MAX), oneMinusEpsilon);
	EXPECT_EQ(fixed_to_float_up(UINT32_MAX), 1.0f);
}

TEST(FloatTest, High)
{
	// Exactly 256 input values [0xffffff00, 0xffffffff]
	// correspond to the floatOneMinusEpsilon output value.
	EXPECT_LT(fixed_to_float_down(0xfffffeff), oneMinusEpsilon);
	EXPECT_EQ(fixed_to_float_down(0xffffff00), oneMinusEpsilon);
	EXPECT_EQ(fixed_to_float_down(0xffffff01), oneMinusEpsilon);
	EXPECT_EQ(fixed_to_float_down(0xffffffff), oneMinusEpsilon);

	EXPECT_EQ(fixed_to_float_up(0xfffffeff), oneMinusEpsilon);
	EXPECT_EQ(fixed_to_float_up(0xffffff00), oneMinusEpsilon);
	EXPECT_EQ(fixed_to_float_up(0xffffff01), 1.0f);
	EXPECT_EQ(fixed_to_float_up(0xffffffff), 1.0f);
}

TEST(FloatTest, High64)
{
	constexpr double oneMinusEpsilon64 = 0x1.fffffffffffffp-1;
	auto down = [](uint64_t x) { return fixed_point_cast<double, FixedRange::Unit, RoundDirection::Down>(x); };
	auto up   = [](uint64_t x) { return fixed_point_cast<double, FixedRange::Unit, RoundDirection::Up>(x); };

	EXPECT_LT(down(0xffffffff'fffff7ffull), oneMinusEpsilon64);
	EXPECT_EQ(down(0xffffffff'fffff800ull), oneMinusEpsilon64);
	EXPECT_EQ(down(0xffffffff'fffff801ull), oneMinusEpsilon64);
	EXPECT_EQ(down(0xffffffff'ffffffffull), oneMinusEpsilon64);

	EXPECT_EQ(up(0xffffffff'fffff7ffull), oneMinusEpsilon64);
	EXPECT_EQ(up(0xffffffff'fffff800ull), oneMinusEpsilon64);
	EXPECT_EQ(up(0xffffffff'fffff801ull), 1.0);
	EXPECT_EQ(up(0xffffffff'ffffffffull), 1.0);
}

TEST(FloatTest, Half)
{
	// Exactly 256 input values [0x80000000, 0x800000ff]
	// correspond to the 0.5 output value.
	EXPECT_LT(fixed_to_float_down(0x7fffffffu), 0.5f);
	EXPECT_EQ(fixed_to_float_down(0x80000000u), 0.5f);
	EXPECT_EQ(fixed_to_float_down(0x80000001u), 0.5f);
	EXPECT_EQ(fixed_to_float_down(0x800000ffu), 0.5f);
	EXPECT_GT(fixed_to_float_down(0x80000100u), 0.5f);
}

TEST(FloatTest, Quarter)
{
	// Exactly 128 input values [0x40000000, 0x4000007f]
	// correspond to the 0.25 output value.
	EXPECT_LT(fixed_to_float_down(0x3fffffffu), 0.25f);
	EXPECT_EQ(fixed_to_float_down(0x40000000u), 0.25f);
	EXPECT_EQ(fixed_to_float_down(0x40000001u), 0.25f);
	EXPECT_EQ(fixed_to_float_down(0x4000007fu), 0.25f);
	EXPECT_GT(fixed_to_float_down(0x40000080u), 0.25f);
}

TEST(FloatTest, Reciprocal16)
{
	// Exactly 32 input values [0x10000000, 0x1000001f]
	// correspond to the 1/16 output value.
	EXPECT_LT(fixed_to_float_down(0x0fffffffu), 1.0 / 16.0f);
	EXPECT_EQ(fixed_to_float_down(0x10000000u), 1.0 / 16.0f);
	EXPECT_EQ(fixed_to_float_down(0x10000001u), 1.0 / 16.0f);
	EXPECT_EQ(fixed_to_float_down(0x1000001fu), 1.0 / 16.0f);
	EXPECT_GT(fixed_to_float_down(0x10000020u), 1.0 / 16.0f);
}

TEST(FloatTest, Reciprocal256)
{
	// Exactly 2 input values [0x01000000,0x01000001]
	// corresponds to the 1/256 output value.
	EXPECT_LT(fixed_to_float_down(0x00ffffffu), 1.0 / 256.0f);
	EXPECT_EQ(fixed_to_float_down(0x01000000u), 1.0 / 256.0f);
	EXPECT_EQ(fixed_to_float_down(0x01000001u), 1.0 / 256.0f);
	EXPECT_GT(fixed_to_float_down(0x01000002u), 1.0 / 256.0f);

	// Note: because 0x00ffffff/2^32 is exactly representable as a float
	// this value does not round up to 1/256.
	EXPECT_LT(fixed_to_float_up(0x00ffffffu), 1.0 / 256.0f);
	EXPECT_EQ(fixed_to_float_up(0x01000000u), 1.0 / 256.0f);
	EXPECT_GT(fixed_to_float_up(0x01000001u), 1.0 / 256.0f);
	EXPECT_GT(fixed_to_float_up(0x01000002u), 1.0 / 256.0f);
}

TEST(FloatTest, Reciprocal512)
{
	// Exactly 1 input value [0x00800000]
	// corresponds to the 1/512 output value.
	EXPECT_LT(fixed_to_float_down(0x007fffffu), 1.0 / 512.0f);
	EXPECT_EQ(fixed_to_float_down(0x00800000u), 1.0 / 512.0f);
	EXPECT_GT(fixed_to_float_down(0x00800001u), 1.0 / 512.0f);
}

TEST(FloatTest, UniformDensity)
{
	// Verify that the mapping preserves uniform density in the sense that each interval of the codomain receives a number of inputs proportional to its representational width.
	// Within each octave, the float representations have constant step sizes and each float corresponds to an equal
	// number of input values.
	// This thereby proves that the probability density induced by uniformly random uint32 inputs is uniform across representable float32 outputs.


	// Test
	// 000pppppppp
	for(int zeroes = 24; zeroes >= 0; --zeroes)
	{
		unsigned octave = 31 - zeroes;

		// The expected density is 256 / 2^Z where Z
		// is the leading number of zeroes.
		unsigned densityExpected = (zeroes < 8) ? 256 >> zeroes : 1;

		unsigned densityMax = 0;
		unsigned densityMin = 0xffffffff;
		unsigned offsetMax = 0;
		unsigned inputMin{};
		unsigned inputMax{};

		// Test across entire octave for all 8-bit prefix values
		// for(unsigned prefix = 0x80; prefix <= 0xff; ++prefix)
		for(unsigned prefix : { 0x80, 0x81, 0xc0, 0xfe, 0xff})
		for(unsigned page = 0x00; page <= 0x01; ++page)		{
			auto input = prefix << (octave - 7);
			input += page << (octave - std::min(23u, octave));


			// Exactly 'density' input values from [value, value+density)
			// correspond to the same output value.
			auto output = fixed_to_float_down(input);

			unsigned countAbove = 0;
			unsigned countBelow = 0;

			for(int offset = 0; ; ++offset)
			{
	            if (fixed_to_float_down(input + offset) != output)
					break;

				countAbove++;
			}

			for(int offset = 1; ; ++offset)
			{
	            if (fixed_to_float_down(input - offset) != output)
					break;

				countBelow++;
			}

			unsigned density = countBelow + countAbove;
			densityMin = std::min(densityMin, density);
			densityMax = std::max(densityMax, density);

			if (density == densityMax)
				inputMax = input;

			if (density == densityMin)
				inputMin = input;

			offsetMax = std::max(offsetMax, countBelow);

			// The next input after the local neighbourhood maps
			// to the next output float.
			EXPECT_GT(fixed_to_float_down(input + countAbove), output);

			// The previous input before the local neighbourhood maps
			// to the previous output float.
			EXPECT_LT(fixed_to_float_down(input - countBelow - 1), output);
		}

		// No neighbourhood should have a density lower or higher than
		// the expected density.
		EXPECT_EQ(densityMin, densityExpected) << std::hex << inputMin;
		EXPECT_EQ(densityMax, densityExpected) << std::hex << inputMax;

		// The neighbourhood should not extend below the primary value.
		EXPECT_EQ(offsetMax, 0);
	}
}

TEST(FloatTest, Monotonic)
{
	constexpr auto numberOfSteps = 8;

	float lastValue = 0.0f;

	for(int i = 0; i < numberOfSteps; ++i)
	{
		const std::uint32_t stepInt = UINT32_MAX / numberOfSteps * (i + 1);
		const float stepFloat = round_down<float>(stepInt);

		EXPECT_GT(stepFloat, lastValue);

		lastValue = stepFloat;
	}
}
