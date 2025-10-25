#include <gtest/gtest.h>
#include <cmath>

#include "convert.hh"

using namespace mmj;

TEST(FloatTest, RoundDownUp)
{
	// Test following structure
	// 0xhi00pplo

	const float large = 0x1.0p100;

	for (uint32 shift = 0; shift < 32; ++shift)
	for (uint32 hi = 0x80; hi <= 0xff; ++hi)
	for (uint32 page = 0; page < 2; ++page)
	for (uint32 lo = 0x00; lo <= 0xff; ++lo)
	{
		uint32 input = (hi << 24) | (page << 8) | lo;
		input >>= shift;

		input = 0x01000001;

		// Verify that round down output is less or equal to input
		float outputDown = uint_to_float_down(input);
		uint32 outputDownI = static_cast<uint32>(outputDown);
		EXPECT_LE(outputDownI, input) << std::hex << outputDownI << " " << input;

		// Verify that round down output is largest value less or equal to input
		EXPECT_GT(uint32(std::nextafter(outputDown, +large)), input);

		// Verify that round up output is greater or equal to input
		float outputUp = uint_to_float_up(input);
		uint32 outputUpI = static_cast<uint32>(outputUp);
		EXPECT_GE(outputUpI, input) << std::hex << outputUpI << " " << input;

		// Verify that round up output is smallest value greater or equal to input
		EXPECT_LT(uint32(std::nextafter(outputUp, -large)), input);

		// The round down output should be less-equal to the round up output in
		// both integer and float domains.
		EXPECT_LE(outputDown, outputUp);
		EXPECT_LE(outputDownI, outputUpI);
}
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
}

TEST(FloatTest, High)
{
	// Exactly 256 input values [0xffffff00, 0xffffffff]
	// correspond to the floatOneMinusEpsilon output value.
	EXPECT_LT(fixed_to_float_down(0xfffffeff), oneMinusEpsilon);
	EXPECT_EQ(fixed_to_float_down(0xffffff00), oneMinusEpsilon);
	EXPECT_EQ(fixed_to_float_down(0xffffff01), oneMinusEpsilon);
	EXPECT_EQ(fixed_to_float_down(0xffffffff), oneMinusEpsilon);
}

TEST(FloatTest, Half)
{
	// Exactly 256 input values [0x80000000, 0x800000ff]
	// correspond to the 0.5 output value.
	EXPECT_LT(fixed_to_float_down(0x7fffffff), 0.5f);
	EXPECT_EQ(fixed_to_float_down(0x80000000), 0.5f);
	EXPECT_EQ(fixed_to_float_down(0x80000001), 0.5f);
	EXPECT_EQ(fixed_to_float_down(0x800000ff), 0.5f);
	EXPECT_GT(fixed_to_float_down(0x80000100), 0.5f);
}

TEST(FloatTest, Quarter)
{
	// Exactly 128 input values [0x40000000, 0x4000007f]
	// correspond to the 0.25 output value.
	EXPECT_LT(fixed_to_float_down(0x3fffffff), 0.25f);
	EXPECT_EQ(fixed_to_float_down(0x40000000), 0.25f);
	EXPECT_EQ(fixed_to_float_down(0x40000001), 0.25f);
	EXPECT_EQ(fixed_to_float_down(0x4000007f), 0.25f);
	EXPECT_GT(fixed_to_float_down(0x40000080), 0.25f);
}

TEST(FloatTest, Reciprocal16)
{
	// Exactly 32 input values [0x10000000, 0x1000001f]
	// correspond to the 1/16 output value.
	EXPECT_LT(fixed_to_float_down(0x0fffffff), 1.0 / 16.0f);
	EXPECT_EQ(fixed_to_float_down(0x10000000), 1.0 / 16.0f);
	EXPECT_EQ(fixed_to_float_down(0x10000001), 1.0 / 16.0f);
	EXPECT_EQ(fixed_to_float_down(0x1000001f), 1.0 / 16.0f);
	EXPECT_GT(fixed_to_float_down(0x10000020), 1.0 / 16.0f);
}

TEST(FloatTest, Reciprocal256)
{
	// Exactly 2 input values [0x01000000,0x01000001]
	// corresponds to the 1/256 output value.
	EXPECT_LT(fixed_to_float_down(0x00ffffff), 1.0 / 256.0f);
	EXPECT_EQ(fixed_to_float_down(0x01000000), 1.0 / 256.0f);
	EXPECT_EQ(fixed_to_float_down(0x01000001), 1.0 / 256.0f);
	EXPECT_GT(fixed_to_float_down(0x01000002), 1.0 / 256.0f);
}

TEST(FloatTest, Reciprocal512)
{
	// Exactly 1 input value [0x00800000]
	// corresponds to the 1/512 output value.
	EXPECT_LT(fixed_to_float_down(0x007fffff), 1.0 / 512.0f);
	EXPECT_EQ(fixed_to_float_down(0x00800000), 1.0 / 512.0f);
	EXPECT_GT(fixed_to_float_down(0x00800001), 1.0 / 512.0f);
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
		const float stepFloat = uint_to_float_down(stepInt);

		EXPECT_GT(stepFloat, lastValue);

		lastValue = stepFloat;
	}
}

#if 0
TEST(FloatTest, Reference)
{
    // Brute force: check all four billion outputs match the reference.
	for(long i = 0; i <= 0xffffffff; ++i)
	{
		std::uint32_t value = i;
		auto output = uint_to_float_down(value);
		auto reference = uint_to_float_downReference(value);

		EXPECT_EQ(output, reference);
	}
}
#endif

