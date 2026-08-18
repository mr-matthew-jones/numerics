#include <gtest/gtest.h>
#include <cmath>

#include "convert.hh"

#include "benchmark.hpp"
#include "round_cast.hpp"

using namespace mmj;

float sqr(float x) { return x * x; }
double sqr(double x) { return x * x; }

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

#if 1
	for (Int shift = 0; shift < bits; ++shift)
		for (Int hi = prefixMin; hi <= prefixMax; ++hi)
			for (Int page : {0,1,2,0x80,0xfe,0xff,0xffff})
				for (Int lo : {0x00u, 0x01u, prefixMin - 1, prefixMin, prefixMin + 1, prefixMax - 1, prefixMax})
				{
					Int input = (hi << precision) | (page << exponentBits) | lo;
					input >>= shift;
#else
	for (uint64 input64 = 0xffffff00; input64 <= 0xffffffff; input64++)
	{
		uint32 input = input64;
#endif

		// Verify that round down output is less or equal to input
		Float lower = uint_to_float_down(input);
		uint64 lowerI = lower;
		EXPECT_LE(lowerI, input) << std::hex << lowerI << " " << input;

		// Verify that round up output is greater or equal to input
		Float upper = uint_to_float_up(input);
		uint64 upperI = upper;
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
	TestRoundDownUp<float32, uint32>();
}

TEST(FloatTest, RoundDownUp64)
{
	TestRoundDownUp<float64, uint64>();
}

TEST(FloatTest, RoundUpOverflow)
{
	constexpr float TwoPower32 = 0x1.0p32;
	EXPECT_LT(uint_to_float_up(0xffffff00), TwoPower32);
	EXPECT_EQ(uint_to_float_up(0xffffff01), TwoPower32);
	EXPECT_EQ(uint_to_float_up(0xffffff7f), TwoPower32);
	EXPECT_EQ(uint_to_float_up(0xffffff80), TwoPower32);
	EXPECT_EQ(uint_to_float_up(0xffffff81), TwoPower32);
	EXPECT_EQ(uint_to_float_up(0xffffffff), TwoPower32);
}

TEST(FloatTest, RoundUpLarge)
{
	constexpr float TwoPower32 = 0x1.0p32;
	EXPECT_LT(uint_to_float_up(0xfeffff00), TwoPower32);
	EXPECT_LT(uint_to_float_up(0xfeffff01), TwoPower32);
	EXPECT_LT(uint_to_float_up(0xfeffff7f), TwoPower32);
	EXPECT_LT(uint_to_float_up(0xfeffff80), TwoPower32);
	EXPECT_LT(uint_to_float_up(0xfeffff81), TwoPower32);
	EXPECT_LT(uint_to_float_up(0xfeffffff), TwoPower32);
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
	EXPECT_LT(fixed_to_float_down(0xffffffff'fffff7fful), oneMinusEpsilon64);
	EXPECT_EQ(fixed_to_float_down(0xffffffff'fffff800ul), oneMinusEpsilon64);
	EXPECT_EQ(fixed_to_float_down(0xffffffff'fffff801ul), oneMinusEpsilon64);
	EXPECT_EQ(fixed_to_float_down(0xffffffff'fffffffful), oneMinusEpsilon64);

	EXPECT_EQ(fixed_to_float_up(0xffffffff'fffff7fful), oneMinusEpsilon64);
	EXPECT_EQ(fixed_to_float_up(0xffffffff'fffff800ul), oneMinusEpsilon64);
	EXPECT_EQ(fixed_to_float_up(0xffffffff'fffff801ul), 1.0);
	EXPECT_EQ(fixed_to_float_up(0xffffffff'fffffffful), 1.0);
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
		const float stepFloat = uint_to_float_down(stepInt);

		EXPECT_GT(stepFloat, lastValue);

		lastValue = stepFloat;
	}
}

TEST(RoundCast, RoundDown)
{
//	signed i = -0x01000001;
	unsigned i = 0xffffff80;
	float f;
	uint64_t i64;

	std::stringstream ss;
	ss << std::hexfloat; // << std::setprecision(6);

	i64 = f = round_down<float>(i);
	i64 = f = round_up<float>(i);
	i64 = f = round_nearest<float>(i);
	i64 = f = round_truncate<float>(i);

	f = round_cast<float, RoundDirection::Down>(i);
}

TEST(RoundCast, Reference)
{
	// Brute force: check all four billion outputs match the reference.
	for(long i = 0; i <= 0x7fffffff; ++i)
	//for(long i = -100000000; i <= +100000000; ++i)
	{
		std::uint32_t value = i;

		EXPECT_EQ(round_up<float>(i), round_up_ref<float>(i));
		EXPECT_EQ(round_down<float>(i), round_down_ref<float>(i));
		EXPECT_EQ(round_nearest<float>(i), round_nearest_ref<float>(i));
		EXPECT_EQ(round_truncate<float>(i), round_truncate_ref<float>(i));
	}
}

template<typename Float, typename Scale, typename Input>
Float convert_round_down_new(Input value)
{
	return round_down<Float>(value) * Scale::Value;
}

template<typename Float, typename Scale, typename Input>
Float convert_round_nearest_new(Input value)
{
	return round_nearest<Float>(value) * Scale::Value;
}

template<typename Float, typename Scale, typename Input>
Float convert_round_up_new(Input value)
{
	return round_up<Float>(value) * Scale::Value;
}

double fixedToDouble(uint32_t i)
{
	return convert_round_down_new<float64, Scale32>(i);
}

double fixedToDoubleNearest(uint32_t i)
{
	return convert_round_nearest_new<float64, Scale32>(i);
}

float fixedToFloat(uint32_t i)
{
	return convert_round_down_new<float32, Scale32>(i);
}

float fixedToFloatNearest(uint32_t i)
{
	return convert_round_nearest_new<float32, Scale32>(i);
}

float fixedToFloatUp(uint32_t i)
{
	return convert_round_up_new<float32, Scale32>(i);
}

float fixedToFloatSigned(uint32_t i)
{
	auto s = static_cast<int32_t>(i);
	return convert_round_down_new<float32, Scale32>(s);
}

float fixedToFloatSignedNearest(uint32_t i)
{
	auto s = static_cast<int32_t>(i);
	return convert_round_nearest_new<float32, Scale32>(s);
}

namespace NormalDistribution
{
	namespace Marsaglia
	{
		float accurate(uint32_t input)
		{
			auto f = fixedToFloatSigned(int32_t(input));

			if (f >= 0.0)
				return std::sqrt(-2.0 * std::log(f) / f);
			else
				return std::sqrt(-2.0 * std::log1p(f) / f);
		}

		float standard(uint32_t input)
		{
			auto f = fixedToFloat(input);
			return std::sqrt(-2.0 * std::log(f) / f);
		}

		float reference(uint32_t input)
		{
			auto f = fixedToDoubleNearest(input);
			return std::sqrt(-2.0 * std::log(f) / f);
		}

	}
}

TEST(NormalDistribution, DirectMarsagliaStandard)
{
	using namespace NormalDistribution::Marsaglia;

	uint32_t rangeStart = 0x0000'0001;
	uint32_t rangeEnd = 0xffff'ffff;

	analyse_parallel("Normal Distribution Marsaglia Standard", standard, reference, rangeStart, rangeEnd);
}

TEST(NormalDistribution, DirectMarsagliaAccurate)
{
	using namespace NormalDistribution::Marsaglia;

	uint32_t rangeStart = 0x0000'0001;
	uint32_t rangeEnd = 0xffff'ffff;

	analyse_parallel("Normal Distribution Marsaglia Accurate", accurate, reference, rangeStart, rangeEnd);
}

float CircleForwardStandardDirect(uint32_t input)
{
	auto f = fixedToFloatNearest(input);
	return std::sqrt(1.0f - f * f);
}

float CircleForwardAccurateDirect(uint32_t input)
{
	auto f = fixedToFloatNearest(~input);
	return std::sqrt(f * (2.0 - f));
}

float CircleForwardReferenceDirect(uint32_t input)
{
	auto f = fixedToDoubleNearest(input);
	return std::sqrt(1.0 - f * f);
}

TEST(UniformHemisphere, DirectForwardStandard)
{
	analyse_parallel("Circle Direct Forward Standard", CircleForwardStandardDirect, CircleForwardReferenceDirect, 0x00000000, 0xffffffff);
}

TEST(UniformHemisphere, DirectForwardAccurate)
{
	analyse_parallel("Circle Direct Forward Accurate", CircleForwardAccurateDirect, CircleForwardReferenceDirect, 0x00000000, 0xffffffff);
}



float CircleReverseStandardDirect(uint32_t input)
{
	auto f = fixedToFloatNearest(~input);
	return std::sqrt(1.0f - f * f);
}

float CircleReverseAccurateDirect(uint32_t input)
{
	auto f = fixedToFloatNearest(input);
	return std::sqrt(f * (2.0 - f));
}

float CircleReverseReferenceDirect(uint32_t input)
{
	auto f = fixedToDoubleNearest(~input);
	return std::sqrt(1.0 - f * f);
}

TEST(UniformHemisphere, DirectReverseStandard)
{
	analyse_parallel("Circle Direct Reverse Standard", CircleReverseStandardDirect, CircleReverseReferenceDirect, 0x00000000, 0xffffffff);
}

TEST(UniformHemisphere, DirectReverseAccurate)
{
	analyse_parallel("Circle Direct Reverse Accurate", CircleReverseAccurateDirect, CircleReverseReferenceDirect, 0x00000000, 0xffffffff);
}

float CircleStandard(float x)
{
	return std::sqrt(1.0f - x * x);
}

float CircleAccurate(float x)
{
	return std::sqrt((1.0f + x) * (1.0f - x));
}

float CircleReference(float x)
{
	double f = x;
	return std::sqrt(1.0 - f * f);
}

TEST(UniformHemisphere, ForwardStandard)
{
	analyse_parallel_float("Circle Standard", CircleStandard, CircleReference);
}

TEST(UniformHemisphere, ForwardAccurate)
{
	analyse_parallel_float("Circle Accurate", CircleAccurate, CircleReference);
}

float ReversedCircleStandard(float x)
{
	float f = 1.0f - x;
	return std::sqrt(1.0f - f * f);
}

float ReversedCircleAccurate(float x)
{
	return std::sqrt(x * (2.0f - x));
}

float ReversedCircleReference(float x)
{
	double f = x;
	return std::sqrt(f * (2.0 - f));
}

TEST(UniformHemisphere, ReversedStandard)
{
	analyse_parallel_float("Reversed Circle Standard", ReversedCircleStandard, ReversedCircleReference);
}

TEST(UniformHemisphere, ReversedAccurate)
{
	analyse_parallel_float("Reversed Circle Accurate", ReversedCircleAccurate, ReversedCircleReference);
}


float CosineHemisphereStandardDirect(uint32_t input)
{
	auto f = fixedToFloatNearest(input);
	return std::sqrt(1.0f - f);
}

float CosineHemisphereAccurateDirect(uint32_t input)
{
	auto f = fixedToFloatNearest(~input);
	return std::sqrt(f);
}

float CosineHemisphereReferenceDirect(uint32_t input)
{
	auto f = fixedToDouble(input);
	return std::sqrt(1.0 - f);
}

TEST(CosineHemisphere, ForwardStandard)
{
	analyse_parallel("Cosine Hemisphere Standard", CosineHemisphereStandardDirect, CosineHemisphereReferenceDirect);
}

TEST(CosineHemisphere, ForwardAccurate)
{
	analyse_parallel("Cosine Hemisphere Accurate", CosineHemisphereAccurateDirect, CosineHemisphereReferenceDirect);
}

float UniformSphereStandard(uint32_t input)
{
	auto f = fixedToFloat(input);
	auto cosTheta = 1.0f - 2.0f * f;
	auto sinTheta = std::sqrt(1.0f - sqr(cosTheta));
	return sinTheta;
}

float UniformSphereAccurate(uint32_t input)
{
	// Transform to range with high precision at boundaries
	// in the bad conditioned function areas.

	// f in [-0.5, 0.5)
	// [+0.0, 0.5) represents head
	// [-0.5, 0.0) represents tail, originally [0.5, 1.0))

	auto f = fixedToFloatSigned(int32_t(input));

	f = std::abs(f);
	float sinTheta = 2.0f * std::sqrt(f * (1.0f - f));
	return sinTheta;
}

float UniformSphereReference(uint32_t input)
{
	auto f = fixedToDouble(input);
	auto cosTheta = 1.0 - 2.0 * f;
	auto sinTheta = std::sqrt(1.0 - sqr(cosTheta));
	return sinTheta;
}

TEST(UniformSphere, Standard)
{
	uint32_t rangeStart = 0x0000'0000;
	uint32_t rangeEnd = 0xffff'ffff;

	analyse_parallel("Uniform Sphere Standard", UniformSphereStandard, UniformSphereReference, rangeStart, rangeEnd);
}

TEST(UniformSphere, Accurate)
{
	uint32_t rangeStart = 0x0000'0000;
	uint32_t rangeEnd = 0xffff'ffff;

	auto value = 0;
	auto ref = UniformSphereReference(value);
	auto acc = UniformSphereAccurate(value);

	analyse_parallel("Uniform Sphere Accurate", UniformSphereAccurate, UniformSphereReference, rangeStart, rangeEnd);
}

namespace ExponentialDistribution
{
	float accurate(uint32_t input)
	{
		auto f = fixedToFloatSignedNearest(int32_t(input));

		if (f >= 0.0)
			return -std::log1p(-f);
		else
			return -std::log(-f);
	}

	float standard(uint32_t input)
	{
		// nearest will overflow to infinity at maximum
		// use round down
		auto f = fixedToFloat(input);
		return -std::log(1.0f - f);
	}

	float reference(uint32_t input)
	{
		auto f = fixedToDoubleNearest(input);
		return -std::log(1.0f - f);
	}
}

TEST(ExponentialDistribution, DirectStandard)
{
	using namespace ExponentialDistribution;

	analyse_parallel("Exponential Direct Standard", standard, reference, 0x00000000, 0xffffffff);
}

TEST(ExponentialDistribution, DirectAccurate)
{
	using namespace ExponentialDistribution;

	accurate(0xffffffff);

	//analyse_parallel("Exponential Accurate", accurate, reference, 0x00000000, 0xffffffff);
	analyse_parallel("Exponential Direct Accurate", accurate, reference, 0xf0000000, 0xffffffff);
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

