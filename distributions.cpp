#include <gtest/gtest.h>
#include <cmath>

#include "convert.hh"

#include "benchmark.hpp"
#include "round_cast.hpp"
#include "fixed_point.hpp"

using namespace mmj;

inline float sqr(float x) { return x * x; }
inline double sqr(double x) { return x * x; }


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

float fixedToFloatSplit(uint32_t i)
{
	auto s = static_cast<int32_t>(i);
	return convert_round_nearest_new<float32, Scale32>(s);
}

namespace Gaussian
{
	namespace Marsaglia
	{
		float standard(uint32_t input)
		{
			auto f = fixed_point_cast<float, range::unit, RoundDirection::Nearest>(input);
			return std::sqrt(-2.0 * std::log(f) / f);
		}

		float accurate(uint32_t input)
		{
			auto f = fixed_point_cast<float, range::split>(input);
			if (f >= 0.0)
				return std::sqrt(-2.0 * std::log(f) / f);
			else
				return std::sqrt(-2.0 * std::log1p(f) / f);
		}

		float reference(uint32_t input)
		{
			auto f = fixed_point_cast<double, range::unit, RoundDirection::Nearest>(input);
			return std::sqrt(-2.0 * std::log(f) / f);
		}

	}
}

TEST(Gaussian, DirectMarsagliaStandard)
{
	using namespace Gaussian::Marsaglia;

	uint32_t rangeStart = 0xf000'0001;
	uint32_t rangeEnd = 0xffff'ffff;

	analyse_parallel("Gaussian Marsaglia Standard", standard, reference, rangeStart, rangeEnd);
}

TEST(Gaussian, DirectMarsagliaAccurate)
{
	using namespace Gaussian::Marsaglia;

	uint32_t rangeStart = 0xf000'0001;
	uint32_t rangeEnd = 0xffff'ffff;

	analyse_parallel("Gaussian Marsaglia Accurate", accurate, reference, rangeStart, rangeEnd);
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
	auto f = fixed_point_cast<float>(input);
	return std::sqrt(1.0f - f);
}

float CosineHemisphereAccurateDirect(uint32_t input)
{
	auto f = fixedToFloatNearest(~input);
	return std::sqrt(f);
}

float CosineHemisphereReferenceDirect(uint32_t input)
{
	auto f = fixed_point_cast<double>(input);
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
	auto f = fixed_point_cast<float>(input);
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

	auto f = fixed_point_cast<float, range::split>(input);
	f = std::abs(f);
	float sinTheta = 2.0f * std::sqrt(f * (1.0f - f));
	return sinTheta;
}

float UniformSphereReference(uint32_t input)
{
	auto f = fixed_point_cast<double>(input);
	auto cosTheta = 1.0 - 2.0 * f;
	auto sinTheta = std::sqrt(1.0 - sqr(cosTheta));
	return sinTheta;
}

TEST(UniformSphere, Standard)
{
	uint32_t rangeStart = 0xf000'0000;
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

	auto result = analyse_parallel("Uniform Sphere Accurate", UniformSphereAccurate, UniformSphereReference, rangeStart, rangeEnd);
    
	EXPECT_GT(result.quality, 85.0);
	EXPECT_GT(result.exactness, 73.0);
	EXPECT_LE(result.loss, 4.5);
	EXPECT_LE(result.ulp_err.mean, 0.1);
	EXPECT_LE(result.ulp_err.rms, 0.3);
	EXPECT_LE(result.ulp_err.max, 1.0);
}

namespace ExponentialDistribution
{
	float accurate(uint32_t input)
	{
		auto f = fixed_point_cast<float, range::split, RoundDirection::Nearest>(input);
		if (f >= 0.0)
			return -std::log1p(-f);
		else
			return -std::log(-f);
	}

	float standard(uint32_t input)
	{
		auto f = fixed_point_cast<float, range::unit, RoundDirection::Down>(input);
		return -std::log(1.0f - f);
	}

	float reference(uint32_t input)
	{
		auto f = fixed_point_cast<double, range::unit, RoundDirection::Nearest>(input);
		return -std::log(1.0 - f);
	}
}

TEST(ExponentialDistribution, DirectStandard)
{
	using namespace ExponentialDistribution;

	analyse_parallel("Exponential Direct Standard", standard, reference, 0xf0000000, 0xffffffff);
}

TEST(ExponentialDistribution, DirectAccurate)
{
	using namespace ExponentialDistribution;

	//analyse_parallel("Exponential Accurate", accurate, reference, 0x00000000, 0xffffffff);
	auto result = analyse_parallel("Exponential Direct Accurate", accurate, reference, 0xf0000000, 0xffffffff);

    EXPECT_GT(result.quality, 82.0);
	EXPECT_GT(result.exactness, 92.0);
	EXPECT_LE(result.loss, 4.9);
	EXPECT_LE(result.ulp_err.mean, 0.3);
	EXPECT_LE(result.ulp_err.rms, 0.6);
	EXPECT_LE(result.ulp_err.max, 2.0);
}
