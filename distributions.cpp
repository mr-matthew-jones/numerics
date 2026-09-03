#include <gtest/gtest.h>
#include <cmath>

#include "convert.hh"

#include "benchmark.hpp"
#include "round_cast.hpp"
#include "fixed_point.hpp"

using namespace mmj;

inline float sqr(float x) { return x * x; }
inline double sqr(double x) { return x * x; }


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

TEST(Gaussian, MarsagliaStandard)
{
	using namespace Gaussian::Marsaglia;

	uint32_t rangeStart = 0xf000'0001;
	uint32_t rangeEnd = 0xffff'ffff;

	analyse_parallel("Gaussian Marsaglia Standard", standard, reference, rangeStart, rangeEnd);
}

TEST(Gaussian, MarsagliaAccurate)
{
	using namespace Gaussian::Marsaglia;

	uint32_t rangeStart = 0xf000'0001;
	uint32_t rangeEnd = 0xffff'ffff;

	analyse_parallel("Gaussian Marsaglia Accurate", accurate, reference, rangeStart, rangeEnd);
}

float UniformHemisphereStandard(uint32_t input)
{
	auto f = fixed_point_cast<float>(input);
	return std::sqrt(1.0f - f * f);
}

float UniformHemisphereImproved(uint32_t input)
{
	auto f = fixed_point_cast<float>(~input);
	return std::sqrt(f * (2.0 - f));
}

float UniformHemisphereReference(uint32_t input)
{
	auto f = fixed_point_cast<double>(input);
	return std::sqrt(1.0 - f * f);
}


float UniformHemisphereAccurate(uint32_t u)
{
	auto s = uint64_t(u);
	auto p = UINT64_MAX - s * s;

	auto f = float(p) * 0x1p-64;

	float t = std::sqrt(f);
	return t;
}

TEST(UniformHemisphere, Standard)
{
	analyse_parallel("Uniform Hemisphere Standard", UniformHemisphereStandard, UniformHemisphereReference, 0x00000000, 0xffffffff);
}

TEST(UniformHemisphere, Improved)
{
	analyse_parallel("Uniform Hemisphere Improved", UniformHemisphereImproved, UniformHemisphereReference, 0x00000000, 0xffffffff);
}

TEST(UniformHemisphere, Accurate)
{
	auto result = analyse_parallel("Uniform Hemisphere Accurate", UniformHemisphereAccurate, UniformHemisphereReference, 0x00000000, 0xffffffff);
	EXPECT_LE(result.ulp_err.max, 1.0);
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

TEST(UniformHemisphereFloat, Standard)
{
	analyse_parallel_float("Uniform Hemisphere Standard (Float Input)", CircleStandard, CircleReference);
}

TEST(UniformHemisphereFloat, Accurate)
{
	auto result = analyse_parallel_float("Uniform Hemisphere Accurate (Float Input)", CircleAccurate, CircleReference);
	EXPECT_LE(result.ulp_err.max, 1.0);
}

float ReverseCircleStandard(float x)
{
	float f = 1.0f - x;
	return std::sqrt(1.0f - f * f);
}

float ReverseCircleAccurate(float x)
{
	return std::sqrt(x * (2.0f - x));
}

float ReverseCircleReference(float x)
{
	double f = x;
	return std::sqrt(f * (2.0 - f));
}

TEST(UniformHemisphereFloatInput, ReverseStandard)
{
	analyse_parallel_float("Reverse Circle Standard Float Input", ReverseCircleStandard, ReverseCircleReference);
}

TEST(UniformHemisphereFloatInput, ReverseAccurate)
{
	auto result = analyse_parallel_float("Reverse Circle Accurate Float Input", ReverseCircleAccurate, ReverseCircleReference);
	EXPECT_LE(result.ulp_err.max, 1.0);
}

float CosineHemisphereStandard(uint32_t input)
{
	auto f = fixed_point_cast<float>(input);
	return std::sqrt(1.0f - f);
}

float CosineHemisphereImproved(uint32_t input)
{
	auto f = fixed_point_cast<float>(~input);
	return std::sqrt(f);
}

float CosineHemisphereAccurate(uint32_t input)
{
	uint64_t x = (1ull << 32) - input;
	auto f = float(x) * 0x1.0p-32f;
	return std::sqrt(f);
}

float CosineHemisphereReference(uint32_t input)
{
	auto f = fixed_point_cast<double>(input);
	return std::sqrt(1.0 - f);
}

TEST(CosineHemisphere, Standard)
{
	analyse_parallel("Cosine Hemisphere Standard", CosineHemisphereStandard, CosineHemisphereReference);
}

TEST(CosineHemisphere, Improved)
{
	analyse_parallel("Cosine Hemisphere Improved", CosineHemisphereImproved, CosineHemisphereReference);
}

TEST(CosineHemisphere, Accurate)
{
	auto result = analyse_parallel("Cosine Hemisphere Accurate", CosineHemisphereAccurate, CosineHemisphereReference);
	EXPECT_LE(result.ulp_err.max, 1.0);
}

float UniformSphereStandard(uint32_t input)
{
	auto f = fixed_point_cast<float>(input);
	auto cosTheta = 1.0f - 2.0f * f;
	auto sinTheta = std::sqrt(1.0f - sqr(cosTheta));
	return sinTheta;
}

float UniformSphereImproved(uint32_t input)
{
	auto f = fixed_point_cast<float, range::split>(input);
	f = std::abs(f);
	float t = 2.0f * std::sqrt(f * (1.0f - f));
	return t;
}

float UniformSphereAccurate(uint32_t u)
{
	auto i = int32_t(u - 0x80000000);
	auto s = int64_t(i);

	auto v = int64_t(1ull << 62) - s * s;
	auto f = float(v) * 0x1p-62;

	float t = std::sqrt(f);
	return t;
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
	uint32_t rangeStart = 0x0000'0000;
	uint32_t rangeEnd = 0xffff'ffff;

	analyse_parallel("Uniform Sphere Standard", UniformSphereStandard, UniformSphereReference, rangeStart, rangeEnd);
}

TEST(UniformSphere, Improved)
{
	auto result = analyse_parallel("Uniform Sphere Improved", UniformSphereImproved, UniformSphereReference);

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

	auto result = analyse_parallel("Uniform Sphere Accurate", UniformSphereAccurate, UniformSphereReference, rangeStart, rangeEnd);
	EXPECT_LE(result.ulp_err.max, 2.0);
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

TEST(ExponentialDistribution, Standard)
{
	using namespace ExponentialDistribution;

	analyse_parallel("Exponential Standard", standard, reference, 0x00000000, 0xffffffff);
}

TEST(ExponentialDistribution, Accurate)
{
	using namespace ExponentialDistribution;

	auto result = analyse_parallel("Exponential Accurate", accurate, reference, 0x00000000, 0xffffffff);

    EXPECT_GT(result.quality, 79.0);
	EXPECT_GT(result.exactness, 73.0);
	EXPECT_LE(result.loss, 6.5);
	EXPECT_LE(result.ulp_err.mean, 0.3);
	EXPECT_LE(result.ulp_err.rms, 0.6);
	EXPECT_LE(result.ulp_err.max, 2.0);
}
