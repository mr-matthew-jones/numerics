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
	auto f = fixed_point_cast<float>(input);
	return std::sqrt(1.0f - f * f);
}

float CircleForwardAccurateDirect(uint32_t input)
{
	auto f = fixed_point_cast<float>(~input);
	return std::sqrt(f * (2.0 - f));
}

float CircleForwardReferenceDirect(uint32_t input)
{
	auto f = fixed_point_cast<double>(input);
	return std::sqrt(1.0 - f * f);
}

float UniformHemisphereAccurate2(uint32_t u)
{
	// TODO: how to avoid this
	if (u == 0)
		return 1.0f;

	auto s = int64_t(u);
	uint64_t p = uint64_t(s) * -uint64_t(s);

	auto f = float(p) * 0x1p-64;

	float t = std::sqrt(f);
	return t;
}


float UniformHemisphereAccurate3(uint32_t u)
{
	// TODO: how to avoid this
	if (u == 0)
		return 1.0f;

	u = -u;

	auto s = int64_t(u);
	auto s2 = (1ull << (32 + 1)) - s;
	uint64_t p = uint64_t(s) * s2;

	auto f = float(p) * 0x1p-64;

	float t = std::sqrt(f);
	return t;
}

TEST(UniformHemisphere, ForwardStandard)
{
	analyse_parallel("Circle Direct Forward Standard", CircleForwardStandardDirect, CircleForwardReferenceDirect, 0x00000000, 0xffffffff);
}

TEST(UniformHemisphere, ForwardAccurate1)
{
	analyse_parallel("Circle Direct Forward Accurate", CircleForwardAccurateDirect, CircleForwardReferenceDirect, 0x00000000, 0xffffffff);
}

TEST(UniformHemisphere, ForwardAccurate2)
{
	analyse_parallel("Uniform Hemisphere Accurate 2", UniformHemisphereAccurate2, CircleForwardReferenceDirect, 0x00000000, 0xffffffff);
}

TEST(UniformHemisphere, ForwardAccurate3)
{
	uint32_t values[] = {0, 1, 0x12345678, 0x80000000, 0xeeeedddd, 0xffffffff};

	for (auto value : values)
	{
		auto a2 = UniformHemisphereAccurate2(value);
		auto a3 = UniformHemisphereAccurate3(value);
		auto diff = a3 - a2;
	}

	analyse_parallel("Uniform Hemisphere Accurate 2", UniformHemisphereAccurate3, CircleForwardReferenceDirect, 0x00000000, 0xffffffff);
}

float CircleReverseStandardDirect(uint32_t input)
{
	auto f = fixed_point_cast<float>(~input);
	return std::sqrt(1.0f - f * f);
}

float CircleReverseAccurateDirect(uint32_t input)
{
	auto f = fixed_point_cast<float>(input);
	return std::sqrt(f * (2.0 - f));
}

float CircleReverseReferenceDirect(uint32_t input)
{
	auto f = fixed_point_cast<double>(~input);
	return std::sqrt(1.0 - f * f);
}

TEST(UniformHemisphere, ReverseStandard)
{
	analyse_parallel("Circle Reverse Standard", CircleReverseStandardDirect, CircleReverseReferenceDirect, 0x00000000, 0xffffffff);
}

TEST(UniformHemisphere, ReverseAccurate)
{
	analyse_parallel("Circle Reverse Accurate", CircleReverseAccurateDirect, CircleReverseReferenceDirect, 0x00000000, 0xffffffff);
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

TEST(UniformHemisphere, ForwardStandardFloatInput)
{
	analyse_parallel_float("Uniform Hemisphere Standard (Float Input)", CircleStandard, CircleReference);
}

TEST(UniformHemisphere, ForwardAccurateFloatInput)
{
	analyse_parallel_float("Uniform Hemisphere Accurate (Float Input)", CircleAccurate, CircleReference);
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

TEST(UniformHemisphere, ReverseStandardFloatInput)
{
	analyse_parallel_float("Reverse Circle Standard Float Input", ReverseCircleStandard, ReverseCircleReference);
}

TEST(UniformHemisphere, ReverseAccurateFloatInput)
{
	analyse_parallel_float("Reverse Circle Accurate Float Input", ReverseCircleAccurate, ReverseCircleReference);
}

float CosineHemisphereStandardDirect(uint32_t input)
{
	auto f = fixed_point_cast<float>(input);
	return std::sqrt(1.0f - f);
}

float CosineHemisphereAccurateDirect(uint32_t input)
{
	auto f = fixed_point_cast<float>(~input);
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
	float t = 2.0f * std::sqrt(f * (1.0f - f));
	return t;
}

float UniformSphereAccurate2(uint32_t u)
{
	auto i = int32_t(u - 0x80000000);
	auto s = int64_t(i);
	s *= s;

	uint64_t v = (1ull << 62) - s;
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
	uint32_t rangeStart = 0xf000'0000;
	uint32_t rangeEnd = 0xffff'ffff;

	analyse_parallel("Uniform Sphere Standard", UniformSphereStandard, UniformSphereReference, rangeStart, rangeEnd);
}

TEST(UniformSphere, Accurate1)
{
	uint32_t rangeStart = 0x0000'0000;
	uint32_t rangeEnd = 0xffff'ffff;

	auto value = 0;
	auto ref = UniformSphereReference(value);
	auto acc = UniformSphereAccurate(value);

	auto result = analyse_parallel("Uniform Sphere Accurate 1", UniformSphereAccurate, UniformSphereReference, rangeStart, rangeEnd);

	EXPECT_GT(result.quality, 75.0);
	EXPECT_GT(result.exactness, 70.0);
	EXPECT_LE(result.loss, 7.5);
	EXPECT_LE(result.ulp_err.mean, 0.3);
	EXPECT_LE(result.ulp_err.rms, 0.6);
	EXPECT_LE(result.ulp_err.max, 2.0);
}

TEST(UniformSphere, Accurate2)
{
	uint32_t rangeStart = 0x0000'0000;
	uint32_t rangeEnd = 0xffff'ffff;

	auto value = 0x2ece;
	auto ref = UniformSphereReference(value);
	auto acc = UniformSphereAccurate2(value);

	auto result = analyse_parallel("Uniform Sphere Accurate 2", UniformSphereAccurate2, UniformSphereReference, rangeStart, rangeEnd);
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

	auto result = analyse_parallel("Exponential Direct Accurate", accurate, reference, 0xf0000000, 0xffffffff);

    EXPECT_GT(result.quality, 82.0);
	EXPECT_GT(result.exactness, 92.0);
	EXPECT_LE(result.loss, 4.9);
	EXPECT_LE(result.ulp_err.mean, 0.1);
	EXPECT_LE(result.ulp_err.rms, 0.3);
	EXPECT_LE(result.ulp_err.max, 1.0);
}
