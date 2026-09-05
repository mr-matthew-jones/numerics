#include <gtest/gtest.h>
#include <cmath>

#include "convert.hh"

#include "benchmark.hpp"
#include "round_cast.hpp"
#include "fixed_point.hpp"

using namespace mmj;

inline float sqr(float x) { return x * x; }
inline double sqr(double x) { return x * x; }


class GaussianMarsaglia
{
public:
	static float standard(uint32_t input)
	{
		auto f = fixed_point_cast<float, range::unit, RoundDirection::Nearest>(input);
		return std::sqrt(-2.0 * std::log(f) / f);
	}

	static float accurate(uint32_t input)
	{
		auto x = fixed_point_cast<float, range::split, RoundDirection::Nearest>(input);
		if (x >= 0.0)
			return std::sqrt(-2.0 * std::log(x) / x);

		float f = x + 1.0;
		return std::sqrt(-2.0 * std::log1p(x) / f);
	}

	static float reference(uint32_t input)
	{
		auto f = fixed_point_cast<double, range::unit, RoundDirection::Nearest>(input);
		return std::sqrt(-2.0 * std::log(f) / f);
	}
};

TEST(Gaussian, MarsagliaStandard)
{
	uint32_t rangeStart = 0xf000'0001;
	uint32_t rangeEnd = 0xffff'ffff;

	analyse_parallel("Gaussian Marsaglia Standard", GaussianMarsaglia::standard, GaussianMarsaglia::reference, rangeStart, rangeEnd);
}

TEST(Gaussian, MarsagliaAccurate)
{
	uint32_t rangeStart = 0x0000'0001;
	uint32_t rangeEnd = 0xffff'ffff;

	auto result = analyse_parallel("Gaussian Marsaglia Accurate", GaussianMarsaglia::accurate, GaussianMarsaglia::reference, rangeStart, rangeEnd);
	EXPECT_LE(result.ulp_err.max, 2.0);
}

class GaussianMarsagliaReverse
{
public:
	static float standard(uint32_t input)
	{
		auto f = fixed_point_cast<float, range::unit, RoundDirection::Nearest>(input);
		return std::sqrt(-2.0 * std::log(1.0f - f) / f);
	}

	static float accurate(uint32_t input)
	{
		auto x = fixed_point_cast<float, range::split, RoundDirection::Nearest>(input);
		if (x >= 0.0)
			return std::sqrt(-2.0 * std::log1p(-x) / x);

		float f = x + 1.0;
		return std::sqrt(-2.0 * std::log(-x) / f);
	}

	static float reference(uint32_t input)
	{
		auto f = fixed_point_cast<double, range::unit, RoundDirection::Nearest>(input);
		return std::sqrt(-2.0 * std::log(1.0 - f) / f);
	}
};

TEST(GaussianReverse, MarsagliaStandard)
{
	uint32_t rangeStart = 0x0000'0001;
	uint32_t rangeEnd = 0x7fff'ffff;

	analyse_parallel("Gaussian Marsaglia Standard Reverse", GaussianMarsagliaReverse::standard, GaussianMarsagliaReverse::reference, rangeStart, rangeEnd);
}

TEST(GaussianReverse, MarsagliaAccurate)
{
	uint32_t rangeStart = 0x0000'0001;
	uint32_t rangeEnd = 0xffff'ffff;

	auto result = analyse_parallel("Gaussian Marsaglia Accurate Reverse", GaussianMarsagliaReverse::accurate, GaussianMarsagliaReverse::reference, rangeStart, rangeEnd);
	EXPECT_LE(result.ulp_err.max, 1.0);
}

class UniformHemisphere
{
public:
	static float standard(uint32_t input)
	{
		auto f = fixed_point_cast<float>(input);
		return std::sqrt(1.0f - f * f);
	}

	static float improved(uint32_t input)
	{
		auto f = fixed_point_cast<float>(~input);
		return std::sqrt(f * (2.0 - f));
	}

	static float accurate(uint32_t u)
	{
		auto s = uint64_t(u);
		auto p = UINT64_MAX - s * s;

		auto f = float(p) * 0x1p-64;

		float t = std::sqrt(f);
		return t;
	}

	static float reference(uint32_t input)
	{
		auto f = fixed_point_cast<double>(input);
		return std::sqrt(1.0 - f * f);
	}
};

TEST(UniformHemisphere, Standard)
{
	analyse_parallel("Uniform Hemisphere Standard", UniformHemisphere::standard, UniformHemisphere::reference);
}

TEST(UniformHemisphere, Improved)
{
	analyse_parallel("Uniform Hemisphere Improved", UniformHemisphere::improved, UniformHemisphere::reference);
}

TEST(UniformHemisphere, Accurate)
{
	auto result = analyse_parallel("Uniform Hemisphere Accurate", UniformHemisphere::accurate, UniformHemisphere::reference);
	EXPECT_LE(result.ulp_err.max, 1.0);
}

class UniformHemisphereFloat
{
public:
	static float standard(float x)
	{
		return std::sqrt(1.0f - x * x);
	}

	static float accurate(float x)
	{
		return std::sqrt((1.0f + x) * (1.0f - x));
	}

	static float reference(float x)
	{
		double f = x;
		return std::sqrt(1.0 - f * f);
	}
};

TEST(UniformHemisphereFloat, Standard)
{
	analyse_parallel_float("Uniform Hemisphere Standard (Float Input)", UniformHemisphereFloat::standard, UniformHemisphereFloat::reference);
}

TEST(UniformHemisphereFloat, Accurate)
{
	auto result = analyse_parallel_float("Uniform Hemisphere Accurate (Float Input)", UniformHemisphereFloat::accurate, UniformHemisphereFloat::reference);
	EXPECT_LE(result.ulp_err.max, 1.0);
}

class UniformHemisphereReverseFloat
{
public:
	static float standard(float x)
	{
		float f = 1.0f - x;
		return std::sqrt(1.0f - f * f);
	}

	static float accurate(float x)
	{
		return std::sqrt(x * (2.0f - x));
	}

	static float reference(float x)
	{
		double f = x;
		return std::sqrt(f * (2.0 - f));
	}
};

TEST(UniformHemisphereReverseFloat, Standard)
{
	analyse_parallel_float("Reverse Circle Standard Float Input", UniformHemisphereReverseFloat::standard, UniformHemisphereReverseFloat::reference);
}

TEST(UniformHemisphereReverseFloat, Accurate)
{
	auto result = analyse_parallel_float("Reverse Circle Accurate Float Input", UniformHemisphereReverseFloat::accurate, UniformHemisphereReverseFloat::reference);
	EXPECT_LE(result.ulp_err.max, 1.0);
}

class CosineHemisphere
{
public:
	static float standard(uint32_t input)
	{
		auto f = fixed_point_cast<float>(input);
		return std::sqrt(1.0f - f);
	}

	static float improved(uint32_t input)
	{
		auto f = fixed_point_cast<float>(~input);
		return std::sqrt(f);
	}

	static float accurate(uint32_t input)
	{
		uint64_t x = (1ull << 32) - input;
		auto f = float(x) * 0x1.0p-32f;
		return std::sqrt(f);
	}

	static float reference(uint32_t input)
	{
		auto f = fixed_point_cast<double>(input);
		return std::sqrt(1.0 - f);
	}
};

TEST(CosineHemisphere, Standard)
{
	analyse_parallel("Cosine Hemisphere Standard", CosineHemisphere::standard, CosineHemisphere::reference);
}

TEST(CosineHemisphere, Improved)
{
	analyse_parallel("Cosine Hemisphere Improved", CosineHemisphere::improved, CosineHemisphere::reference);
}

TEST(CosineHemisphere, Accurate)
{
	auto result = analyse_parallel("Cosine Hemisphere Accurate", CosineHemisphere::accurate, CosineHemisphere::reference);
	EXPECT_LE(result.ulp_err.max, 1.0);
}

class UniformSphere
{
public:
	static float standard(uint32_t input)
	{
		auto f = fixed_point_cast<float>(input);
		auto cosTheta = 1.0f - 2.0f * f;
		auto sinTheta = std::sqrt(1.0f - sqr(cosTheta));
		return sinTheta;
	}

	static float improved(uint32_t input)
	{
		auto f = fixed_point_cast<float, range::split>(input);
		f = std::abs(f);
		float t = 2.0f * std::sqrt(f * (1.0f - f));
		return t;
	}

	static float accurate(uint32_t u)
	{
		auto i = int32_t(u - 0x80000000);
		auto s = int64_t(i);

		auto v = int64_t(1ull << 62) - s * s;
		auto f = float(v) * 0x1p-62;

		float t = std::sqrt(f);
		return t;
	}

	static float reference(uint32_t input)
	{
		auto f = fixed_point_cast<double>(input);
		auto cosTheta = 1.0 - 2.0 * f;
		auto sinTheta = std::sqrt(1.0 - sqr(cosTheta));
		return sinTheta;
	}
};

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
}

class ExponentialDistribution
{
public:
	static float accurate(uint32_t input)
	{
		auto f = fixed_point_cast<float, range::split, RoundDirection::Nearest>(input);
		if (f >= 0.0)
			return -std::log1p(-f);
		else
			return -std::log(-f);
	}

	static float standard(uint32_t input)
	{
		auto f = fixed_point_cast<float, range::unit, RoundDirection::Down>(input);
		return -std::log(1.0f - f);
	}

	static float reference(uint32_t input)
	{
		auto f = fixed_point_cast<double, range::unit, RoundDirection::Nearest>(input);
		return -std::log(1.0 - f);
	}
};

TEST(ExponentialDistribution, Standard)
{
	analyse_parallel("Exponential Standard", ExponentialDistribution::standard, ExponentialDistribution::reference);
}

TEST(ExponentialDistribution, Accurate)
{
	auto result = analyse_parallel("Exponential Accurate", ExponentialDistribution::accurate, ExponentialDistribution::reference);

    EXPECT_GT(result.quality, 79.0);
	EXPECT_GT(result.exactness, 73.0);
	EXPECT_LE(result.loss, 6.5);
	EXPECT_LE(result.ulp_err.mean, 0.3);
	EXPECT_LE(result.ulp_err.rms, 0.6);
	EXPECT_LE(result.ulp_err.max, 2.0);
}
