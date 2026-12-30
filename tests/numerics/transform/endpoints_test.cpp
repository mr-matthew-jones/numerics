// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// The recommended versions at the first and last inputs, where the formulas are singular or lose
// precision. The accuracy sweeps cover the range between, but skip x = 0 for the polar classes.
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>

#include <mmj/numerics/transform/cosine_hemisphere.hpp>
#include <mmj/numerics/transform/exponential.hpp>
#include <mmj/numerics/transform/gumbel.hpp>
#include <mmj/numerics/transform/lognormal.hpp>
#include <mmj/numerics/transform/normal_polar_scale.hpp>
#include <mmj/numerics/transform/uniform_hemisphere.hpp>
#include <mmj/numerics/transform/uniform_sphere.hpp>

using namespace mmj::numerics::transform;

namespace {
constexpr std::uint32_t last = 0xffff'ffffu;
}

TEST(Endpoints, FirstInput)
{
    EXPECT_EQ(CosineHemisphere::accurate(0), 1.0f);
    EXPECT_EQ(UniformHemisphere::accurate(0), 1.0f);
    EXPECT_EQ(UniformSphere::accurate(0), 0.0f);
    EXPECT_EQ(Exponential::accurate(0), 0.0f);
    EXPECT_FALSE(std::signbit(Exponential::accurate(0)));
    EXPECT_FLOAT_EQ(Gumbel::accurate(0), Gumbel::reference(0));
    EXPECT_NEAR(Gumbel::accurate(0), -3.13f, 0.005f);
    EXPECT_EQ(Lognormal::accurate(0), Lognormal::reference(0));
    EXPECT_GT(Lognormal::accurate(0), 0.0017f);
    EXPECT_EQ(NormalPolarScaleClassical::accurate(0), INFINITY);
    EXPECT_FLOAT_EQ(NormalPolarScaleModified::accurate(0), std::sqrt(2.0f));   // the limit, not 0/0
}

TEST(Endpoints, SecondInput)
{
    EXPECT_FLOAT_EQ(Exponential::accurate(1), 0x1p-32f);
    EXPECT_FLOAT_EQ(NormalPolarScaleClassical::accurate(1), NormalPolarScaleClassical::reference(1));
    EXPECT_FLOAT_EQ(NormalPolarScaleModified::accurate(1), std::sqrt(2.0f));
}

TEST(Endpoints, LastInput)
{
    EXPECT_EQ(CosineHemisphere::accurate(last), 0x1p-16f);
    EXPECT_FLOAT_EQ(UniformHemisphere::accurate(last), UniformHemisphere::reference(last));
    EXPECT_FLOAT_EQ(UniformSphere::accurate(last), UniformSphere::reference(last));
    EXPECT_FLOAT_EQ(Exponential::accurate(last), Exponential::reference(last));
    EXPECT_FLOAT_EQ(Gumbel::accurate(last), Gumbel::reference(last));
    EXPECT_NEAR(Gumbel::accurate(last), 22.87f, 0.005f);
    EXPECT_FLOAT_EQ(Lognormal::accurate(last), Lognormal::reference(last));
    EXPECT_LT(Lognormal::accurate(last), 566.0f);
    EXPECT_FLOAT_EQ(NormalPolarScaleClassical::accurate(last), NormalPolarScaleClassical::reference(last));
    EXPECT_FLOAT_EQ(NormalPolarScaleModified::accurate(last), NormalPolarScaleModified::reference(last));
}
