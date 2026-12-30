// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sample(out, next) of the samplers of single variates, against one variate at a time. Built with
// the default flags, and for the vector platforms, where the compiler vectorises the batch.
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include <mmj/numerics/sampling/exponential.hpp>
#include <mmj/numerics/sampling/gumbel.hpp>
#include <mmj/numerics/sampling/lognormal.hpp>
#include <mmj/numerics/sampling/weibull.hpp>

using namespace mmj::numerics::sampling;

namespace {

// On a platform, whether this processor has it.
#ifdef MMJ_TEST_PLATFORM_SUPPORTED
#define SKIP_UNLESS_SUPPORTED() \
    if (!MMJ_TEST_PLATFORM_SUPPORTED) \
    GTEST_SKIP() << "this processor cannot run the platform"
#else
#define SKIP_UNLESS_SUPPORTED() static_cast<void>(0)
#endif

// The first and last inputs, then SplitMix64, returning the upper half of each result. The compiler can vectorise that.
struct Source
{
    std::uint64_t state;
    unsigned calls = 0;
    std::uint32_t operator()()
    {
        if (calls < 2)
            return calls++ == 0 ? 0u : 0xffff'ffffu;
        std::uint64_t z = (state += 0x9e37'79b9'7f4a'7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
        return static_cast<std::uint32_t>(z >> 32);
    }
};

// Each sampler with parameters, and the largest difference in ulp allowed with -ffast-math, where the batch and the single
// samples can use different functions. Otherwise there is none.
template <class S>
struct Case;

template <>
struct Case<ExponentialSampler>
{
    static constexpr ExponentialSampler sampler{0.7f};
    [[maybe_unused]] static constexpr double fast_ulp = 12;
};
template <>
struct Case<GumbelSampler>
{
    static constexpr GumbelSampler sampler{10.0f, 2.0f};
    [[maybe_unused]] static constexpr double fast_ulp = 12;
};
template <class Real>
struct Case<LognormalSampler<Real>>
{
    static constexpr LognormalSampler<Real> sampler{-1.0f, 0.5f};
    [[maybe_unused]] static constexpr double fast_ulp = sizeof(Real) == 8 ? 1 : 20;
};
template <class Real>
struct Case<WeibullSampler<Real>>
{
    static constexpr WeibullSampler<Real> sampler{1.5f, 4.0f};
    [[maybe_unused]] static constexpr double fast_ulp = 12;
};

template <class S>
struct VariateBatch : testing::Test {};
using Samplers = testing::Types<ExponentialSampler, GumbelSampler, LognormalSampler<double>, LognormalSampler<float>, WeibullSampler<double>, WeibullSampler<float>>;

} // namespace

TYPED_TEST_SUITE(VariateBatch, Samplers);

TYPED_TEST(VariateBatch, MatchesSingleDraws)
{
    SKIP_UNLESS_SUPPORTED();
    const TypeParam sampler = Case<TypeParam>::sampler;
#ifdef __FAST_MATH__
    constexpr double ulps = Case<TypeParam>::fast_ulp;
#else
    constexpr double ulps = 0;
#endif
    for (const std::size_t n : {0, 1, 2, 3, 7, 8, 9, 511, 512, 513, 100'000})
    {
        Source a{n}, b{n};
        constexpr float untouched = 123.0f;
        std::vector<float> out(n + 1, untouched);
        sampler.sample(std::span(out).first(n), a);
        for (std::size_t i = 0; i < n; ++i)
        {
            const float v = sampler(b);
            const double ulp = double(std::numeric_limits<float>::epsilon()) * std::abs(double(v));
            ASSERT_LE(std::abs(double(out[i]) - double(v)), ulps * ulp) << i << " of " << n;
        }
        EXPECT_EQ(out[n], untouched);
        EXPECT_EQ(a.state, b.state);
    }
}
