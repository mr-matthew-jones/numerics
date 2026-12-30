// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// The parameters of NormalSampler, and ExponentialSampler as a whole.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

#include <mmj/numerics/sampling/exponential.hpp>
#include <mmj/numerics/sampling/normal.hpp>
#include <mmj/numerics/transform/exponential.hpp>

using namespace mmj::numerics::sampling;
using mmj::numerics::transform::Exponential;

namespace {

// SplitMix64, returning two 32-bit halves.
struct SplitMix
{
    std::uint64_t state;
    std::array<std::uint32_t, 2> operator()()
    {
        std::uint64_t z = (state += 0x9e37'79b9'7f4a'7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
        z ^= z >> 31;
        return {static_cast<std::uint32_t>(z), static_cast<std::uint32_t>(z >> 32)};
    }
};

template <NormalMethod M, class R>
struct Case
{
    using Sampler = NormalSampler<M, R>;
};
using Cases = testing::Types<Case<NormalMethod::InverseCdf, double>, Case<NormalMethod::InverseCdf, float>,
                             Case<NormalMethod::PolarModified, double>, Case<NormalMethod::PolarModified, float>,
                             Case<NormalMethod::PolarClassical, double>, Case<NormalMethod::PolarClassical, float>,
                             Case<NormalMethod::ConcentricModified, double>, Case<NormalMethod::ConcentricModified, float>,
                             Case<NormalMethod::ConcentricClassical, double>, Case<NormalMethod::ConcentricClassical, float>>;

template <class T>
struct NormalParameters : testing::Test {};

// mean + stddev z, allowing for one more rounding of each term, whether or not the compiler fuses them.
void expect_scaled(float v, float mean, float stddev, float z)
{
    const double product = double(stddev) * z, exact = mean + product;
    ASSERT_NEAR(v, exact, 0x1p-23 * (std::abs(product) + std::abs(exact)));
}

} // namespace

TYPED_TEST_SUITE(NormalParameters, Cases);

TYPED_TEST(NormalParameters, ScaleAndShiftTheStandardVariates)
{
    using Sampler = typename TypeParam::Sampler;
    const Sampler normal{5.0f, 2.5f};
    SplitMix a{1}, b{1};
    for (int i = 0; i < 10'000; ++i)
    {
        const NormalVariates v = normal(a), z = Sampler::canonical(b);
        ASSERT_NO_FATAL_FAILURE(expect_scaled(v.x, 5.0f, 2.5f, z.x));
        ASSERT_NO_FATAL_FAILURE(expect_scaled(v.y, 5.0f, 2.5f, z.y));
    }
    EXPECT_EQ(a.state, b.state);
}

TYPED_TEST(NormalParameters, EveryWayOfDrawingAgrees)
{
    using Sampler = typename TypeParam::Sampler;
    const Sampler normal{5.0f, 2.5f}, other{-1.0f, 7.0f};
    SplitMix a{2}, b{2}, c{2}, d{2};
    for (int i = 0; i < 1'000; ++i)
    {
        const NormalVariates v = normal(a), constructed = Sampler{normal.params()}(b), overridden = other(c, {5.0f, 2.5f});
        const std::array<float, 2> sized = normal.template sample<2>(d);
        ASSERT_EQ(constructed.x, v.x);
        ASSERT_EQ(constructed.y, v.y);
        ASSERT_EQ(overridden.x, v.x);
        ASSERT_EQ(overridden.y, v.y);
        ASSERT_EQ(sized[0], v.x);
        ASSERT_EQ(sized[1], v.y);
    }
    EXPECT_EQ(other.params(), (NormalParams{-1.0f, 7.0f})); // unchanged by the calls
}

// With the defaults, the arithmetic leaves the standard variate exactly as it is.
TEST(NormalSamplerParameters, DefaultsAreExact)
{
    using mmj::numerics::transform::Normal;
    SplitMix a{3}, b{3}, c{3};
    for (int i = 0; i < 100'000; ++i)
    {
        const NormalVariates v = NormalSampler<>{}(a);
        const auto [x, y] = b();
        ASSERT_EQ(v.x, Normal::transform(x));
        ASSERT_EQ(v.y, Normal::transform(y));
        const NormalVariates z = NormalSampler<>::canonical(c);
        ASSERT_EQ(z.x, v.x);
        ASSERT_EQ(z.y, v.y);
    }
}

// A static call can never be mistaken for one that uses the parameters: canonical() says what it gives, and
// nothing else that draws is static.
template <class Sampler>
concept StaticSample = requires(SplitMix& next) { Sampler::sample(next); } || requires(SplitMix& next) { Sampler::template sample<2>(next); };

TEST(Canonical, IgnoresTheParametersOfAnObject)
{
    static_assert(!StaticSample<NormalSampler<>> && !StaticSample<ExponentialSampler>);
    const NormalSampler<> normal{5.0f, 2.0f};
    const ExponentialSampler exponential{3.0f};
    SplitMix a{16}, b{16};
    EXPECT_EQ(normal.canonical(a).x, NormalSampler<>{}(b).x);
    EXPECT_EQ(exponential.canonical(a).y, ExponentialSampler{}(b).y);
}

TEST(NormalSamplerParameters, GettersAndDefaults)
{
    constexpr NormalSampler<> standard;
    static_assert(standard.mean() == 0.0f && standard.stddev() == 1.0f);
    constexpr NormalSampler<> normal{5.0f, 2.0f};
    static_assert(normal.mean() == 5.0f && normal.stddev() == 2.0f);
    static_assert(normal.params() == NormalParams{5.0f, 2.0f});
    static_assert(NormalSampler<>{normal.params()}.params() == normal.params());
    static_assert(NormalSampler<>{3.0f}.stddev() == 1.0f);
    static_assert(!std::is_convertible_v<float, NormalSampler<>>);

    SplitMix sm{4};
    const NormalVariates v = NormalSampler<>{5.0f, 0.0f}(sm);
    EXPECT_EQ(v.x, 5.0f);
    EXPECT_EQ(v.y, 5.0f);
}

TEST(ExponentialSampler, GettersAndDefaults)
{
    static_assert(ExponentialSampler{}.lambda() == 1.0f);
    constexpr ExponentialSampler exponential{3.0f};
    static_assert(exponential.lambda() == 3.0f); // as given, not 1 / (1/λ)
    static_assert(exponential.params() == ExponentialParams{3.0f});
    static_assert(ExponentialSampler{exponential.params()}.params() == exponential.params());
    static_assert(!std::is_convertible_v<float, ExponentialSampler>);
}

TEST(ExponentialSampler, EachVariateFromItsOwnSample)
{
    SplitMix a{5}, b{5}, c{5};
    for (int i = 0; i < 100'000; ++i)
    {
        const auto [x, y] = a();
        const ExponentialVariates standard = ExponentialSampler::canonical(b), half = ExponentialSampler{2.0f}(c);
        ASSERT_EQ(standard.x, Exponential::transform(x));
        ASSERT_EQ(standard.y, Exponential::transform(y));
        // A power of two adds no rounding.
        ASSERT_EQ(half.x, 0.5f * standard.x);
        ASSERT_EQ(half.y, 0.5f * standard.y);
    }
}

TEST(ExponentialSampler, Ends)
{
    const auto ends = [] { return std::array<std::uint32_t, 2>{0u, 0xffff'ffffu}; };
    const ExponentialVariates e = ExponentialSampler{0.5f}(ends);
    EXPECT_EQ(e.x, 0.0f);
    EXPECT_FLOAT_EQ(e.y, float(2 * 32 * std::log(2.0)));
}

TEST(ExponentialSampler, WithinTheStatedErrorOfDivision)
{
    for (const float lambda : {0.1f, 0.7f, 3.0f, 1e6f, 1e-6f})
    {
        const ExponentialSampler exponential{lambda};
        SplitMix z{7}, e{7};
        for (int i = 0; i < 20'000; ++i)
        {
            const double exact = double(ExponentialSampler::canonical(z).x) / lambda;
            const double ulp = std::ldexp(1.0, std::ilogb(exact) - 23);
            ASSERT_NEAR(exponential(e).x, exact, 1.51 * ulp) << lambda;
        }
    }
}

TEST(ExponentialSampler, EveryWayOfDrawingAgrees)
{
    const ExponentialSampler exponential{0.7f}, other{9.0f};
    for (const std::size_t n : {0, 1, 2, 7, 255, 256, 257, 1000})
    {
        SplitMix a{8}, b{8}, c{8}, d{8};
        constexpr ExponentialVariates untouched{123.0f, 456.0f};
        std::vector<ExponentialVariates> out(n + 1, untouched);
        exponential.sample(std::span(out).first(n), a);
        for (std::size_t i = 0; i < n; ++i)
        {
            const ExponentialVariates v = exponential(b), constructed = ExponentialSampler{exponential.params()}(c), overridden = other(d, {0.7f});
            ASSERT_EQ(out[i].x, v.x);
            ASSERT_EQ(out[i].y, v.y);
            ASSERT_EQ(constructed.x, v.x);
            ASSERT_EQ(constructed.y, v.y);
            ASSERT_EQ(overridden.x, v.x);
            ASSERT_EQ(overridden.y, v.y);
        }
        EXPECT_EQ(out[n].x, untouched.x);
        EXPECT_EQ(a.state, b.state);
    }
    EXPECT_EQ(other.lambda(), 9.0f);
}

TEST(ExponentialSampler, SizedMatchesPairs)
{
    const ExponentialSampler exponential{0.7f};
    SplitMix a{9}, b{9};
    const std::array<float, 3> v = exponential.sample<3>(a);
    const ExponentialVariates first = exponential(b), second = exponential(b);
    EXPECT_EQ(v[0], first.x);
    EXPECT_EQ(v[1], first.y);
    EXPECT_EQ(v[2], second.x);
    EXPECT_EQ(a.state, b.state);
}

TEST(ExponentialSampler, Moments)
{
    const ExponentialSampler exponential{4.0f};
    SplitMix sm{10};
    constexpr int n = 1'000'000;
    double m1 = 0, m2 = 0, xy = 0;
    for (int i = 0; i < n; ++i)
    {
        const ExponentialVariates e = exponential(sm);
        m1 += double(e.x) + e.y;
        m2 += double(e.x) * e.x + double(e.y) * e.y;
        xy += double(e.x) * e.y;
    }
    EXPECT_NEAR(m1 / (2.0 * n), 0.25, 0.002);
    EXPECT_NEAR(m2 / (2.0 * n), 0.125, 0.002);
    EXPECT_NEAR(xy / n, 0.0625, 0.001);
}
