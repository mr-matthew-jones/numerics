// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// The parameters of the samplers of normal, exponential, lognormal, Weibull and Gumbel variates as a whole, and what RandomSource accepts.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <span>
#include <type_traits>
#include <vector>

#include <mmj/numerics/sampling/exponential.hpp>
#include <mmj/numerics/sampling/gumbel.hpp>
#include <mmj/numerics/sampling/lognormal.hpp>
#include <mmj/numerics/sampling/normal.hpp>
#include <mmj/numerics/sampling/weibull.hpp>
#include <mmj/numerics/transform/exponential.hpp>
#include <mmj/numerics/transform/gumbel.hpp>
#include <mmj/numerics/transform/lognormal.hpp>

using namespace mmj::numerics::sampling;
using mmj::numerics::transform::Exponential;

namespace {

// SplitMix64, returning the upper half of each result.
struct SplitMix
{
    std::uint64_t state;
    std::uint32_t operator()()
    {
        std::uint64_t z = (state += 0x9e37'79b9'7f4a'7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
        return static_cast<std::uint32_t>(z >> 32);
    }
};

template <NormalMethod M, class R>
struct Case
{
    using Sampler = NormalSampler2D<M, R>;
};
using Cases = testing::Types<Case<NormalMethod::InverseCDF, double>, Case<NormalMethod::InverseCDF, float>,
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
        const NormalVariates v = normal(a), constructed = Sampler{NormalParams{5.0f, 2.5f}}(b), overridden = other(c, {5.0f, 2.5f});
        const std::array<NormalVariates, 1> sized = normal.template sample<1>(d);
        ASSERT_EQ(constructed.x, v.x);
        ASSERT_EQ(constructed.y, v.y);
        ASSERT_EQ(overridden.x, v.x);
        ASSERT_EQ(overridden.y, v.y);
        ASSERT_EQ(sized[0].x, v.x);
        ASSERT_EQ(sized[0].y, v.y);
    }
    EXPECT_EQ(other.mean().x, -1.0f); // unchanged by the calls
    EXPECT_EQ(other.cholesky_factor().xx, 7.0f);
}

// With the defaults, the arithmetic leaves the standard variate exactly as it is.
TEST(NormalSampler2DParameters, DefaultsAreExact)
{
    using mmj::numerics::transform::Normal;
    SplitMix a{3}, b{3}, c{3};
    for (int i = 0; i < 100'000; ++i)
    {
        const NormalVariates v = NormalSampler2D<>{}(a);
        const std::uint32_t x = b(), y = b();
        ASSERT_EQ(v.x, Normal::transform(x));
        ASSERT_EQ(v.y, Normal::transform(y));
        const NormalVariates z = NormalSampler2D<>::canonical(c);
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
    static_assert(!StaticSample<NormalSampler<>> && !StaticSample<NormalSampler2D<>> && !StaticSample<NormalSampler3D<>> && !StaticSample<ExponentialSampler>);
    static_assert(!StaticSample<LognormalSampler<>> && !StaticSample<WeibullSampler<>> && !StaticSample<GumbelSampler>);
    const NormalSampler2D<> normal{5.0f, 2.0f};
    const ExponentialSampler exponential{3.0f};
    SplitMix a{16}, b{16};
    EXPECT_EQ(normal.canonical(a).x, NormalSampler2D<>{}(b).x);
    const NormalSampler3D<> normal3d{5.0f, 2.0f};
    EXPECT_EQ(normal3d.canonical(a).z, NormalSampler3D<>{}(b).z);
    EXPECT_EQ(exponential.canonical(a), ExponentialSampler{}(b));
    const LognormalSampler<> lognormal{5.0f, 2.0f};
    EXPECT_EQ(lognormal.canonical(a), LognormalSampler<>{}(b));
    const WeibullSampler<> weibull{5.0f, 2.0f};
    EXPECT_EQ(weibull.canonical(a), WeibullSampler<>{}(b));
    const GumbelSampler gumbel{5.0f, 2.0f};
    EXPECT_EQ(gumbel.canonical(a), GumbelSampler{}(b));
}

TEST(NormalSampler2DParameters, GettersAndDefaults)
{
    constexpr NormalSampler2D<> standard;
    static_assert(standard.mean().x == 0.0f && standard.mean().y == 0.0f && standard.cholesky_factor() == CholeskyFactor2D{} && !standard.has_covariance());
    constexpr NormalSampler2D<> normal{5.0f, 2.0f};
    static_assert(normal.mean().x == 5.0f && normal.mean().y == 5.0f && normal.cholesky_factor() == CholeskyFactor2D{2.0f, 0.0f, 2.0f});
    static_assert(NormalSampler2D<>{NormalParams{5.0f, 2.0f}}.cholesky_factor() == normal.cholesky_factor());
    static_assert(NormalSampler2D<>{3.0f}.cholesky_factor() == CholeskyFactor2D{});
    constexpr NormalSampler2D<> around{{1.0f, 2.0f}, 0.5f};
    static_assert(around.mean().x == 1.0f && around.mean().y == 2.0f && !around.has_covariance());
    constexpr NormalSampler2D<> sheared{{1.0f, 2.0f}, CholeskyFactor2D{1.0f, 2.0f, 3.0f}};
    static_assert(sheared.has_covariance() && sheared.cholesky_factor() == CholeskyFactor2D{1.0f, 2.0f, 3.0f});
    static_assert(LinearTransform2D::from_columns({1.0f, 3.0f}, {2.0f, 4.0f}) == LinearTransform2D{1.0f, 2.0f, 3.0f, 4.0f});
    static_assert(!std::is_convertible_v<float, NormalSampler2D<>>);

    SplitMix sm{4};
    const NormalVariates v = NormalSampler2D<>{5.0f, 0.0f}(sm);
    EXPECT_EQ(v.x, 5.0f);
    EXPECT_EQ(v.y, 5.0f);
}

// ---- NormalSampler, one variate at a time ----

template <class T>
struct NormalSingle : testing::Test {};
using Reals = testing::Types<double, float>;
TYPED_TEST_SUITE(NormalSingle, Reals);

TYPED_TEST(NormalSingle, OneVariateFromEachSample)
{
    using mmj::numerics::transform::Normal;
    using Sampler = NormalSampler<TypeParam>;
    SplitMix a{20}, b{20}, c{20}, d{20};
    for (int i = 0; i < 100'000; ++i)
    {
        const float z = Sampler::canonical(a);
        ASSERT_EQ(z, Normal::quantile<TypeParam>(b()));
        ASSERT_EQ(Sampler{}(c), z);
        ASSERT_NO_FATAL_FAILURE(expect_scaled(Sampler{5.0f, 2.5f}(d), 5.0f, 2.5f, z));
    }
}

// Two calls give what NormalSampler2D gives by the same method.
TYPED_TEST(NormalSingle, MatchesThe2DSampler)
{
    const NormalSampler<TypeParam> one{5.0f, 2.5f};
    const NormalSampler2D<NormalMethod::InverseCDF, TypeParam> two{NormalParams{5.0f, 2.5f}};
    SplitMix a{21}, b{21};
    for (int i = 0; i < 1'000; ++i)
    {
        const NormalVariates v = two(a);
        ASSERT_EQ(one(b), v.x);
        ASSERT_EQ(one(b), v.y);
    }
    EXPECT_EQ(a.state, b.state);
}

TYPED_TEST(NormalSingle, EveryWayOfDrawingAgrees)
{
    const NormalSampler<TypeParam> normal{5.0f, 2.5f}, other{-1.0f, 7.0f};
    for (const std::size_t n : {0, 1, 2, 7, 511, 512, 513, 2000})
    {
        SplitMix a{22}, b{22}, c{22};
        constexpr float untouched = 123.0f;
        std::vector<float> out(n + 1, untouched);
        normal.sample(std::span(out).first(n), a);
        for (std::size_t i = 0; i < n; ++i)
        {
            const float v = normal(b);
            ASSERT_EQ(out[i], v);
            ASSERT_EQ(other(c, {5.0f, 2.5f}), v);
        }
        EXPECT_EQ(out[n], untouched);
        EXPECT_EQ(a.state, b.state);
    }
    SplitMix a{23}, b{23};
    for (const float v : normal.template sample<3>(a))
        EXPECT_EQ(v, normal(b));
    EXPECT_EQ(a.state, b.state);
}

TEST(NormalSampler, GettersAndDefaults)
{
    static_assert(NormalSampler<>{}.params() == NormalParams{0.0f, 1.0f});
    static_assert(std::is_same_v<NormalSampler<>, NormalSampler<double>>);
    constexpr NormalSampler<> normal{5.0f, 2.0f};
    static_assert(normal.mean() == 5.0f && normal.stddev() == 2.0f);
    static_assert(NormalSampler<>{normal.params()}.params() == normal.params());
    static_assert(!std::is_convertible_v<float, NormalSampler<>>);
}

// ---- NormalSampler3D ----

template <class T>
struct Normal3D : testing::Test {};
TYPED_TEST_SUITE(Normal3D, Reals);

// Each coordinate comes from one value: x from the first, y from the second and z from the third.
TYPED_TEST(Normal3D, OneVariateFromEachSample)
{
    using mmj::numerics::transform::Normal;
    using Sampler = NormalSampler3D<TypeParam>;
    SplitMix a{24}, b{24}, c{24}, d{24};
    for (int i = 0; i < 100'000; ++i)
    {
        const NormalVariates3D s = Sampler::canonical(a);
        ASSERT_EQ(s.x, Normal::quantile<TypeParam>(b()));
        ASSERT_EQ(s.y, Normal::quantile<TypeParam>(b()));
        ASSERT_EQ(s.z, Normal::quantile<TypeParam>(b()));
        const NormalVariates3D same = Sampler{}(c); // the defaults change nothing
        ASSERT_EQ(same.x, s.x);
        ASSERT_EQ(same.y, s.y);
        ASSERT_EQ(same.z, s.z);
        const NormalVariates3D v = Sampler{5.0f, 2.5f}(d);
        ASSERT_NO_FATAL_FAILURE(expect_scaled(v.x, 5.0f, 2.5f, s.x));
        ASSERT_NO_FATAL_FAILURE(expect_scaled(v.y, 5.0f, 2.5f, s.y));
        ASSERT_NO_FATAL_FAILURE(expect_scaled(v.z, 5.0f, 2.5f, s.z));
    }
    EXPECT_EQ(a.state, b.state);
    EXPECT_EQ(a.state, c.state);
    EXPECT_EQ(a.state, d.state);
}

// Three calls of NormalSampler with the same parameters give the same point.
TYPED_TEST(Normal3D, MatchesTheSingleSampler)
{
    const NormalSampler3D<TypeParam> three{5.0f, 2.5f};
    const NormalSampler<TypeParam> one{5.0f, 2.5f};
    SplitMix a{25}, b{25};
    for (int i = 0; i < 1'000; ++i)
    {
        const NormalVariates3D v = three(a);
        ASSERT_EQ(one(b), v.x);
        ASSERT_EQ(one(b), v.y);
        ASSERT_EQ(one(b), v.z);
    }
    EXPECT_EQ(a.state, b.state);
}

TYPED_TEST(Normal3D, EveryWayOfDrawingAgrees)
{
    const NormalSampler3D<TypeParam> normal{5.0f, 2.5f}, other{-1.0f, 7.0f};
    SplitMix a{26}, b{26}, c{26};
    static_assert(std::is_same_v<decltype(normal.template sample<4>(a)), std::array<NormalVariates3D, 4>>);
    for (int i = 0; i < 1'000; ++i)
        for (const NormalVariates3D& v : normal.template sample<4>(a))
        {
            const NormalVariates3D single = normal(b), overridden = other(c, {5.0f, 2.5f});
            ASSERT_EQ(v.x, single.x);
            ASSERT_EQ(v.y, single.y);
            ASSERT_EQ(v.z, single.z);
            ASSERT_EQ(v.x, overridden.x);
            ASSERT_EQ(v.y, overridden.y);
            ASSERT_EQ(v.z, overridden.z);
        }
    EXPECT_EQ(a.state, b.state);
    EXPECT_EQ(other.mean().x, -1.0f); // unchanged by the calls
    EXPECT_EQ(other.cholesky_factor().xx, 7.0f);
}

// The first and last values give the ends of the range, which are finite.
TYPED_TEST(Normal3D, Ends)
{
    unsigned calls = 0;
    const std::uint32_t values[] = {0u, 0x8000'0000u, 0xffff'ffffu};
    const NormalVariates3D v = NormalSampler3D<TypeParam>::canonical([&] { return values[calls++]; });
    EXPECT_EQ(calls, 3u);
    EXPECT_NEAR(v.x, -6.34f, 0.01f);
    EXPECT_NEAR(v.y, 0.0f, 1e-6f);
    EXPECT_NEAR(v.z, 6.34f, 0.2f);
}

// The mean and the covariance of the coordinates, and the share of the points inside each sphere around the mean.
TYPED_TEST(Normal3D, HasThe3DNormalDistribution)
{
    constexpr int count = 1'000'000;
    const NormalSampler3D<TypeParam> normal{2.0f, 0.5f};
    SplitMix next{27};
    double sum[3]{}, products[3][3]{};
    int inside[3]{};
    for (int i = 0; i < count; ++i)
    {
        const NormalVariates3D v = normal(next);
        const double s[] = {(double(v.x) - 2.0) / 0.5, (double(v.y) - 2.0) / 0.5, (double(v.z) - 2.0) / 0.5};
        for (int j = 0; j < 3; ++j)
        {
            sum[j] += s[j];
            for (int k = 0; k < 3; ++k)
                products[j][k] += s[j] * s[k];
        }
        const double r = std::hypot(s[0], s[1], s[2]);
        for (int j = 0; j < 3; ++j)
            inside[j] += r < j + 1;
    }
    // Each bound is at least five standard errors, which are at most 1.5e-3.
    for (int j = 0; j < 3; ++j)
    {
        EXPECT_NEAR(sum[j] / count, 0.0, 5e-3);
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(products[j][k] / count, j == k ? 1.0 : 0.0, 7.5e-3) << j << ", " << k;
        const double r = j + 1;
        const double expected = std::erf(r / std::sqrt(2.0)) - std::sqrt(2.0 / std::acos(-1.0)) * r * std::exp(-r * r / 2);
        EXPECT_NEAR(double(inside[j]) / count, expected, 2.5e-3) << "radius " << r;
    }
}

TEST(NormalSampler3D, GettersAndDefaults)
{
    static_assert(NormalSampler3D<>{}.mean().z == 0.0f && NormalSampler3D<>{}.cholesky_factor() == CholeskyFactor3D{} && !NormalSampler3D<>{}.has_covariance());
    static_assert(std::is_same_v<NormalSampler3D<>, NormalSampler3D<double>>);
    static_assert(sizeof(NormalVariates3D) == 3 * sizeof(float));
    constexpr NormalSampler3D<> normal{5.0f, 2.0f};
    static_assert(normal.mean().x == 5.0f && normal.mean().y == 5.0f && normal.mean().z == 5.0f);
    static_assert(normal.cholesky_factor() == CholeskyFactor3D{.xx = 2.0f, .yy = 2.0f, .zz = 2.0f});
    static_assert(NormalSampler3D<>{NormalParams{5.0f, 2.0f}}.cholesky_factor() == normal.cholesky_factor());
    static_assert(NormalSampler3D<>{3.0f}.cholesky_factor() == CholeskyFactor3D{});
    constexpr NormalSampler3D<> around{{1.0f, 2.0f, 3.0f}, 0.5f};
    static_assert(around.mean().x == 1.0f && around.mean().y == 2.0f && around.mean().z == 3.0f && !around.has_covariance());
    constexpr NormalSampler3D<> sheared{{1.0f, 2.0f, 3.0f}, CholeskyFactor3D{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}};
    static_assert(sheared.has_covariance() && sheared.cholesky_factor() == CholeskyFactor3D{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    static_assert(LinearTransform3D::from_columns({1.0f, 4.0f, 7.0f}, {2.0f, 5.0f, 8.0f}, {3.0f, 6.0f, 9.0f}) ==
                  LinearTransform3D{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f});
    static_assert(!std::is_convertible_v<float, NormalSampler3D<>>);

    SplitMix sm{28};
    const NormalVariates3D v = NormalSampler3D<>{5.0f, 0.0f}(sm);
    EXPECT_EQ(v.x, 5.0f);
    EXPECT_EQ(v.y, 5.0f);
    EXPECT_EQ(v.z, 5.0f);
}

// ---- The covariance of the 2D and 3D samplers ----

namespace {

// L·Lᵀ against the covariance, relative to the standard deviations.
void expect_factor(const Covariance2D& c, const CholeskyFactor2D& l, double tolerance)
{
    const double sx = std::sqrt(double(c.xx)), sy = std::sqrt(double(c.yy));
    EXPECT_GE(l.xx, 0.0f);
    EXPECT_GE(l.yy, 0.0f);
    EXPECT_NEAR(double(l.xx) * l.xx, c.xx, tolerance * sx * sx);
    EXPECT_NEAR(double(l.yx) * l.xx, c.xy, tolerance * sx * sy);
    EXPECT_NEAR(double(l.yx) * l.yx + double(l.yy) * l.yy, c.yy, tolerance * sy * sy);
}

// yz comes from what is left after the first column. For a nearly singular matrix, rounding by 2⁻²⁴ can change that by about 2⁻¹².
void expect_factor(const Covariance3D& c, const CholeskyFactor3D& l, double tolerance)
{
    expect_factor(Covariance2D{c.xx, c.xy, c.yy}, CholeskyFactor2D{l.xx, l.yx, l.yy}, tolerance);
    const double sx = std::sqrt(double(c.xx)), sy = std::sqrt(double(c.yy)), sz = std::sqrt(double(c.zz));
    EXPECT_GE(l.zz, 0.0f);
    EXPECT_NEAR(double(l.zx) * l.xx, c.xz, tolerance * sx * sz);
    EXPECT_NEAR(double(l.zx) * l.yx + double(l.zy) * l.yy, c.yz, 1e-3 * sy * sz);
    EXPECT_NEAR(double(l.zx) * l.zx + double(l.zy) * l.zy + double(l.zz) * l.zz, c.zz, tolerance * sz * sz);
}

} // namespace

template <class T>
struct Covariance : testing::Test {};
TYPED_TEST_SUITE(Covariance, Reals);

TYPED_TEST(Covariance, FactorsKnownMatrices)
{
    using Sampler2D = NormalSampler2D<NormalMethod::InverseCDF, TypeParam>;
    using Sampler3D = NormalSampler3D<TypeParam>;
    // Matrices whose factors are whole numbers.
    EXPECT_EQ((Sampler2D{{}, Covariance2D{4.0f, 2.0f, 10.0f}}.cholesky_factor()), (CholeskyFactor2D{2.0f, 1.0f, 3.0f}));
    const CholeskyFactor3D l = Sampler3D{{}, Covariance3D{4.0f, 2.0f, -6.0f, 10.0f, 9.0f, 50.0f}}.cholesky_factor();
    EXPECT_FLOAT_EQ(l.xx, 2.0f);
    EXPECT_FLOAT_EQ(l.yx, 1.0f);
    EXPECT_FLOAT_EQ(l.yy, 3.0f);
    EXPECT_FLOAT_EQ(l.zx, -3.0f);
    EXPECT_FLOAT_EQ(l.zy, 4.0f);
    EXPECT_FLOAT_EQ(l.zz, 5.0f);
    EXPECT_EQ((Sampler3D{{}, Covariance3D{}}.cholesky_factor()), CholeskyFactor3D{});
}

// Random matrices A·Aᵀ, of rank 3, 2 and 1 and with very different scales, each rounded to float.
TYPED_TEST(Covariance, FactorsRandomMatrices)
{
    SplitMix next{30};
    for (int i = 0; i < 30'000; ++i)
    {
        const int rank = 1 + i % 3;
        double a[3][3]{};
        for (int row = 0; row < 3; ++row)
        {
            const double scale = std::exp2(double(next() % 41) - 20.0);
            for (int column = 0; column < rank; ++column)
                a[row][column] = scale * NormalSampler<>::canonical(next);
        }
        const auto dot = [&](int j, int k) { return static_cast<float>(a[j][0] * a[k][0] + a[j][1] * a[k][1] + a[j][2] * a[k][2]); };
        const Covariance3D c{dot(0, 0), dot(0, 1), dot(0, 2), dot(1, 1), dot(1, 2), dot(2, 2)};
        // Rounding a singular matrix can make it impossible by about as much.
        expect_factor(c, NormalSampler3D<TypeParam>{{}, c}.cholesky_factor(), 2e-6);
        const Covariance2D c2{c.xx, c.xy, c.yy};
        expect_factor(c2, NormalSampler2D<NormalMethod::InverseCDF, TypeParam>{{}, c2}.cholesky_factor(), 2e-6);
        ASSERT_FALSE(this->HasFailure()) << i;
    }
}

// Singular matrices whose pivots are exactly 0, in each position. No element may be infinite, NaN or invented.
TYPED_TEST(Covariance, FactorsFlatMatrices)
{
    using Sampler = NormalSampler3D<TypeParam>;
    EXPECT_EQ((Sampler{{}, Covariance3D{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}}.cholesky_factor()), (CholeskyFactor3D{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}));
    EXPECT_EQ((Sampler{{}, Covariance3D{0.0f, 0.0f, 0.0f, 4.0f, 0.0f, 9.0f}}.cholesky_factor()), (CholeskyFactor3D{0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 3.0f}));
    EXPECT_EQ((Sampler{{}, Covariance3D{4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 9.0f}}.cholesky_factor()), (CholeskyFactor3D{2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.0f}));
    EXPECT_EQ((Sampler{{}, Covariance3D{4.0f, 0.0f, 0.0f, 9.0f, 0.0f, 0.0f}}.cholesky_factor()), (CholeskyFactor3D{2.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f}));
    // Points on the line x = y = z, and on x = -y.
    EXPECT_EQ((Sampler{{}, Covariance3D{4.0f, 4.0f, 4.0f, 4.0f, 4.0f, 4.0f}}.cholesky_factor()), (CholeskyFactor3D{2.0f, 2.0f, 0.0f, 2.0f, 0.0f, 0.0f}));
    EXPECT_EQ((NormalSampler2D<NormalMethod::InverseCDF, TypeParam>{{}, Covariance2D{4.0f, -4.0f, 4.0f}}.cholesky_factor()), (CholeskyFactor2D{2.0f, -2.0f, 0.0f}));
}

TYPED_TEST(Covariance, ReducesKnownTransforms)
{
    using Sampler2D = NormalSampler2D<NormalMethod::InverseCDF, TypeParam>;
    using Sampler3D = NormalSampler3D<TypeParam>;
    EXPECT_EQ((Sampler2D{{}, LinearTransform2D{}}.cholesky_factor()), CholeskyFactor2D{});
    EXPECT_EQ((Sampler3D{{}, LinearTransform3D{}}.cholesky_factor()), CholeskyFactor3D{});
    EXPECT_TRUE((Sampler3D{{}, LinearTransform3D{}}.has_covariance()));
    // One that is triangular already does not change.
    EXPECT_EQ((Sampler2D{{}, LinearTransform2D{2.0f, 0.0f, 1.0f, 3.0f}}.cholesky_factor()), (CholeskyFactor2D{2.0f, 1.0f, 3.0f}));
    EXPECT_EQ((Sampler3D{{}, LinearTransform3D{2.0f, 0.0f, 0.0f, 1.0f, 3.0f, 0.0f, -3.0f, 4.0f, 5.0f}}.cholesky_factor()),
              (CholeskyFactor3D{2.0f, 1.0f, 3.0f, -3.0f, 4.0f, 5.0f}));
    // Swapping or reflecting the standard axes does not change the distribution.
    EXPECT_EQ((Sampler2D{{}, LinearTransform2D{0.0f, -2.0f, 3.0f, 1.0f}}.cholesky_factor()), (CholeskyFactor2D{2.0f, -1.0f, 3.0f}));
    EXPECT_EQ((Sampler3D{{}, LinearTransform3D{0.0f, 0.0f, 2.0f, 0.0f, 3.0f, 1.0f, -5.0f, 4.0f, -3.0f}}.cholesky_factor()),
              (CholeskyFactor3D{2.0f, 1.0f, 3.0f, -3.0f, 4.0f, 5.0f}));
    // Singular ones, with a zero row in each position, and all the points on a line. Nothing may be infinite, NaN or invented.
    EXPECT_EQ((Sampler3D{{}, LinearTransform3D{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}}.cholesky_factor()),
              (CholeskyFactor3D{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}));
    EXPECT_EQ((Sampler3D{{}, LinearTransform3D{0.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 3.0f, 0.0f, 0.0f}}.cholesky_factor()),
              (CholeskyFactor3D{0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 3.0f}));
    EXPECT_EQ((Sampler3D{{}, LinearTransform3D{2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.0f, 0.0f}}.cholesky_factor()),
              (CholeskyFactor3D{2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.0f}));
    EXPECT_EQ((Sampler3D{{}, LinearTransform3D{0.0f, 2.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 2.0f, 0.0f}}.cholesky_factor()),
              (CholeskyFactor3D{2.0f, 2.0f, 0.0f, 2.0f, 0.0f, 0.0f}));
    EXPECT_EQ((Sampler2D{{}, LinearTransform2D{0.0f, 0.0f, 0.0f, -2.0f}}.cholesky_factor()), (CholeskyFactor2D{0.0f, 0.0f, 2.0f}));
    // The squares of these are out of the range of float.
    EXPECT_EQ((Sampler3D{{}, LinearTransform3D{.xx = 0x1p100f, .yy = 0x1p-100f, .zz = -0x1p-120f}}.cholesky_factor()),
              (CholeskyFactor3D{.xx = 0x1p100f, .yy = 0x1p-100f, .zz = 0x1p-120f}));
}

// L·Lᵀ = A·Aᵀ, for random matrices of rank 3, 2 and 1, some of them nearly singular, with rows of very different sizes.
TYPED_TEST(Covariance, ReducesRandomTransforms)
{
    SplitMix next{40};
    for (int i = 0; i < 30'000; ++i)
    {
        const int rank = 1 + i % 3;
        double basis[3][3], a[3][3]{};
        for (auto& row : basis)
            for (double& v : row)
                v = NormalSampler<>::canonical(next);
        for (int row = 0; row < 3; ++row)
        {
            const double scale = std::exp2(double(next() % 41) - 20.0);
            for (int k = 0; k < 3; ++k)
            {
                const double weight = NormalSampler<>::canonical(next) * (k < rank ? 1.0 : i % 2 ? 1e-5 : 0.0);
                for (int column = 0; column < 3; ++column)
                    a[row][column] += scale * weight * basis[k][column];
            }
            for (double& v : a[row])
                v = float(v);
        }
        const auto f = [&](int j, int k) { return static_cast<float>(a[j][k]); };
        const auto exact = [&](int j, int k, int columns) {
            double sum = 0;
            for (int c = 0; c < columns; ++c)
                sum += a[j][c] * a[k][c];
            return sum;
        };
        // Relative to the standard deviations. Every element is as precise as float allows, even for singular matrices.
        const auto check = [](double got, double want, double sj, double sk) { EXPECT_NEAR(got, want, 1e-6 * sj * sk); };

        const CholeskyFactor3D l = NormalSampler3D<TypeParam>{{}, LinearTransform3D{f(0, 0), f(0, 1), f(0, 2), f(1, 0), f(1, 1), f(1, 2), f(2, 0), f(2, 1), f(2, 2)}}.cholesky_factor();
        const double m[3][3] = {{l.xx, 0, 0}, {l.yx, l.yy, 0}, {l.zx, l.zy, l.zz}};
        const CholeskyFactor2D l2 = NormalSampler2D<NormalMethod::InverseCDF, TypeParam>{{}, LinearTransform2D{f(0, 0), f(0, 1), f(1, 0), f(1, 1)}}.cholesky_factor();
        const double m2[2][2] = {{l2.xx, 0}, {l2.yx, l2.yy}};
        for (int j = 0; j < 3; ++j)
        {
            EXPECT_GE(m[j][j], 0.0);
            for (int k = 0; k <= j; ++k)
            {
                check(m[j][0] * m[k][0] + m[j][1] * m[k][1] + m[j][2] * m[k][2], exact(j, k, 3), std::sqrt(exact(j, j, 3)), std::sqrt(exact(k, k, 3)));
                if (j < 2)
                    check(m2[j][0] * m2[k][0] + m2[j][1] * m2[k][1], exact(j, k, 2), std::sqrt(exact(j, j, 2)), std::sqrt(exact(k, k, 2)));
            }
        }
        ASSERT_FALSE(this->HasFailure()) << i;
    }
}

// A thin splat, turned so that it is not along the axes. Its thickness, 1/10000 of its width, is lost in a covariance in float, but not here.
TYPED_TEST(Covariance, KeepsAThinSplat)
{
    const double c = 0.6, s = 0.8, thin = 1e-4;
    const NormalSampler2D<NormalMethod::InverseCDF, TypeParam> splat{{}, LinearTransform2D::from_columns({float(c), float(s)}, {float(-s * thin), float(c * thin)})};
    const CholeskyFactor2D l = splat.cholesky_factor();
    EXPECT_NEAR(double(l.xx) * l.yy, thin, 2e-3 * thin); // the determinant, the product of the two scales
}

// mean + L·v, for the standard point v of the same method.
TYPED_TEST(NormalParameters, CovarianceMultipliesTheStandardPoint)
{
    using Sampler = typename TypeParam::Sampler;
    const Sampler normal{{5.0f, -3.0f}, Covariance2D{4.0f, -3.0f, 9.0f}};
    const CholeskyFactor2D l = normal.cholesky_factor();
    ASSERT_TRUE(normal.has_covariance());
    SplitMix a{31}, b{31}, c{31}, d{31};
    const Sampler factored{normal.mean(), l};
    for (int i = 0; i < 10'000; ++i)
    {
        const NormalVariates v = normal(a), z = Sampler::canonical(b), same = factored(c), sized = normal.template sample<1>(d)[0];
        ASSERT_NEAR(v.x, 5.0 + double(l.xx) * z.x, 4e-6);
        ASSERT_NEAR(v.y, -3.0 + double(l.yx) * z.x + double(l.yy) * z.y, 6e-6);
        ASSERT_EQ(same.x, v.x);
        ASSERT_EQ(same.y, v.y);
        ASSERT_EQ(sized.x, v.x);
        ASSERT_EQ(sized.y, v.y);
    }
    EXPECT_EQ(a.state, b.state);
    // Parameters for one call replace the covariance too.
    const NormalVariates once = normal(a, {1.0f, 2.0f}), other = Sampler{1.0f, 2.0f}(b);
    EXPECT_EQ(once.x, other.x);
    EXPECT_EQ(once.y, other.y);
}

TYPED_TEST(Normal3D, CovarianceMultipliesTheStandardPoint)
{
    using Sampler = NormalSampler3D<TypeParam>;
    const Sampler normal{{5.0f, -3.0f, 1.0f}, Covariance3D{4.0f, 2.0f, -6.0f, 10.0f, 9.0f, 50.0f}};
    const CholeskyFactor3D l = normal.cholesky_factor();
    ASSERT_TRUE(normal.has_covariance());
    SplitMix a{32}, b{32}, c{32}, d{32};
    const Sampler factored{normal.mean(), l};
    for (int i = 0; i < 10'000; ++i)
    {
        const NormalVariates3D v = normal(a), s = Sampler::canonical(b), same = factored(c), sized = normal.template sample<1>(d)[0];
        ASSERT_NEAR(v.x, 5.0 + double(l.xx) * s.x, 4e-6);
        ASSERT_NEAR(v.y, -3.0 + double(l.yx) * s.x + double(l.yy) * s.y, 8e-6);
        ASSERT_NEAR(v.z, 1.0 + double(l.zx) * s.x + double(l.zy) * s.y + double(l.zz) * s.z, 2e-5);
        ASSERT_EQ(same.x, v.x);
        ASSERT_EQ(same.y, v.y);
        ASSERT_EQ(same.z, v.z);
        ASSERT_EQ(sized.x, v.x);
        ASSERT_EQ(sized.y, v.y);
        ASSERT_EQ(sized.z, v.z);
    }
    EXPECT_EQ(a.state, b.state);
    const NormalVariates3D once = normal(a, {1.0f, 2.0f}), other = Sampler{1.0f, 2.0f}(b);
    EXPECT_EQ(once.x, other.x);
    EXPECT_EQ(once.y, other.y);
    EXPECT_EQ(once.z, other.z);
}

// The matrix of a covariance that is σ² times the identity gives the same points as the branch that skips it.
TYPED_TEST(Normal3D, BothBranchesAgree)
{
    const NormalSampler3D<TypeParam> skipped{{1.0f, 2.0f, 3.0f}, 2.5f};
    const NormalSampler3D<TypeParam> multiplied{{1.0f, 2.0f, 3.0f}, Covariance3D{.xx = 6.25f, .yy = 6.25f, .zz = 6.25f}};
    SplitMix a{33}, b{33};
    for (int i = 0; i < 10'000; ++i)
    {
        const NormalVariates3D v = skipped(a), w = multiplied(b);
        ASSERT_EQ(v.x, w.x);
        ASSERT_EQ(v.y, w.y);
        ASSERT_EQ(v.z, w.z);
    }
}

// The mean and the covariance of many points are those that were asked for.
TYPED_TEST(NormalParameters, PointsHaveTheCovariance)
{
    constexpr int count = 1'000'000;
    const typename TypeParam::Sampler normal{{5.0f, -3.0f}, Covariance2D{4.0f, -3.0f, 9.0f}};
    SplitMix next{34};
    double x = 0, y = 0, xx = 0, xy = 0, yy = 0;
    for (int i = 0; i < count; ++i)
    {
        const NormalVariates v = normal(next);
        const double dx = double(v.x) - 5.0, dy = double(v.y) + 3.0;
        x += dx, y += dy, xx += dx * dx, xy += dx * dy, yy += dy * dy;
    }
    // Five standard errors, from Var(products) = Cxx Cyy + Cxy².
    EXPECT_NEAR(x / count, 0.0, 0.010);
    EXPECT_NEAR(y / count, 0.0, 0.015);
    EXPECT_NEAR(xx / count, 4.0, 0.029);
    EXPECT_NEAR(xy / count, -3.0, 0.034);
    EXPECT_NEAR(yy / count, 9.0, 0.064);
}

TYPED_TEST(Normal3D, PointsHaveTheCovariance)
{
    constexpr int count = 1'000'000;
    const double c[3][3] = {{4, 2, -6}, {2, 10, 9}, {-6, 9, 50}};
    const NormalSampler3D<TypeParam> normal{{5.0f, -3.0f, 1.0f}, Covariance3D{4.0f, 2.0f, -6.0f, 10.0f, 9.0f, 50.0f}};
    SplitMix next{35};
    double sum[3]{}, products[3][3]{};
    for (int i = 0; i < count; ++i)
    {
        const NormalVariates3D v = normal(next);
        const double d[] = {double(v.x) - 5.0, double(v.y) + 3.0, double(v.z) - 1.0};
        for (int j = 0; j < 3; ++j)
        {
            sum[j] += d[j];
            for (int k = 0; k < 3; ++k)
                products[j][k] += d[j] * d[k];
        }
    }
    for (int j = 0; j < 3; ++j)
    {
        EXPECT_NEAR(sum[j] / count, 0.0, 5e-3 * std::sqrt(c[j][j]));
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(products[j][k] / count, c[j][k], 5e-3 * std::sqrt(c[j][j] * c[k][k] + c[j][k] * c[j][k])) << j << ", " << k;
    }
}

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST
TEST(CovarianceDeathTest, RejectsImpossibleMatrices)
{
    EXPECT_DEATH((NormalSampler2D<>{{}, Covariance2D{1.0f, 1.1f, 1.0f}}), "semidefinite");
    EXPECT_DEATH((NormalSampler2D<>{{}, Covariance2D{0.0f, 0.1f, 1.0f}}), "semidefinite");
    EXPECT_DEATH((NormalSampler2D<>{{}, Covariance2D{-1.0f, 0.0f, 1.0f}}), "");
    // Each pair of coordinates is possible, but not all three together.
    EXPECT_DEATH((NormalSampler3D<>{{}, Covariance3D{1.0f, 0.9f, 0.9f, 1.0f, -0.9f, 1.0f}}), "semidefinite");
}
#endif

// ---- ExponentialSampler ----

TEST(ExponentialSampler, GettersAndDefaults)
{
    static_assert(ExponentialSampler{}.lambda() == 1.0f);
    constexpr ExponentialSampler exponential{3.0f};
    static_assert(exponential.lambda() == 3.0f); // as given, not 1 / (1/λ)
    static_assert(exponential.params() == ExponentialParams{3.0f});
    static_assert(ExponentialSampler{exponential.params()}.params() == exponential.params());
    static_assert(!std::is_convertible_v<float, ExponentialSampler>);
}

TEST(ExponentialSampler, OneVariateFromEachSample)
{
    SplitMix a{5}, b{5}, c{5};
    for (int i = 0; i < 100'000; ++i)
    {
        const float standard = ExponentialSampler::canonical(b);
        ASSERT_EQ(standard, Exponential::transform(a()));
        // A power of two adds no rounding.
        ASSERT_EQ(ExponentialSampler{2.0f}(c), 0.5f * standard);
    }
}

TEST(ExponentialSampler, Ends)
{
    const ExponentialSampler exponential{0.5f};
    EXPECT_EQ(exponential([] { return 0u; }), 0.0f);
    EXPECT_FLOAT_EQ(exponential([] { return 0xffff'ffffu; }), float(2 * 32 * std::log(2.0)));
}

TEST(ExponentialSampler, WithinTheStatedErrorOfDivision)
{
    for (const float lambda : {0.1f, 0.7f, 3.0f, 1e6f, 1e-6f})
    {
        const ExponentialSampler exponential{lambda};
        SplitMix z{7}, e{7};
        for (int i = 0; i < 20'000; ++i)
        {
            const double exact = double(ExponentialSampler::canonical(z)) / lambda;
            const double ulp = std::ldexp(1.0, std::ilogb(exact) - 23);
            ASSERT_NEAR(exponential(e), exact, 1.51 * ulp) << lambda;
        }
    }
}

TEST(ExponentialSampler, EveryWayOfDrawingAgrees)
{
    const ExponentialSampler exponential{0.7f}, other{9.0f};
    for (const std::size_t n : {0, 1, 2, 7, 511, 512, 513, 2000})
    {
        SplitMix a{8}, b{8}, c{8}, d{8};
        constexpr float untouched = 123.0f;
        std::vector<float> out(n + 1, untouched);
        exponential.sample(std::span(out).first(n), a);
        for (std::size_t i = 0; i < n; ++i)
        {
            const float v = exponential(b);
            ASSERT_EQ(out[i], v);
            ASSERT_EQ(ExponentialSampler{exponential.params()}(c), v);
            ASSERT_EQ(other(d, {0.7f}), v);
        }
        EXPECT_EQ(out[n], untouched);
        EXPECT_EQ(a.state, b.state);
    }
    EXPECT_EQ(other.lambda(), 9.0f);
}

TEST(ExponentialSampler, SizedMatchesSingleDraws)
{
    const ExponentialSampler exponential{0.7f};
    SplitMix a{9}, b{9};
    for (const float v : exponential.sample<3>(a))
        EXPECT_EQ(v, exponential(b));
    EXPECT_EQ(a.state, b.state);
}

TEST(ExponentialSampler, Moments)
{
    const ExponentialSampler exponential{4.0f};
    SplitMix sm{10};
    constexpr int n = 2'000'000;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < n; ++i)
    {
        const double e = exponential(sm);
        m1 += e;
        m2 += e * e;
    }
    EXPECT_NEAR(m1 / n, 0.25, 0.002);
    EXPECT_NEAR(m2 / n, 0.125, 0.002);
}

// ---- LognormalSampler ----

template <class T>
struct LognormalSingle : testing::Test {};
TYPED_TEST_SUITE(LognormalSingle, Reals);

TYPED_TEST(LognormalSingle, OneVariateFromEachSample)
{
    using mmj::numerics::transform::Lognormal;
    using Sampler = LognormalSampler<TypeParam>;
    SplitMix a{30}, b{30}, c{30};
    for (int i = 0; i < 100'000; ++i)
    {
        const float z = Sampler::canonical(a);
        ASSERT_EQ(z, Lognormal::quantile<TypeParam>(b()));
        ASSERT_EQ(Sampler{}(c), z); // with the defaults, the arithmetic changes nothing
    }
}

// exp(mean + stddev z), for the z of the normal sampler. In double, the result is the exact one rounded, or next to it.
TYPED_TEST(LognormalSingle, IsTheExponentialOfTheNormalVariate)
{
    using mmj::numerics::transform::Normal;
    constexpr bool wide = std::is_same_v<TypeParam, double>;
    for (const LognormalParams p : {LognormalParams{-1.0f, 0.5f}, {3.0f, 2.0f}, {0.1f, 0.01f}, {-20.0f, 3.0f}})
    {
        const LognormalSampler<TypeParam> lognormal{p};
        SplitMix a{31}, b{31};
        for (int i = 0; i < 20'000; ++i)
        {
            const double z = Normal::unrounded<double>(b()), exact = std::exp(double(p.mean) + double(p.stddev) * z);
            // In float, z can be 6 ulp off, and rounding mean + stddev z adds to that. The exponential makes both relative errors.
            const double ulp = std::ldexp(1.0, std::ilogb(exact) - 23), size = std::abs(p.mean) + 7 * std::abs(p.stddev * z);
            ASSERT_NEAR(lognormal(a), exact, (wide ? 0.51 : 2.0 + size) * ulp) << p.mean << ' ' << p.stddev << ' ' << z;
        }
    }
}

TYPED_TEST(LognormalSingle, EveryWayOfDrawingAgrees)
{
    const LognormalSampler<TypeParam> lognormal{-1.0f, 0.5f}, other{2.0f, 7.0f};
    for (const std::size_t n : {0, 1, 2, 7, 511, 512, 513, 2000})
    {
        SplitMix a{32}, b{32}, c{32};
        constexpr float untouched = 123.0f;
        std::vector<float> out(n + 1, untouched);
        lognormal.sample(std::span(out).first(n), a);
        for (std::size_t i = 0; i < n; ++i)
        {
            const float v = lognormal(b);
            ASSERT_EQ(out[i], v);
            ASSERT_EQ(other(c, {-1.0f, 0.5f}), v);
        }
        EXPECT_EQ(out[n], untouched);
        EXPECT_EQ(a.state, b.state);
    }
    SplitMix a{33}, b{33};
    for (const float v : lognormal.template sample<3>(a))
        EXPECT_EQ(v, lognormal(b));
    EXPECT_EQ(a.state, b.state);
    EXPECT_EQ(other.params(), (LognormalParams{2.0f, 7.0f})); // unchanged by the calls
}

TEST(LognormalSampler, GettersAndDefaults)
{
    static_assert(LognormalSampler<>{}.params() == LognormalParams{0.0f, 1.0f});
    static_assert(std::is_same_v<LognormalSampler<>, LognormalSampler<double>>);
    constexpr LognormalSampler<> lognormal{5.0f, 2.0f};
    static_assert(lognormal.mean() == 5.0f && lognormal.stddev() == 2.0f);
    static_assert(LognormalSampler<>{lognormal.params()}.params() == lognormal.params());
    static_assert(LognormalSampler<>{3.0f}.stddev() == 1.0f);
    static_assert(!std::is_convertible_v<float, LognormalSampler<>>);
    // The defaults are those of the C++ standard library.
    const std::lognormal_distribution<float> standard;
    EXPECT_EQ(LognormalSampler<>{}.mean(), standard.m());
    EXPECT_EQ(LognormalSampler<>{}.stddev(), standard.s());

    SplitMix sm{34};
    const LognormalSampler<> constant{2.0f, 0.0f};
    EXPECT_FLOAT_EQ(constant(sm), std::exp(2.0f));
}

TEST(LognormalSampler, Ends)
{
    const LognormalSampler<> lognormal{0.0f, 3.0f};
    const float smallest = lognormal([] { return 0u; }), largest = lognormal([] { return 0xffff'ffffu; });
    EXPECT_GT(smallest, 0.0f);
    EXPECT_TRUE(std::isfinite(largest));
    EXPECT_FLOAT_EQ(smallest * largest, 1.0f); // because the normal variates are symmetric
}

TEST(LognormalSampler, Moments)
{
    const LognormalSampler<> lognormal{-1.0f, 0.5f};
    SplitMix sm{35};
    constexpr int n = 2'000'000;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < n; ++i)
    {
        const double v = lognormal(sm);
        m1 += v;
        m2 += v * v;
    }
    EXPECT_NEAR(m1 / n, std::exp(-1.0 + 0.125), 0.001);
    EXPECT_NEAR(m2 / n, std::exp(-2.0 + 0.5), 0.002);
}

// ---- WeibullSampler ----

template <class T>
struct WeibullSingle : testing::Test {};
TYPED_TEST_SUITE(WeibullSingle, Reals);

// A shape of 1 is the exponential distribution, exactly, and a power of two for the scale adds no rounding.
TYPED_TEST(WeibullSingle, ShapeOneIsExponential)
{
    using Sampler = WeibullSampler<TypeParam>;
    SplitMix a{40}, b{40}, c{40}, d{40};
    for (int i = 0; i < 100'000; ++i)
    {
        const float z = Exponential::transform(a());
        ASSERT_EQ(Sampler::canonical(b), z);
        ASSERT_EQ(Sampler{}(c), z);
        ASSERT_EQ((Sampler{1.0f, 4.0f}(d)), 4.0f * z);
    }
}

TYPED_TEST(WeibullSingle, IsThePowerOfTheExponentialVariate)
{
    constexpr bool wide = std::is_same_v<TypeParam, double>;
    for (const WeibullParams p : {WeibullParams{2.0f, 8.0f}, {1.5f, 0.3f}, {0.5f, 1.0f}, {0.7f, 100.0f}, {7.3f, 1e-3f}})
    {
        const WeibullSampler<TypeParam> weibull{p};
        SplitMix a{41}, b{41};
        for (int i = 0; i < 20'000; ++i)
        {
            const double z = Exponential::transform(b()), exact = double(p.scale) * std::pow(z, 1 / double(p.shape));
            const double ulp = std::ldexp(1.0, std::ilogb(exact) - 23);
            // In float, 1/a is rounded, by up to half an ulp of it, and the power multiplies that by ln z.
            ASSERT_NEAR(weibull(a), exact, (wide ? 0.51 : 3.0 + std::abs(std::log(z)) / double(p.shape)) * ulp) << p.shape << ' ' << z;
        }
    }
}

TYPED_TEST(WeibullSingle, EveryWayOfDrawingAgrees)
{
    const WeibullSampler<TypeParam> weibull{1.5f, 4.0f}, other{2.0f, 7.0f};
    for (const std::size_t n : {0, 1, 2, 7, 511, 512, 513, 2000})
    {
        SplitMix a{42}, b{42}, c{42};
        constexpr float untouched = 123.0f;
        std::vector<float> out(n + 1, untouched);
        weibull.sample(std::span(out).first(n), a);
        for (std::size_t i = 0; i < n; ++i)
        {
            const float v = weibull(b);
            ASSERT_EQ(out[i], v);
            ASSERT_EQ(other(c, {1.5f, 4.0f}), v);
        }
        EXPECT_EQ(out[n], untouched);
        EXPECT_EQ(a.state, b.state);
    }
    SplitMix a{43}, b{43};
    for (const float v : weibull.template sample<3>(a))
        EXPECT_EQ(v, weibull(b));
    EXPECT_EQ(a.state, b.state);
    EXPECT_EQ(other.params(), (WeibullParams{2.0f, 7.0f})); // unchanged by the calls
}

TEST(WeibullSampler, GettersAndDefaults)
{
    static_assert(WeibullSampler<>{}.params() == WeibullParams{1.0f, 1.0f});
    static_assert(std::is_same_v<WeibullSampler<>, WeibullSampler<double>>);
    constexpr WeibullSampler<> weibull{3.0f, 2.0f};
    static_assert(weibull.shape() == 3.0f && weibull.scale() == 2.0f); // as given, not 1 / (1/shape)
    static_assert(WeibullSampler<>{weibull.params()}.params() == weibull.params());
    static_assert(WeibullSampler<>{3.0f}.scale() == 1.0f);
    static_assert(!std::is_convertible_v<float, WeibullSampler<>>);
    // The defaults are those of the C++ standard library.
    const std::weibull_distribution<float> standard;
    EXPECT_EQ(WeibullSampler<>{}.shape(), standard.a());
    EXPECT_EQ(WeibullSampler<>{}.scale(), standard.b());
}

TEST(WeibullSampler, Ends)
{
    const WeibullSampler<> weibull{2.0f, 8.0f};
    EXPECT_EQ(weibull([] { return 0u; }), 0.0f);
    EXPECT_FLOAT_EQ(weibull([] { return 0xffff'ffffu; }), float(8 * std::sqrt(32 * std::log(2.0))));
}

TEST(WeibullSampler, Moments)
{
    const WeibullSampler<> weibull{1.5f, 2.0f};
    SplitMix sm{45};
    constexpr int n = 2'000'000;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < n; ++i)
    {
        const double v = weibull(sm);
        m1 += v;
        m2 += v * v;
    }
    EXPECT_NEAR(m1 / n, 2 * std::tgamma(1 + 1 / 1.5), 0.005);
    EXPECT_NEAR(m2 / n, 4 * std::tgamma(1 + 2 / 1.5), 0.02);
}

// ---- GumbelSampler ----

TEST(GumbelSampler, GettersAndDefaults)
{
    static_assert(GumbelSampler{}.params() == GumbelParams{0.0f, 1.0f});
    constexpr GumbelSampler gumbel{3.0f, 2.0f};
    static_assert(gumbel.location() == 3.0f && gumbel.scale() == 2.0f);
    static_assert(GumbelSampler{gumbel.params()}.params() == gumbel.params());
    static_assert(GumbelSampler{3.0f}.scale() == 1.0f);
    static_assert(!std::is_convertible_v<float, GumbelSampler>);
    // The defaults are those of the C++ standard library.
    const std::extreme_value_distribution<float> standard;
    EXPECT_EQ(GumbelSampler{}.location(), standard.a());
    EXPECT_EQ(GumbelSampler{}.scale(), standard.b());
}

TEST(GumbelSampler, OneVariateFromEachSample)
{
    using mmj::numerics::transform::Gumbel;
    SplitMix a{50}, b{50}, c{50}, d{50};
    for (int i = 0; i < 100'000; ++i)
    {
        const std::uint32_t x = a();
        const float z = Gumbel::transform(x);
        ASSERT_EQ(GumbelSampler::canonical(b), z);
        ASSERT_EQ(GumbelSampler{}(c), z);
        ASSERT_NO_FATAL_FAILURE(expect_scaled(GumbelSampler{5.0f, 2.5f}(d), 5.0f, 2.5f, z));
        ASSERT_EQ(Gumbel::quantile</*BranchFree=*/true>(x), z);
    }
}

// Next to the zero, the relative error is as small as elsewhere, and where the formulas meet, neither is worse.
TEST(GumbelSampler, AccurateNextToZeroAndWhereTheFormulasMeet)
{
    using mmj::numerics::transform::Gumbel;
    for (const std::uint32_t middle : {1'580'030'168u, 429'496'730u, 3'435'973'837u})
        for (std::uint32_t x = middle - 10'000; x != middle + 10'000; ++x)
        {
            const double exact = Gumbel::reference(x);
            ASSERT_NEAR(Gumbel::accurate(x), exact, 4 * std::ldexp(1.0, std::ilogb(exact) - 23)) << x;
            ASSERT_EQ(Gumbel::quantile</*BranchFree=*/true>(x), Gumbel::accurate(x)) << x;
        }
}

// The input whose u is nearest to 1/e, and its neighbours, computed with 40 digits.
TEST(GumbelSampler, ReferenceNextToZero)
{
    using mmj::numerics::transform::Gumbel;
    EXPECT_FLOAT_EQ(Gumbel::reference(1'580'030'168u), -1.27909393381e-10f);
    EXPECT_FLOAT_EQ(Gumbel::reference(1'580'030'169u), 5.04989914371e-10f);
    EXPECT_FLOAT_EQ(Gumbel::reference(1'580'030'167u), -7.60808701134e-10f);
    EXPECT_FLOAT_EQ(Gumbel::reference(1'580'031'168u), 6.32771398359e-7f);
}

TEST(GumbelSampler, EveryWayOfDrawingAgrees)
{
    const GumbelSampler gumbel{10.0f, 2.0f}, other{2.0f, 7.0f};
    for (const std::size_t n : {0, 1, 2, 7, 511, 512, 513, 2000})
    {
        SplitMix a{52}, b{52}, c{52};
        constexpr float untouched = 123.0f;
        std::vector<float> out(n + 1, untouched);
        gumbel.sample(std::span(out).first(n), a);
        for (std::size_t i = 0; i < n; ++i)
        {
            const float v = gumbel(b);
            ASSERT_EQ(out[i], v);
            ASSERT_EQ(other(c, {10.0f, 2.0f}), v);
        }
        EXPECT_EQ(out[n], untouched);
        EXPECT_EQ(a.state, b.state);
    }
    SplitMix a{53}, b{53};
    for (const float v : gumbel.sample<3>(a))
        EXPECT_EQ(v, gumbel(b));
    EXPECT_EQ(a.state, b.state);
    EXPECT_EQ(other.params(), (GumbelParams{2.0f, 7.0f})); // unchanged by the calls
}

TEST(GumbelSampler, Moments)
{
    const GumbelSampler gumbel{3.0f, 2.0f};
    SplitMix sm{55};
    constexpr int n = 2'000'000;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < n; ++i)
    {
        const double v = gumbel(sm);
        m1 += v;
        m2 += v * v;
    }
    m1 /= n;
    EXPECT_NEAR(m1, 3 + 2 * 0.5772156649, 0.01);
    EXPECT_NEAR(m2 / n - m1 * m1, 4 * 1.6449340668, 0.05); // scale² π²/6
}

// The Gumbel-max trick of the class comment: each item is chosen in proportion to its weight.
TEST(GumbelSampler, WeightedChoice)
{
    const double weights[] = {1, 2, 5, 12};
    std::array<int, 4> chosen{};
    SplitMix sm{56};
    constexpr int n = 400'000;
    for (int i = 0; i < n; ++i)
    {
        float best = -INFINITY;
        std::size_t choice = 0;
        for (std::size_t k = 0; k < 4; ++k)
            if (const float key = float(std::log(weights[k])) + GumbelSampler::canonical(sm); key > best)
                best = key, choice = k;
        ++chosen[choice];
    }
    for (std::size_t k = 0; k < 4; ++k)
        EXPECT_NEAR(double(chosen[k]) / n, weights[k] / 20, 0.004) << k;
}

// ---- RandomSource ----

namespace {

std::uint32_t plain_function() { return 0x4000'0000u; }

template <std::uint64_t Min, std::uint64_t Max>
struct Engine
{
    static constexpr std::uint64_t min() { return Min; }
    static constexpr std::uint64_t max() { return Max; }
    std::uint64_t operator()() { return Min; }
};

} // namespace

TEST(RandomSource, AcceptsOnlySourcesOf32Bits)
{
    // The standard engines with full words, and what they are built from.
    static_assert(RandomSource<std::mt19937> && RandomSource<std::mt19937&> && RandomSource<std::mt19937_64>);
    static_assert(RandomSource<std::random_device>);
    static_assert(RandomSource<std::independent_bits_engine<std::minstd_rand, 32, std::uint32_t>>);
    static_assert(RandomSource<decltype(plain_function)&> && RandomSource<decltype(&plain_function)>);

    // Too few bits, or not from 0.
    static_assert(!RandomSource<std::minstd_rand> && !RandomSource<std::ranlux24>);
    static_assert(RandomSource<std::ranlux48>);
    static_assert(!RandomSource<Engine<1, 0xffff'ffffu>> && !RandomSource<Engine<0, 0xffff'fffeu>>);
    static_assert(!RandomSource<Engine<0, 0x1'8000'0000u>>);
    static_assert(!RandomSource<decltype(std::rand)&>);

    // Not one unsigned value.
    static_assert(!RandomSource<std::array<std::uint32_t, 2> (*)()> && !RandomSource<float (*)()>);
    static_assert(!RandomSource<std::int32_t (*)()> && !RandomSource<std::uint16_t (*)()> && !RandomSource<bool (*)()>);
    static_assert(!RandomSource<std::uint32_t (*)(int)> && !RandomSource<int>);
}

TEST(RandomSource, StandardEngineAndPlainFunction)
{
    std::mt19937 a{17}, b{17};
    const NormalSampler2D<> normal{5.0f, 2.0f};
    const NormalVariates v = normal(a), w = normal([&] { return static_cast<std::uint32_t>(b()); });
    EXPECT_EQ(v.x, w.x);
    EXPECT_EQ(v.y, w.y);
    EXPECT_EQ(a, b);
    EXPECT_NEAR(NormalSampler2D<>::canonical(plain_function).x, -0.67448975f, 1e-6);

    // Only the low half of a wider value is used.
    std::mt19937_64 c{18}, d{18};
    EXPECT_EQ(ExponentialSampler::canonical(c), Exponential::transform(static_cast<std::uint32_t>(d())));
}
