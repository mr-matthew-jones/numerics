// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numbers>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <mmj/numerics/distribution/accuracy.hpp>
#include <mmj/numerics/distribution/cosine_hemisphere.hpp>
#include <mmj/numerics/distribution/exponential.hpp>
#include <mmj/numerics/distribution/normal_polar.hpp>
#include <mmj/numerics/distribution/uniform_hemisphere.hpp>
#include <mmj/numerics/distribution/uniform_sphere.hpp>
#include <mmj/numerics/sampling/normal_distribution.hpp>

using namespace mmj::numerics::sampling;

namespace {

// Replays a fixed list of pairs, then fails the test if more are asked for.
struct Replay
{
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pairs;
    std::size_t next = 0;
    std::pair<std::uint32_t, std::uint32_t> operator()()
    {
        EXPECT_LT(next, pairs.size());
        return next < pairs.size() ? pairs[next++] : std::pair<std::uint32_t, std::uint32_t>{0x8000'0000u, 0x8000'0000u};
    }
};

// SplitMix64, returning two 32-bit halves as a std::array.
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

double classical_kernel(double s) { return std::sqrt(-2.0 * std::log(s) / s); }

// The scale factor in double, with the logarithm in whichever form is accurate at p.
template <PolarMapping Mapping>
double reference_scale(DiscSampler::Point p)
{
    const double s = double(p.r2) * 0x1p-62, c = double((std::uint64_t{1} << 62) - p.r2) * 0x1p-62;
    double l;
    if (Mapping == PolarMapping::Classical)
        l = s > 0.5 ? std::log1p(-c) : std::log(s);
    else
        l = s > 0.5 ? std::log(c) : std::log1p(-s);
    return std::sqrt(-2.0 * l / s) * 0x1p-31;
}

// Whole disc, then ever closer to the centre.
// Within `tolerance`, relative to each component's own size.
template <PolarMapping Mapping, class Real>
void expect_near_reference(DiscSampler::Point p, double tolerance)
{
    const double k = reference_scale<Mapping>(p);
    const NormalVariates g = NormalDistributionSampler<Mapping, Real>::transform(p);
    ASSERT_NEAR(g.x, p.x * k, tolerance * std::abs(p.x * k)) << p.x << ", " << p.y;
    ASSERT_NEAR(g.y, p.y * k, tolerance * std::abs(p.y * k)) << p.x << ", " << p.y;
}

// 1 ulp for double; 4 ulp for float, whose measured maximum is 3.8.
template <class Real>
constexpr double tolerance = std::is_same_v<Real, float> ? 4 * 0x1p-23 : 1.2e-7;

template <PolarMapping Mapping, class Real = double>
void check_against_reference()
{
    SplitMix sm{3};
    for (int shift = 0; shift <= 28; shift += 7)
        for (int i = 0; i < 200'000; ++i)
        {
            const DiscSampler::Point q = DiscSampler::sample(sm);
            const std::int64_t x = q.x >> shift, y = q.y >> shift;
            const DiscSampler::Point p{std::int32_t(x), std::int32_t(y), std::uint64_t(x * x + y * y)};
            if (p.r2 == 0)
                continue;
            ASSERT_NO_FATAL_FAILURE((expect_near_reference<Mapping, Real>(p, tolerance<Real>)));
        }
}

// Ever closer to the rim, down to 1 − r² ≈ 2⁻³⁰, in every direction.
template <PolarMapping Mapping>
void check_float_near_rim()
{
    SplitMix sm{6};
    for (int e = 1; e <= 30; ++e)
        for (int i = 0; i < 20'000; ++i)
        {
            const auto [a, b] = sm();
            const double angle = a * 0x1p-32 * 2 * std::numbers::pi;
            const double r = std::sqrt(1.0 - std::ldexp(1.0 + b * 0x1p-32, -e)) * 0x1p31;
            const auto x = std::int64_t(r * std::cos(angle)), y = std::int64_t(r * std::sin(angle));
            const DiscSampler::Point p{std::int32_t(x), std::int32_t(y), std::uint64_t(x * x + y * y)};
            if (p.r2 == 0 || !p.valid())
                continue;
            ASSERT_NO_FATAL_FAILURE((expect_near_reference<Mapping, float>(p, tolerance<float>)));
        }
}

} // namespace

TEST(DiscSampler, RejectsOutsideAndRim)
{
    // (−1, −1) is outside; (−1, 0) is on the rim, r² = 1; (1 − 2⁻³¹, 0) is inside.
    Replay gen{{{0u, 0u}, {0u, 0x8000'0000u}, {0xffff'ffffu, 0x8000'0000u}}};
    const DiscSampler::Point p = DiscSampler::sample(gen);
    EXPECT_EQ(gen.next, 3u);
    EXPECT_EQ(p.x, 0x7fff'ffff);
    EXPECT_EQ(p.y, 0);
    EXPECT_EQ(p.r2, std::uint64_t{0x7fff'ffff} * 0x7fff'ffff);
    EXPECT_EQ(p.u(), 0xffff'fffcu); // ⌊(2³¹ − 1)² / 2³⁰⌋
}

TEST(DiscSampler, RejectsCoordinateOfMinusOne)
{
    // A sample of 0 maps to the coordinate −1 (−2³¹). With the other coordinate 0, r² = 1 exactly;
    // with any other value, r² > 1. Every such candidate is rejected.
    Replay gen{{{0u, 0x8000'0000u}, {0x8000'0000u, 0u}, {0u, 0x8000'0001u}, {0u, 0xffff'ffffu}, {0x8000'0001u, 0x8000'0000u}}};
    const DiscSampler::Point p = DiscSampler::sample(gen);
    EXPECT_EQ(gen.next, 5u);
    EXPECT_EQ(p.x, 1);
    EXPECT_EQ(p.y, 0);
    EXPECT_EQ(p.u(), 0u);
}

TEST(DiscSampler, LargestAcceptedRadiusOnAxis)
{
    // The largest r² accepted on an axis is (2³¹ − 1)², from a sample of 1 (coordinate −1 + 2⁻³¹).
    Replay gen{{{1u, 0x8000'0000u}}};
    const DiscSampler::Point p = DiscSampler::sample(gen);
    EXPECT_EQ(p.x, -0x7fff'ffff);
    EXPECT_LT(p.r2, std::uint64_t{1} << 62);
    EXPECT_EQ(p.u(), 0xffff'fffcu);
}

TEST(DiscSampler, PointValid)
{
    static_assert(DiscSampler::Point{0, 0, 0}.valid());
    static_assert(DiscSampler::Point{0, 0, (std::uint64_t{1} << 62) - 1}.valid());
    static_assert(!DiscSampler::Point{-0x7fff'ffff - 1, 0, std::uint64_t{1} << 62}.valid()); // (−1, 0), on the rim
    static_assert(!DiscSampler::Point{0, 0, ~std::uint64_t{0}}.valid());

    // Every accepted point is valid.
    SplitMix sm{5};
    for (int i = 0; i < 100'000; ++i)
        ASSERT_TRUE(DiscSampler::sample(sm).valid());
}

TEST(DiscSampler, CentreAndAcceptRate)
{
    Replay gen{{{0x8000'0000u, 0x8000'0000u}}};
    const DiscSampler::Point p = DiscSampler::sample(gen);
    EXPECT_EQ(p.x, 0);
    EXPECT_EQ(p.y, 0);
    EXPECT_EQ(p.r2, 0u);

    SplitMix sm{1};
    std::size_t drawn = 0;
    auto counting = [&] { ++drawn; return sm(); };
    constexpr int n = 200'000;
    for (int i = 0; i < n; ++i)
        (void)DiscSampler::sample(counting);
    EXPECT_NEAR(double(n) / double(drawn), std::numbers::pi / 4, 0.005);
}

TEST(NormalDistributionSamplerModified, CentreMapsToOrigin)
{
    const NormalVariates g = NormalDistributionSampler<PolarMapping::Modified>::transform(DiscSampler::Point{0, 0, 0});
    EXPECT_EQ(g.x, 0.0f);
    EXPECT_EQ(g.y, 0.0f);

    // A point with r² below 2⁻³² keeps its resolution: it is scaled by √2.
    const NormalVariates h = NormalDistributionSampler<PolarMapping::Modified>::transform(DiscSampler::Point{3, -4, 25});
    EXPECT_FLOAT_EQ(h.x, float(3 * 0x1p-31 * std::sqrt(2.0)));
    EXPECT_FLOAT_EQ(h.y, float(-4 * 0x1p-31 * std::sqrt(2.0)));
}

TEST(NormalDistributionSamplerModified, KeepsTheCentre)
{
    // Unlike the classical mapping, sample() does not skip the exact centre.
    Replay gen{{{0x8000'0000u, 0x8000'0000u}}};
    const NormalVariates g = NormalDistributionSampler<PolarMapping::Modified>::sample(gen);
    EXPECT_EQ(gen.next, 1u);
    EXPECT_EQ(g.x, 0.0f);
    EXPECT_EQ(g.y, 0.0f);
}

TEST(NormalDistributionSamplerModified, NearRim)
{
    // (1 − 2⁻³¹, 0): 1 − r² = 2⁻³⁰ − 2⁻⁶² is formed exactly. LargestPossibleRadius in
    // directions_test.cpp covers the outermost points.
    const DiscSampler::Point p{0x7fff'ffff, 0, std::uint64_t{0x7fff'ffff} * 0x7fff'ffff};
    const NormalVariates g = NormalDistributionSampler<PolarMapping::Modified>::transform(p);
    EXPECT_FLOAT_EQ(g.x, float(std::sqrt(-2.0 * std::log(0x1p-30 - 0x1p-62))));
    EXPECT_EQ(g.y, 0.0f);
}

TEST(NormalDistributionSamplerModified, MatchesReference) { check_against_reference<PolarMapping::Modified>(); }

TEST(NormalDistributionSamplerClassical, NearCentre)
{
    // The point next to the centre has the largest radius, √(−2 ln 2⁻⁶²) ≈ 9.27.
    const NormalVariates g = NormalDistributionSampler<PolarMapping::Classical>::transform(DiscSampler::Point{0, -1, 1});
    EXPECT_EQ(g.x, 0.0f);
    EXPECT_FLOAT_EQ(g.y, float(-std::sqrt(-2.0 * std::log(0x1p-62))));

    // r² = 25 · 2⁻⁶²: the direction is kept, (3, −4) / 5.
    const NormalVariates h = NormalDistributionSampler<PolarMapping::Classical>::transform(DiscSampler::Point{3, -4, 25});
    const double r = std::sqrt(-2.0 * std::log(25 * 0x1p-62));
    EXPECT_FLOAT_EQ(h.x, float(0.6 * r));
    EXPECT_FLOAT_EQ(h.y, float(-0.8 * r));
}

TEST(NormalDistributionSamplerClassical, NearRim)
{
    // (1 − 2⁻³¹, 0): 1 − r² = 2⁻³⁰ − 2⁻⁶², the innermost rim point on an axis.
    const DiscSampler::Point p{0x7fff'ffff, 0, std::uint64_t{0x7fff'ffff} * 0x7fff'ffff};
    const double om = double((std::uint64_t{1} << 62) - p.r2) * 0x1p-62;
    const NormalVariates g = NormalDistributionSampler<PolarMapping::Classical>::transform(p);
    const double r = std::sqrt(-2.0 * std::log1p(-om));
    EXPECT_NEAR(g.x, r, 3e-7 * r);
    EXPECT_EQ(g.y, 0.0f);
}

TEST(NormalDistributionSamplerClassical, GeneratorFormSkipsCentre)
{
    // Only the exact centre is rejected; NearCentre covers the points next to it.
    Replay gen{{{0x8000'0000u, 0x8000'0000u}, {0xc000'0000u, 0x8000'0000u}}};
    const NormalVariates g = NormalDistributionSampler<PolarMapping::Classical>::sample(gen);
    EXPECT_EQ(gen.next, 2u);
    // Second point: (½, 0), r² = ¼.
    EXPECT_NEAR(g.x, 0.5 * classical_kernel(0.25), 1e-6);
    EXPECT_EQ(g.y, 0.0f);
}

TEST(NormalDistributionSamplerClassical, MatchesReference) { check_against_reference<PolarMapping::Classical>(); }

template <PolarMapping Mapping, class Real = double, DiscMethod Method = DiscMethod::Rejection>
void check_moments()
{
    SplitMix sm{4};
    constexpr int n = 1'000'000;
    double m1 = 0, m2 = 0, m4 = 0, xy = 0;
    for (int i = 0; i < n; ++i)
    {
        const NormalVariates g = NormalDistributionSampler<Mapping, Real, Method>::sample(sm);
        ASSERT_TRUE(std::isfinite(g.x) && std::isfinite(g.y));
        for (double v : {double(g.x), double(g.y)})
        {
            m1 += v;
            m2 += v * v;
            m4 += v * v * v * v;
        }
        xy += double(g.x) * g.y;
    }
    const double N = 2.0 * n;
    EXPECT_NEAR(m1 / N, 0.0, 0.005);
    EXPECT_NEAR(m2 / N, 1.0, 0.01);
    EXPECT_NEAR(m4 / N, 3.0, 0.05);
    EXPECT_NEAR(xy / n, 0.0, 0.005);
}

TEST(NormalDistributionSamplerClassical, Moments) { check_moments<PolarMapping::Classical>(); }
TEST(NormalDistributionSamplerModified, Moments) { check_moments<PolarMapping::Modified>(); }

// ---- sample<Size> ----

// sample<Size> gives the variates of successive sample() calls, and draws no more pairs than they do.
template <PolarMapping Mapping, class Real, std::size_t Size>
void check_sized()
{
    using Sampler = NormalDistributionSampler<Mapping, Real>;
    SplitMix sized{7}, paired{7};
    static_assert(std::is_same_v<decltype(Sampler::template sample<Size>(sized)), std::array<float, Size>>);
    for (int i = 0; i < 1000; ++i)
    {
        const std::array<float, Size> v = Sampler::template sample<Size>(sized);
        for (std::size_t j = 0; j < Size; j += 2)
        {
            const NormalVariates n = Sampler::sample(paired);
            ASSERT_EQ(v[j], n.x);
            if (j + 1 < Size)
            {
                ASSERT_EQ(v[j + 1], n.y);
            }
        }
        ASSERT_EQ(sized.state, paired.state);
    }
}

template <PolarMapping Mapping, class Real>
void check_sizes()
{
    check_sized<Mapping, Real, 1>();
    check_sized<Mapping, Real, 2>();
    check_sized<Mapping, Real, 3>();
    check_sized<Mapping, Real, 8>();
}

TEST(NormalDistributionSamplerSized, ModifiedMatchesPairs) { check_sizes<PolarMapping::Modified, double>(); }
TEST(NormalDistributionSamplerSized, ClassicalMatchesPairs) { check_sizes<PolarMapping::Classical, double>(); }
TEST(NormalDistributionSamplerSized, ModifiedFloatMatchesPairs) { check_sizes<PolarMapping::Modified, float>(); }
TEST(NormalDistributionSamplerSized, ClassicalFloatMatchesPairs) { check_sizes<PolarMapping::Classical, float>(); }

TEST(NormalDistributionSamplerSized, SkipsRejectedPairs)
{
    // A pair outside the disc, before each accepted one: (½, 0) and then (0, ½).
    Replay gen{{{0u, 0u}, {0xc000'0000u, 0x8000'0000u}, {0u, 0u}, {0x8000'0000u, 0xc000'0000u}}};
    const auto [a, b, c] = NormalDistributionSampler<PolarMapping::Modified>::sample<3>(gen);
    EXPECT_EQ(gen.next, 4u);
    EXPECT_GT(a, 0.0f);
    EXPECT_EQ(b, 0.0f);
    EXPECT_EQ(c, 0.0f);
}

// ---- NormalDistributionSampler in float ----

TEST(NormalDistributionSamplerFloat, ModifiedMatchesReference) { check_against_reference<PolarMapping::Modified, float>(); }
TEST(NormalDistributionSamplerFloat, ClassicalMatchesReference) { check_against_reference<PolarMapping::Classical, float>(); }
TEST(NormalDistributionSamplerFloat, ModifiedNearRim) { check_float_near_rim<PolarMapping::Modified>(); }
TEST(NormalDistributionSamplerFloat, ClassicalNearRim) { check_float_near_rim<PolarMapping::Classical>(); }
TEST(NormalDistributionSamplerFloat, ModifiedMoments) { check_moments<PolarMapping::Modified, float>(); }
TEST(NormalDistributionSamplerFloat, ClassicalMoments) { check_moments<PolarMapping::Classical, float>(); }

TEST(NormalDistributionSamplerFloat, OutermostPoint)
{
    // The largest accepted r², 2⁶² − 3: s rounds to 1 in float, but the complement is exact.
    const DiscSampler::Point p{337'817'755, 2'120'746'374, (std::uint64_t{1} << 62) - 3};
    expect_near_reference<PolarMapping::Modified, float>(p, tolerance<float>);
    expect_near_reference<PolarMapping::Classical, float>(p, tolerance<float>);
}

TEST(NormalDistributionSamplerFloat, Centre)
{
    // The modified mapping keeps the exact centre; the classical one skips it.
    Replay modified{{{0x8000'0000u, 0x8000'0000u}}};
    const NormalVariates g = NormalDistributionSampler<PolarMapping::Modified, float>::sample(modified);
    EXPECT_EQ(g.x, 0.0f);
    EXPECT_EQ(g.y, 0.0f);

    Replay classical{{{0x8000'0000u, 0x8000'0000u}, {0x8000'0000u, 0x7fff'ffffu}}};
    const NormalVariates h = NormalDistributionSampler<PolarMapping::Classical, float>::sample(classical);
    EXPECT_EQ(classical.next, 2u);
    EXPECT_EQ(h.x, 0.0f);
    EXPECT_FLOAT_EQ(h.y, float(-std::sqrt(-2.0 * std::log(0x1p-62)))); // the largest radius, about 9.27
}

// ---- DiscMethod::Concentric ----

namespace {

// The map in double from its definition, in units of 2⁻³¹. Fine away from the centre.
std::array<double, 3> concentric_reference(std::uint32_t a, std::uint32_t b)
{
    const double p = double(a) - 0x1p31 + 0.5, q = double(b) - 0x1p31 + 0.5;
    const double quarter_pi = std::numbers::pi / 4;
    const bool wide = std::abs(p) >= std::abs(q);
    const double r = wide ? p : q;
    const double angle = wide ? quarter_pi * (q / p) : 2 * quarter_pi - quarter_pi * (p / q);
    return {r * std::cos(angle), r * std::sin(angle), std::abs(r)};
}

template <class Real>
void check_concentric(std::uint32_t a, std::uint32_t b)
{
    const DiscSampler::Point p = DiscSampler::concentric<Real>(a, b);
    const auto [x, y, r] = concentric_reference(a, b);
    ASSERT_TRUE(p.valid()) << a << ", " << b;
    ASSERT_NE(p.r2, 0u) << a << ", " << b;
    if (r < 1)  // the 4 innermost points, which are moved to (2⁻³¹, 0)
    {
        ASSERT_EQ(p.x, 1);
        ASSERT_EQ(p.y, 0);
        ASSERT_EQ(p.r2, 1u);
        return;
    }
    // One unit for rounding x and y to integers; in float, also 4 ulp.
    const double tolerance = 1.01 + (std::is_same_v<Real, float> ? r * 0x1p-22 : 0.0);
    ASSERT_NEAR(p.x, x, tolerance) << a << ", " << b;
    ASSERT_NEAR(p.y, y, tolerance) << a << ", " << b;
    ASSERT_NEAR(std::sqrt(double(p.r2)), r, 1.0) << a << ", " << b;
}

template <class T>
struct DiscConcentric : testing::Test {};

} // namespace

using Reals = testing::Types<double, float>;
TYPED_TEST_SUITE(DiscConcentric, Reals);

TYPED_TEST(DiscConcentric, EdgesAndCorners)
{
    const std::uint32_t edges[] = {0u, 1u, 2u, 127u, 0x3fff'ffffu, 0x4000'0000u, 0x7fff'fffeu, 0x7fff'ffffu, 0x8000'0000u,
                                   0x8000'0001u, 0xc000'0000u, 0xffff'ff00u, 0xffff'fffeu, 0xffff'ffffu};
    for (const std::uint32_t a : edges)
        for (const std::uint32_t b : edges)
            ASSERT_NO_FATAL_FAILURE(check_concentric<TypeParam>(a, b));

    // The largest radius: 1 − r² = 2⁻³¹, on every side of the square.
    for (const std::uint32_t a : {0u, 0xffff'ffffu})
    {
        EXPECT_EQ((std::uint64_t{1} << 62) - DiscSampler::concentric<TypeParam>(a, 0x9000'0000u).r2, std::uint64_t{1} << 31);
        EXPECT_EQ((std::uint64_t{1} << 62) - DiscSampler::concentric<TypeParam>(0x9000'0000u, a).r2, std::uint64_t{1} << 31);
    }
}

TYPED_TEST(DiscConcentric, MatchesDefinition)
{
    SplitMix sm{8};
    for (int shift = 0; shift <= 28; shift += 7)  // the whole square, then closer to the centre
        for (int i = 0; i < 100'000; ++i)
        {
            const auto [a, b] = sm();
            const auto near = [&](std::uint32_t v) { return std::uint32_t(std::int32_t(v) >> shift) ^ 0x8000'0000u; };
            ASSERT_NO_FATAL_FAILURE(check_concentric<TypeParam>(near(a), near(b)));
        }
}

// A regular grid over the square puts the same share of points in every equal-area cell of the disc.
TYPED_TEST(DiscConcentric, KeepsAreas)
{
    constexpr int side = 1024, rings = 8, sectors = 16;
    std::array<int, rings * sectors> cells{};
    double x = 0, y = 0;
    for (std::uint32_t i = 0; i < side; ++i)
        for (std::uint32_t j = 0; j < side; ++j)
        {
            const DiscSampler::Point p = DiscSampler::concentric<TypeParam>((i << 22) + (1u << 21), (j << 22) + (1u << 21));
            const double turn = std::atan2(double(p.y), double(p.x)) / (2 * std::numbers::pi) + 0.5;
            const int sector = std::min(int(turn * sectors), sectors - 1);
            ++cells[std::size_t(int(p.u() >> 29) * sectors + sector)];
            x += p.x;
            y += p.y;
        }
    const double expected = double(side) * side / (rings * sectors);
    for (const int n : cells)
        EXPECT_NEAR(n, expected, 0.03 * expected);
    EXPECT_NEAR(x / (double(side) * side) * 0x1p-31, 0.0, 1e-6);
    EXPECT_NEAR(y / (double(side) * side) * 0x1p-31, 0.0, 1e-6);
}

TEST(DiscConcentricSample, OnePairPerPoint)
{
    // A corner of the square, which rejection would discard. The replay fails if a second pair is drawn.
    Replay gen{{{0xffff'ffffu, 0xffff'ffffu}}};
    const DiscSampler::Point p = DiscSampler::sample<DiscMethod::Concentric>(gen);
    EXPECT_EQ(gen.next, 1u);
    EXPECT_NEAR(p.x * 0x1p-31, std::sqrt(0.5), 1e-9);
    EXPECT_NEAR(p.y * 0x1p-31, std::sqrt(0.5), 1e-9);
}

TEST(DiscConcentricSample, CentreIsNeverReturned)
{
    // So the classical mapping always has a finite result, also from a generator that repeats itself.
    const auto centre = [] { return std::array<std::uint32_t, 2>{0x8000'0000u, 0x7fff'ffffu}; };
    const NormalVariates c = NormalDistributionSampler<PolarMapping::Classical, double, DiscMethod::Concentric>::sample(centre);
    EXPECT_FLOAT_EQ(c.x, float(std::sqrt(-2.0 * std::log(0x1p-62))));
    EXPECT_EQ(c.y, 0.0f);
    const NormalVariates m = NormalDistributionSampler<PolarMapping::Modified, float, DiscMethod::Concentric>::sample(centre);
    EXPECT_FLOAT_EQ(m.x, float(0x1p-31 * std::sqrt(2.0)));
}

template <PolarMapping Mapping, class Real>
using ConcentricNormal = NormalDistributionSampler<Mapping, Real, DiscMethod::Concentric>;

TEST(NormalDistributionSamplerConcentric, LargestRadius)
{
    const auto edge = [] { return std::array<std::uint32_t, 2>{0xffff'ffffu, 0x8000'0000u}; };
    const float expected = float(std::sqrt(-2.0 * std::log(0x1p-31))); // about 6.56
    EXPECT_FLOAT_EQ((ConcentricNormal<PolarMapping::Modified, double>::sample(edge).x), expected);
    EXPECT_FLOAT_EQ((ConcentricNormal<PolarMapping::Modified, float>::sample(edge).x), expected);
}

TEST(NormalDistributionSamplerConcentric, SizedDrawsOnePairPerTwoVariates)
{
    Replay gen{{{0u, 0u}, {0xffff'ffffu, 0u}}};
    const auto v = ConcentricNormal<PolarMapping::Modified, double>::sample<3>(gen);
    EXPECT_EQ(gen.next, 2u);
    EXPECT_LT(v[0], 0.0f);
    EXPECT_GT(v[2], 0.0f);
}

TEST(NormalDistributionSamplerConcentric, ModifiedMoments) { check_moments<PolarMapping::Modified, double, DiscMethod::Concentric>(); }
TEST(NormalDistributionSamplerConcentric, ClassicalMoments) { check_moments<PolarMapping::Classical, double, DiscMethod::Concentric>(); }
TEST(NormalDistributionSamplerConcentric, ModifiedFloatMoments) { check_moments<PolarMapping::Modified, float, DiscMethod::Concentric>(); }
TEST(NormalDistributionSamplerConcentric, ClassicalFloatMoments) { check_moments<PolarMapping::Classical, float, DiscMethod::Concentric>(); }

// ---- the polar formulas (distribution/normal_polar.hpp) ----

TEST(NormalPolarScale, FloatOverloads)
{
    using mmj::numerics::distribution::NormalPolarClassical;
    using mmj::numerics::distribution::NormalPolarModified;
    static_assert(std::is_same_v<decltype(NormalPolarClassical::scale(0.5f, 0.5f)), float>);
    static_assert(std::is_same_v<decltype(NormalPolarModified::scale_from_complement(0.5f)), float>);
    static_assert(std::is_same_v<decltype(NormalPolarModified::scale_from_complement(0.5)), double>);
    EXPECT_TRUE(std::isinf(NormalPolarClassical::scale(0.0f, 1.0f)));
    EXPECT_FLOAT_EQ(NormalPolarModified::scale_from_complement(1.0f), std::sqrt(2.0f)); // the limit, not 0/0
    // u = 1 − 2⁻⁴⁰ rounds to 1; the complement still gives √(2 · 2⁻⁴⁰).
    EXPECT_FLOAT_EQ(NormalPolarClassical::scale(1.0f, 0x1p-40f), std::sqrt(2.0f) * 0x1p-20f);
}

// ---- the polar formulas in double (distribution/normal_polar.hpp) ----

TEST(NormalPolarScale, MatchesScalarReference)
{
    using mmj::numerics::distribution::NormalPolarClassical;
    using mmj::numerics::distribution::NormalPolarModified;
    // Every 32-bit input is exact in double, and so is its complement.
    for (std::uint64_t x = 1; x < (std::uint64_t{1} << 32); x += 65'521)
    {
        const double u = double(x) * 0x1p-32;
        ASSERT_EQ(float(NormalPolarClassical::scale(u)), NormalPolarClassical::reference(std::uint32_t(x))) << x;
        ASSERT_EQ(float(NormalPolarModified::scale_from_complement(1.0 - u)), NormalPolarModified::reference(std::uint32_t(x))) << x;
    }
}

TEST(NormalPolarScale, Ends)
{
    using mmj::numerics::distribution::NormalPolarClassical;
    using mmj::numerics::distribution::NormalPolarModified;
    EXPECT_TRUE(std::isinf(NormalPolarClassical::scale(0.0)));
    EXPECT_DOUBLE_EQ(NormalPolarModified::scale_from_complement(1.0), std::sqrt(2.0)); // the limit, not 0/0
    EXPECT_DOUBLE_EQ(NormalPolarModified::scale_from_complement(1.0 - 0x1p-53), std::sqrt(2.0));
}

// ---- selecting a version of a distribution class (distribution/accuracy.hpp) ----

namespace {

using namespace mmj::numerics::distribution;

static_assert(HasAccuracy<CosineHemisphere, Accuracy::Improved>);
static_assert(HasAccuracy<UniformHemisphere, Accuracy::Improved>);
static_assert(HasAccuracy<UniformSphere, Accuracy::Improved>);
static_assert(!HasAccuracy<Exponential, Accuracy::Improved>);
static_assert(!HasAccuracy<NormalPolarClassical, Accuracy::Improved>);
static_assert(!HasAccuracy<NormalPolarModified, Accuracy::Improved>);
static_assert(!HasAccuracy<UniformHemisphereFloat, Accuracy::Improved>);
static_assert(!HasAccuracy<UniformHemisphereReverseFloat, Accuracy::Improved>);
static_assert(std::is_same_v<InputType<NormalPolarClassical>, std::uint32_t>);
static_assert(std::is_same_v<InputType<UniformHemisphereFloat>, float>);

template <class D>
struct AccuracySelection : testing::Test {};

using Distributions = testing::Types<CosineHemisphere, Exponential, NormalPolarClassical, NormalPolarModified, UniformHemisphere,
                                     UniformHemisphereFloat, UniformHemisphereReverseFloat, UniformSphere>;

} // namespace

TYPED_TEST_SUITE(AccuracySelection, Distributions);

// A quick look at every version of every class, away from the ends of the range where the baselines
// break down. The accuracy sweeps cover every input.
TYPED_TEST(AccuracySelection, EveryVersionIsCloseToReference)
{
    std::vector<std::string> versions;
    for_each_accuracy<TypeParam>([&]<Accuracy A>(AccuracyConstant<A>) {
        static_assert(HasAccuracy<TypeParam, A>);
        versions.push_back(to_string(A));
        for (std::uint32_t i = 1; i < 1024; ++i)
        {
            InputType<TypeParam> x;
            if constexpr (std::is_same_v<InputType<TypeParam>, float>)
                x = float(i) / 1024.0f;
            else
                x = i << 22;
            const float r = TypeParam::reference(x);
            ASSERT_NEAR((evaluate<TypeParam, A>(x)), r, 1e-4f * std::abs(r)) << to_string(A) << " at " << x;
        }
    });

    std::vector<std::string> expected{"standard", "accurate", "reference"};
    if (HasAccuracy<TypeParam, Accuracy::Improved>)
        expected.insert(expected.begin() + 1, "improved");
    EXPECT_EQ(versions, expected);
}

// transform() is the default entry point, and forwards to the recommended version, currently accurate().
// Compared as bits, because some classes return NaN or infinity at an input of 0.
TYPED_TEST(AccuracySelection, TransformForwardsToAccurate)
{
    using Input = InputType<TypeParam>;
    static_assert(std::is_same_v<decltype(&TypeParam::transform), float (*)(Input)>);

    std::vector<Input> inputs;
    if constexpr (std::is_same_v<Input, float>)
        inputs = {0.0f, std::numeric_limits<float>::min(), 0x1p-24f, 1.0f - 0x1p-24f, 1.0f};
    else
        inputs = {0u, 1u, 0x7fff'ffffu, 0x8000'0000u, 0xffff'ff00u, 0xffff'ffffu};
    for (std::uint32_t i = 1; i < 1024; ++i)
    {
        if constexpr (std::is_same_v<Input, float>)
            inputs.push_back(float(i) / 1024.0f);
        else
            inputs.push_back(i * 0x9e37'79b9u);
    }

    for (const Input x : inputs)
        ASSERT_EQ(std::bit_cast<std::uint32_t>(TypeParam::transform(x)), std::bit_cast<std::uint32_t>(TypeParam::accurate(x)))
            << "at " << x;
}

TEST(AccuracySelection, CallsTheNamedFunction)
{
    // At this input the four versions give four different results, so a mix-up would show.
    constexpr std::uint32_t x = 0xffff'ff00u;
    EXPECT_EQ((evaluate<UniformHemisphere, Accuracy::Standard>(x)), UniformHemisphere::standard(x));
    EXPECT_EQ((evaluate<UniformHemisphere, Accuracy::Improved>(x)), UniformHemisphere::improved(x));
    EXPECT_EQ((evaluate<UniformHemisphere, Accuracy::Accurate>(x)), UniformHemisphere::accurate(x));
    EXPECT_EQ((evaluate<UniformHemisphere, Accuracy::Reference>(x)), UniformHemisphere::reference(x));
}
