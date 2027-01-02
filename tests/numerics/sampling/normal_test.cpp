// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones

#ifdef _MSC_VER
#pragma warning(disable : 4723) // potential divide by 0: the tests do that on purpose, at the ends
#endif

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numbers>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <mmj/numerics/transform/accuracy.hpp>
#include <mmj/numerics/transform/cosine_hemisphere.hpp>
#include <mmj/numerics/transform/exponential.hpp>
#include <mmj/numerics/transform/gumbel.hpp>
#include <mmj/numerics/transform/lognormal.hpp>
#include <mmj/numerics/transform/normal.hpp>
#include <mmj/numerics/transform/normal_polar_scale.hpp>
#include <mmj/numerics/transform/uniform_hemisphere.hpp>
#include <mmj/numerics/transform/uniform_sphere.hpp>
#include <mmj/numerics/sampling/normal.hpp>

using namespace mmj::numerics::sampling;

namespace {

// Replays a fixed list of points, x and then y of each, then fails the test if more are asked for.
struct Replay
{
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pairs;
    std::size_t next = 0;  // how many points have been started
    bool second = false;
    std::uint32_t operator()()
    {
        second = !second;
        if (!second)
            return pairs[next - 1].second;
        EXPECT_LT(next, pairs.size());
        if (next >= pairs.size())
            throw std::out_of_range("no points left");
        return pairs[next++].first;
    }
};

// Gives the same point again and again, x and then y.
struct Repeat
{
    std::uint32_t x, y;
    bool second = false;
    std::uint32_t operator()()
    {
        second = !second;
        return second ? x : y;
    }
};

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

double classical_kernel(double s) { return std::sqrt(-2.0 * std::log(s) / s); }

// The scale factor in double, with the logarithm in whichever form is accurate at p.
template <NormalMethod Mapping>
double reference_scale(DiscSampler::Point p)
{
    const double s = double(p.r2) * 0x1p-62, c = double((std::uint64_t{1} << 62) - p.r2) * 0x1p-62;
    double l;
    if constexpr (Mapping == NormalMethod::PolarClassical)
        l = s > 0.5 ? std::log1p(-c) : std::log(s);
    else
        l = s > 0.5 ? std::log(c) : std::log1p(-s);
    return std::sqrt(-2.0 * l / s) * 0x1p-31;
}

// Whole disc, then ever closer to the centre.
// Within `tolerance`, relative to each component's own size.
template <NormalMethod Mapping, class Real>
void expect_near_reference(DiscSampler::Point p, double tolerance)
{
    const double k = reference_scale<Mapping>(p);
    const NormalVariates g = NormalSampler2D<Mapping, Real>::transform(p);
    ASSERT_NEAR(g.x, p.x * k, tolerance * std::abs(p.x * k)) << p.x << ", " << p.y;
    ASSERT_NEAR(g.y, p.y * k, tolerance * std::abs(p.y * k)) << p.x << ", " << p.y;
}

// 1 ulp for double; 4 ulp for float, whose measured maximum is 3.8.
template <class Real>
constexpr double tolerance = std::is_same_v<Real, float> ? 4 * 0x1p-23 : 1.2e-7;

template <NormalMethod Mapping, class Real = double>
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
template <NormalMethod Mapping>
void check_float_near_rim()
{
    SplitMix sm{6};
    for (int e = 1; e <= 30; ++e)
        for (int i = 0; i < 20'000; ++i)
        {
            const std::uint32_t a = sm(), b = sm();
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
    EXPECT_NEAR(double(n) / (double(drawn) / 2), std::numbers::pi / 4, 0.005); // two values for each candidate
}

TEST(NormalSampler2DModified, CentreMapsToOrigin)
{
    const NormalVariates g = NormalSampler2D<NormalMethod::PolarModified>::transform(DiscSampler::Point{0, 0, 0});
    EXPECT_EQ(g.x, 0.0f);
    EXPECT_EQ(g.y, 0.0f);

    // A point with r² below 2⁻³² keeps its resolution: it is scaled by √2.
    const NormalVariates h = NormalSampler2D<NormalMethod::PolarModified>::transform(DiscSampler::Point{3, -4, 25});
    EXPECT_FLOAT_EQ(h.x, float(3 * 0x1p-31 * std::sqrt(2.0)));
    EXPECT_FLOAT_EQ(h.y, float(-4 * 0x1p-31 * std::sqrt(2.0)));
}

TEST(NormalSampler2DModified, KeepsTheCentre)
{
    // Unlike the classical mapping, canonical() does not skip the exact centre.
    Replay gen{{{0x8000'0000u, 0x8000'0000u}}};
    const NormalVariates g = NormalSampler2D<NormalMethod::PolarModified>::canonical(gen);
    EXPECT_EQ(gen.next, 1u);
    EXPECT_EQ(g.x, 0.0f);
    EXPECT_EQ(g.y, 0.0f);
}

TEST(NormalSampler2DModified, NearRim)
{
    // (1 − 2⁻³¹, 0): 1 − r² = 2⁻³⁰ − 2⁻⁶² is formed exactly. LargestPossibleRadius in
    // sphere_test.cpp covers the outermost points.
    const DiscSampler::Point p{0x7fff'ffff, 0, std::uint64_t{0x7fff'ffff} * 0x7fff'ffff};
    const NormalVariates g = NormalSampler2D<NormalMethod::PolarModified>::transform(p);
    EXPECT_FLOAT_EQ(g.x, float(std::sqrt(-2.0 * std::log(0x1p-30 - 0x1p-62))));
    EXPECT_EQ(g.y, 0.0f);
}

TEST(NormalSampler2DModified, MatchesReference) { check_against_reference<NormalMethod::PolarModified>(); }

TEST(NormalSampler2DClassical, NearCentre)
{
    // The point next to the centre has the largest radius, √(−2 ln 2⁻⁶²) ≈ 9.27.
    const NormalVariates g = NormalSampler2D<NormalMethod::PolarClassical>::transform(DiscSampler::Point{0, -1, 1});
    EXPECT_EQ(g.x, 0.0f);
    EXPECT_FLOAT_EQ(g.y, float(-std::sqrt(-2.0 * std::log(0x1p-62))));

    // r² = 25 · 2⁻⁶²: the direction is kept, (3, −4) / 5.
    const NormalVariates h = NormalSampler2D<NormalMethod::PolarClassical>::transform(DiscSampler::Point{3, -4, 25});
    const double r = std::sqrt(-2.0 * std::log(25 * 0x1p-62));
    EXPECT_FLOAT_EQ(h.x, float(0.6 * r));
    EXPECT_FLOAT_EQ(h.y, float(-0.8 * r));
}

TEST(NormalSampler2DClassical, NearRim)
{
    // (1 − 2⁻³¹, 0): 1 − r² = 2⁻³⁰ − 2⁻⁶², the innermost rim point on an axis.
    const DiscSampler::Point p{0x7fff'ffff, 0, std::uint64_t{0x7fff'ffff} * 0x7fff'ffff};
    const double om = double((std::uint64_t{1} << 62) - p.r2) * 0x1p-62;
    const NormalVariates g = NormalSampler2D<NormalMethod::PolarClassical>::transform(p);
    const double r = std::sqrt(-2.0 * std::log1p(-om));
    EXPECT_NEAR(g.x, r, 3e-7 * r);
    EXPECT_EQ(g.y, 0.0f);
}

TEST(NormalSampler2DClassical, GeneratorFormSkipsCentre)
{
    // Only the exact centre is rejected; NearCentre covers the points next to it.
    Replay gen{{{0x8000'0000u, 0x8000'0000u}, {0xc000'0000u, 0x8000'0000u}}};
    const NormalVariates g = NormalSampler2D<NormalMethod::PolarClassical>::canonical(gen);
    EXPECT_EQ(gen.next, 2u);
    // Second point: (½, 0), r² = ¼.
    EXPECT_NEAR(g.x, 0.5 * classical_kernel(0.25), 1e-6);
    EXPECT_EQ(g.y, 0.0f);
}

TEST(NormalSampler2DClassical, MatchesReference) { check_against_reference<NormalMethod::PolarClassical>(); }

template <NormalMethod Mapping, class Real = double>
void check_moments()
{
    SplitMix sm{4};
    constexpr int n = 1'000'000;
    double m1 = 0, m2 = 0, m4 = 0, xy = 0;
    for (int i = 0; i < n; ++i)
    {
        const NormalVariates g = NormalSampler2D<Mapping, Real>::canonical(sm);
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

TEST(NormalSampler2DClassical, Moments) { check_moments<NormalMethod::PolarClassical>(); }
TEST(NormalSampler2DModified, Moments) { check_moments<NormalMethod::PolarModified>(); }

// ---- sample<Size> ----

// sample<Size> gives the points of successive canonical() calls, and draws no more candidates than they do.
template <NormalMethod Mapping, class Real, std::size_t Size>
void check_sized()
{
    using Sampler = NormalSampler2D<Mapping, Real>;
    SplitMix sized{7}, single{7};
    static_assert(std::is_same_v<decltype(Sampler{}.template sample<Size>(sized)), std::array<NormalVariates, Size>>);
    for (int i = 0; i < 1000; ++i)
    {
        for (const NormalVariates& v : Sampler{}.template sample<Size>(sized))
        {
            const NormalVariates n = Sampler::canonical(single);
            ASSERT_EQ(v.x, n.x);
            ASSERT_EQ(v.y, n.y);
        }
        ASSERT_EQ(sized.state, single.state);
    }
}

template <NormalMethod Mapping, class Real>
void check_sizes()
{
    check_sized<Mapping, Real, 1>();
    check_sized<Mapping, Real, 2>();
    check_sized<Mapping, Real, 3>();
    check_sized<Mapping, Real, 8>();
}

TEST(NormalSampler2DSized, ModifiedMatchesSingleDraws) { check_sizes<NormalMethod::PolarModified, double>(); }
TEST(NormalSampler2DSized, ClassicalMatchesSingleDraws) { check_sizes<NormalMethod::PolarClassical, double>(); }
TEST(NormalSampler2DSized, ModifiedFloatMatchesSingleDraws) { check_sizes<NormalMethod::PolarModified, float>(); }
TEST(NormalSampler2DSized, ClassicalFloatMatchesSingleDraws) { check_sizes<NormalMethod::PolarClassical, float>(); }

TEST(NormalSampler2DSized, SkipsRejectedPairs)
{
    // A pair outside the disc, before each accepted one: (½, 0) and then (0, ½).
    Replay gen{{{0u, 0u}, {0xc000'0000u, 0x8000'0000u}, {0u, 0u}, {0x8000'0000u, 0xc000'0000u}}};
    const auto [a, b] = NormalSampler2D<NormalMethod::PolarModified>{}.sample<2>(gen);
    EXPECT_EQ(gen.next, 4u);
    EXPECT_GT(a.x, 0.0f);
    EXPECT_EQ(a.y, 0.0f);
    EXPECT_EQ(b.x, 0.0f);
    EXPECT_GT(b.y, 0.0f);
}

// ---- NormalSampler2D in float ----

TEST(NormalSampler2DFloat, ModifiedMatchesReference) { check_against_reference<NormalMethod::PolarModified, float>(); }
TEST(NormalSampler2DFloat, ClassicalMatchesReference) { check_against_reference<NormalMethod::PolarClassical, float>(); }
TEST(NormalSampler2DFloat, ModifiedNearRim) { check_float_near_rim<NormalMethod::PolarModified>(); }
TEST(NormalSampler2DFloat, ClassicalNearRim) { check_float_near_rim<NormalMethod::PolarClassical>(); }
TEST(NormalSampler2DFloat, ModifiedMoments) { check_moments<NormalMethod::PolarModified, float>(); }
TEST(NormalSampler2DFloat, ClassicalMoments) { check_moments<NormalMethod::PolarClassical, float>(); }

TEST(NormalSampler2DFloat, OutermostPoint)
{
    // The largest accepted r², 2⁶² − 3: s rounds to 1 in float, but the complement is exact.
    const DiscSampler::Point p{337'817'755, 2'120'746'374, (std::uint64_t{1} << 62) - 3};
    expect_near_reference<NormalMethod::PolarModified, float>(p, tolerance<float>);
    expect_near_reference<NormalMethod::PolarClassical, float>(p, tolerance<float>);
}

TEST(NormalSampler2DFloat, Centre)
{
    // The modified mapping keeps the exact centre; the classical one skips it.
    Replay modified{{{0x8000'0000u, 0x8000'0000u}}};
    const NormalVariates g = NormalSampler2D<NormalMethod::PolarModified, float>::canonical(modified);
    EXPECT_EQ(g.x, 0.0f);
    EXPECT_EQ(g.y, 0.0f);

    Replay classical{{{0x8000'0000u, 0x8000'0000u}, {0x8000'0000u, 0x7fff'ffffu}}};
    const NormalVariates h = NormalSampler2D<NormalMethod::PolarClassical, float>::canonical(classical);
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
            const std::uint32_t a = sm(), b = sm();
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
    Repeat centre{0x8000'0000u, 0x7fff'ffffu};
    const DiscSampler::Point p = DiscSampler::sample<DiscMethod::Concentric>(centre);
    EXPECT_EQ(p.r2, 1u);
    const NormalVariates c = NormalSampler2D<NormalMethod::ConcentricClassical>::transform(p);
    EXPECT_FLOAT_EQ(c.x, float(std::sqrt(-2.0 * std::log(0x1p-62))));
    EXPECT_EQ(c.y, 0.0f);
}

template <class Real>
using ConcentricNormal = NormalSampler2D<NormalMethod::ConcentricModified, Real>;

TEST(NormalSampler2DConcentric, LargestRadius)
{
    Repeat edge{0xffff'ffffu, 0x8000'0000u};
    const float expected = float(std::sqrt(-2.0 * std::log(0x1p-31))); // about 6.56
    EXPECT_FLOAT_EQ((ConcentricNormal<double>::canonical(edge).x), expected);
    EXPECT_FLOAT_EQ((ConcentricNormal<float>::canonical(edge).x), expected);
}

// The normal variates of a pair of samples, from the definition. Exact enough next to the axes, the centre and the rim.
template <bool Classical>
NormalVariates concentric_normal_reference(std::uint32_t a, std::uint32_t b)
{
    const double x = (double(a) - 0x1p31 + 0.5) * 0x1p-31, y = (double(b) - 0x1p31 + 0.5) * 0x1p-31;
    const bool wide = std::abs(x) >= std::abs(y);
    const double p = wide ? x : y, q = wide ? y : x;
    const double angle = std::numbers::pi / 4 * (q / p);
    const double radius = Classical ? std::sqrt(-4 * std::log(std::abs(p))) : std::sqrt(-2 * std::log1p(-p * p));
    const float along = float(std::copysign(radius, p) * std::cos(angle)), across = float(std::copysign(radius, p) * std::sin(angle));
    return wide ? NormalVariates{along, across} : NormalVariates{across, along};
}

template <NormalMethod Method, class Real>
void check_concentric_normal()
{
    constexpr bool classical = Method == NormalMethod::ConcentricClassical;
    constexpr float relative = (std::is_same_v<Real, float> ? 8 : 2) * 0x1p-23f;
    const auto check = [&](std::uint32_t a, std::uint32_t b) {
        Repeat gen{a, b};
        const NormalVariates n = NormalSampler2D<Method, Real>::canonical(gen), expected = concentric_normal_reference<classical>(a, b);
        ASSERT_NEAR(n.x, expected.x, std::abs(expected.x) * relative) << a << ", " << b;
        ASSERT_NEAR(n.y, expected.y, std::abs(expected.y) * relative) << a << ", " << b;
    };
    const std::uint32_t edges[] = {0u, 1u, 127u, 0x4000'0000u, 0x7fff'ff00u, 0x7fff'fffeu, 0x7fff'ffffu, 0x8000'0000u,
                                   0x8000'0001u, 0x8000'00ffu, 0xc000'0000u, 0xffff'ff00u, 0xffff'fffeu, 0xffff'ffffu};
    for (const std::uint32_t a : edges)
        for (const std::uint32_t b : edges)
            ASSERT_NO_FATAL_FAILURE(check(a, b));
    SplitMix sm{11};
    for (int i = 0; i < 500'000; ++i) // each coordinate squeezed towards 0 by a factor of its own
    {
        const std::uint32_t a = sm(), b = sm(), shifts = sm();
        const auto near = [](std::uint32_t v, std::uint32_t shift) { return std::uint32_t(std::int32_t(v) >> shift) ^ 0x8000'0000u; };
        ASSERT_NO_FATAL_FAILURE(check(near(a, shifts % 32), near(b, (shifts >> 8) % 32)));
    }
}

// Every variate has a small relative error, however close to an axis, the centre or the rim the point is.
TEST(NormalSampler2DConcentric, RelativeErrorIsSmallEverywhere)
{
    check_concentric_normal<NormalMethod::ConcentricModified, double>();
    check_concentric_normal<NormalMethod::ConcentricModified, float>();
    check_concentric_normal<NormalMethod::ConcentricClassical, double>();
    check_concentric_normal<NormalMethod::ConcentricClassical, float>();
}

TEST(NormalSampler2DConcentric, LargestClassicalRadius)
{
    // The point next to the centre, at a radius of 2⁻³², is in the corner of its square ring.
    Repeat centre{0x8000'0000u, 0x8000'0000u};
    const float expected = float(std::sqrt(-2.0 * std::log(0x1p-64)) * std::sqrt(0.5)); // about 9.42 / √2
    const NormalVariates d = NormalSampler2D<NormalMethod::ConcentricClassical>::canonical(centre);
    EXPECT_FLOAT_EQ(d.x, expected);
    EXPECT_FLOAT_EQ(d.y, expected);
    const NormalVariates f = NormalSampler2D<NormalMethod::ConcentricClassical, float>::canonical(centre);
    EXPECT_FLOAT_EQ(f.x, expected);
    EXPECT_FLOAT_EQ(f.y, expected);
}

TEST(NormalSampler2DConcentric, SizedDrawsOnePointPerResult)
{
    Replay gen{{{0u, 0u}, {0xffff'ffffu, 0u}}};
    const auto v = ConcentricNormal<double>{}.sample<2>(gen);
    EXPECT_EQ(gen.next, 2u);
    EXPECT_LT(v[0].x, 0.0f);
    EXPECT_GT(v[1].x, 0.0f);
}

TEST(NormalSampler2DConcentric, Moments) { check_moments<NormalMethod::ConcentricModified, double>(); }
TEST(NormalSampler2DConcentric, FloatMoments) { check_moments<NormalMethod::ConcentricModified, float>(); }
TEST(NormalSampler2DConcentric, ClassicalMoments) { check_moments<NormalMethod::ConcentricClassical, double>(); }
TEST(NormalSampler2DConcentric, ClassicalFloatMoments) { check_moments<NormalMethod::ConcentricClassical, float>(); }

// ---- NormalMethod::InverseCDF ----

TEST(NormalSampler2DInverseCDF, IsTheDefault)
{
    static_assert(std::is_same_v<NormalSampler2D<>, NormalSampler2D<NormalMethod::InverseCDF, double>>);
}

TEST(NormalSampler2DInverseCDF, EachVariateFromItsOwnSample)
{
    using mmj::numerics::transform::Normal;
    // One pair per call. The replay fails if another is drawn.
    Replay gen{{{0u, 0xffff'ffffu}, {0x1234'5678u, 0x9abc'def0u}}};
    const NormalVariates ends = NormalSampler2D<>::canonical(gen);
    EXPECT_EQ(ends.x, -ends.y);
    EXPECT_NEAR(ends.y, 6.33796, 1e-5);
    const auto [a, b] = NormalSampler2D<NormalMethod::InverseCDF, float>::canonical(gen);
    EXPECT_EQ(a, Normal::quantile<float>(0x1234'5678u));
    EXPECT_EQ(b, Normal::quantile<float>(0x9abc'def0u));
}

TEST(NormalSampler2DInverseCDF, Moments) { check_moments<NormalMethod::InverseCDF, double>(); }
TEST(NormalSampler2DInverseCDF, FloatMoments) { check_moments<NormalMethod::InverseCDF, float>(); }
TEST(NormalSampler2DInverseCDF, SizedMatchesSingleDraws) { check_sizes<NormalMethod::InverseCDF, double>(); }
TEST(NormalSampler2DInverseCDF, SizedFloatMatchesSingleDraws) { check_sizes<NormalMethod::InverseCDF, float>(); }

// Lambert W on its principal branch, by bisection of w e^w = v, which rises for w >= -1.
double lambert_w(double v)
{
    double lo = -1, hi = 1 + std::log1p(std::max(v, 0.0));
    for (int i = 0; i < 100; ++i)
    {
        const double mid = 0.5 * (lo + hi);
        (mid * std::exp(mid) < v ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

// The scale factors have closed-form distribution functions. Evenly spaced inputs must come back from
// them, which bounds the distance between the two distributions everywhere, not only on average.
TEST(NormalPolarScale, FollowsItsDistribution)
{
    using namespace mmj::numerics::transform;
    for (std::uint32_t i = 0; i < 4096; ++i)
    {
        const std::uint32_t x = (i << 20) + (1u << 19);
        const double u = x * 0x1p-32;
        const auto z = [](float k) { return 0.5 * double(k) * double(k); };

        const double zc = z(NormalPolarScaleClassical::transform(x));
        ASSERT_NEAR(1 - lambert_w(zc) / zc, 1 - u, 1e-6) << x;  // falls as u rises
        const double zm = z(NormalPolarScaleModified::transform(x));
        ASSERT_NEAR(1 + lambert_w(-zm * std::exp(-zm)) / zm, u, 1e-6) << x;
    }
}

TEST(Normal, KnownValues)
{
    using mmj::numerics::transform::Normal;
    const auto at = [](double p) { return std::uint32_t(p * 0x1p32); };
    EXPECT_NEAR(Normal::transform(at(0.975)), 1.959963985, 1e-6);
    EXPECT_NEAR(Normal::transform(at(0.75)), 0.674489750, 1e-6);
    EXPECT_NEAR(Normal::transform(at(0.001)), -3.090232306, 1e-6);
    EXPECT_NEAR(Normal::quantile<float>(at(0.001)), -3.090232306, 2e-6);
    // The middle two inputs are half a step either side of the median, where the slope is √(2π).
    EXPECT_FLOAT_EQ(Normal::transform(0x8000'0000u), float(0x1p-33 * std::sqrt(2 * std::numbers::pi)));
}

// The baseline has the ends that the other versions avoid.
TEST(Normal, StandardIsInfiniteAtTheEnds)
{
    using mmj::numerics::transform::Normal;
    EXPECT_EQ(Normal::standard(0), -std::numeric_limits<float>::infinity());
    EXPECT_EQ(Normal::standard(0xffff'ffffu), std::numeric_limits<float>::infinity());
    // u rounds to 1 for exactly the last 128 inputs.
    EXPECT_EQ(Normal::standard(0xffff'ff80u), std::numeric_limits<float>::infinity());
    EXPECT_TRUE(std::isfinite(Normal::standard(0xffff'ff7fu)));
    EXPECT_TRUE(std::isfinite(Normal::standard(1)));
}

// Where u is a multiple of 2⁻¹⁶, it converts to float exactly, so PPND7 keeps its published accuracy: about 1 part in 10⁷,
// and here the rounding of the arithmetic in float.
TEST(Normal, StandardIsPpnd7)
{
    using mmj::numerics::transform::Normal;
    for (std::uint32_t i = 1; i < 0x1'0000u; ++i)
    {
        const double u = double(i) * 0x1p-16;
        const double v = Normal::standard(i << 16);
        // The slope of Φ turns an error in v into one in u. Compared on the side of the nearer end.
        const double tail = 0.5 * std::erfc(std::abs(v) / std::numbers::sqrt2);
        const double density = std::exp(-v * v / 2) / std::sqrt(2 * std::numbers::pi);
        ASSERT_LE(std::abs(tail - std::min(u, 1 - u)) / density, 1e-6 * std::abs(v)) << i;
        ASSERT_EQ(std::signbit(v), u < 0.5) << i;
    }
}

// Φ(Φ⁻¹(u)) = u, with Φ from the standard library's erfc. This does not depend on either approximation.
TEST(Normal, InvertsTheDistributionFunction)
{
    using mmj::numerics::transform::Normal;
    for (std::uint64_t i = 0; i < (std::uint64_t{1} << 31); i += 21'001)
    {
        const auto x = std::uint32_t(i);
        const double u = (double(x) + 0.5) * 0x1p-32;
        for (const float v : {Normal::accurate(x), Normal::reference(x), Normal::quantile<float>(x)})
        {
            // A relative error e in the variate v moves Φ(v) by up to about e (v² + 1) of itself in the tail.
            const double phi = 0.5 * std::erfc(-double(v) / std::numbers::sqrt2);
            ASSERT_NEAR(phi, u, 7 * 0x1p-23 * (double(v) * v + 1) * u) << x;
        }
    }
}

// ---- NormalF ----

TEST(NormalF, InfiniteOnlyAtTheEnds)
{
    using mmj::numerics::transform::NormalF;
    constexpr float inf = std::numeric_limits<float>::infinity();
    for (const auto f : {NormalF::standard, NormalF::accurate, NormalF::transform, NormalF::reference})
    {
        EXPECT_EQ(f(0.0f), -inf);
        EXPECT_EQ(f(-0.0f), -inf);
        EXPECT_EQ(f(1.0f), inf);
        EXPECT_EQ(f(0.5f), 0.0f);
        // The next floats inwards.
        EXPECT_NEAR(f(std::numeric_limits<float>::denorm_min()), -14.1214264, 1e-5);
        EXPECT_NEAR(f(1.0f - 0x1p-24f), 5.294704, 1e-5);
    }
}

// Φ(Φ⁻¹(u)) = u, over every binade down to the smallest subnormal. As above, the bound turns a relative error in the
// variate into one in Φ. In the lower tail Φ is compared directly, and in the upper one 1 − Φ.
TEST(NormalF, InvertsTheDistributionFunction)
{
    using mmj::numerics::transform::NormalF;
    for (std::uint32_t bits = 1; bits < 0x3f80'0000u; bits += 10'007)
    {
        const float u = std::bit_cast<float>(bits);
        const double p = u < 0.5f ? double(u) : 1.0 - double(u);
        for (const float v : {NormalF::standard(u), NormalF::accurate(u), NormalF::reference(u)})
        {
            const double phi = 0.5 * std::erfc(std::abs(double(v)) / std::numbers::sqrt2);
            ASSERT_NEAR(phi, p, 8 * 0x1p-23 * (double(v) * v + 1) * p) << u;
            ASSERT_EQ(v < 0.0f, u < 0.5f) << u;
        }
    }
}

// 1 − u is exact for these u, so both sides see the same distance from the end.
TEST(NormalF, Symmetric)
{
    using mmj::numerics::transform::NormalF;
    for (std::uint32_t i = 1; i <= 0x80'0000u; i += 7)
    {
        const float u = float(i) * 0x1p-24f;
        ASSERT_EQ(NormalF::accurate(1.0f - u), -NormalF::accurate(u)) << u;
        ASSERT_EQ(NormalF::reference(1.0f - u), -NormalF::reference(u)) << u;
    }
}

// Where u has the same value for both, the integer and float classes agree: u = (x + ½) / 2³² is exact in float when
// x + ½ has at most 24 bits.
TEST(NormalF, AgreesWithNormal)
{
    using mmj::numerics::transform::Normal;
    using mmj::numerics::transform::NormalF;
    for (std::uint32_t x = 0; x < 0x80'0000u; x += 5)
    {
        const float u = (float(x) + 0.5f) * 0x1p-32f;
        ASSERT_EQ(NormalF::reference(u), Normal::reference(x)) << x;
        ASSERT_EQ(NormalF::accurate(u), Normal::accurate(x)) << x;
    }
}

TEST(Normal, SymmetricAndIncreasing)
{
    using mmj::numerics::transform::Normal;
    float last = -7;
    for (std::uint64_t i = 0; i < (std::uint64_t{1} << 32); i += 65'537)
    {
        const auto x = std::uint32_t(i);
        ASSERT_EQ(Normal::accurate(x), -Normal::accurate(~x)) << x;
        ASSERT_EQ(Normal::quantile<float>(x), -Normal::quantile<float>(~x)) << x;
        ASSERT_GT(Normal::accurate(x), last) << x;
        last = Normal::accurate(x);
    }
}

// ---- goodness of fit, for every method ----

// The Anderson–Darling statistic of probabilities that should be uniform on [0, 1]. Each is given with its
// complement, so that both tails keep their precision. It weights the tails more than most tests do.
double anderson_darling(std::vector<std::pair<double, double>> p)
{
    std::sort(p.begin(), p.end());
    const std::size_t n = p.size();
    double sum = 0;
    for (std::size_t i = 0; i < n; ++i)
        sum += (2.0 * double(i) + 1.0) * (std::log(p[i].first) + std::log(p[n - 1 - i].second));
    return -double(n) - sum / double(n);
}

template <NormalMethod Method, class Real>
void check_fit()
{
    constexpr int n = 200'000;
    constexpr double limit = 6.0;  // exceeded with probability 0.1% for a fully specified distribution
    SplitMix sm{11};
    std::vector<std::pair<double, double>> x, y, radius, angle;
    double xy = 0, x2y2 = 0;
    const auto phi = [](double v) {
        return std::pair{0.5 * std::erfc(-v / std::numbers::sqrt2), 0.5 * std::erfc(v / std::numbers::sqrt2)};
    };
    for (int i = 0; i < n; ++i)
    {
        const NormalVariates g = NormalSampler2D<Method, Real>::canonical(sm);
        const double a = g.x, b = g.y, half_r2 = (a * a + b * b) / 2;
        x.push_back(phi(a));
        y.push_back(phi(b));
        // For an independent pair, r²/2 is exponential and the angle is uniform.
        radius.emplace_back(-std::expm1(-half_r2), std::exp(-half_r2));
        const double t = std::atan2(b, a) / (2 * std::numbers::pi) + 0.5;
        angle.emplace_back(t, 1 - t);
        xy += a * b;
        x2y2 += (a * a - 1) * (b * b - 1);
    }
    EXPECT_LT(anderson_darling(x), limit);
    EXPECT_LT(anderson_darling(y), limit);
    EXPECT_LT(anderson_darling(radius), limit);
    EXPECT_LT(anderson_darling(angle), limit);
    // Neither the variates nor their squares are correlated: each sum is within 4 standard deviations of 0.
    EXPECT_LT(std::abs(xy), 4 * std::sqrt(double(n)));
    EXPECT_LT(std::abs(x2y2), 4 * 2 * std::sqrt(double(n)));
}

template <NormalMethod... Methods>
void check_fits() { (check_fit<Methods, double>(), ...); (check_fit<Methods, float>(), ...); }

TEST(NormalSampler2D, GoodnessOfFit)
{
    check_fits<NormalMethod::InverseCDF, NormalMethod::PolarModified, NormalMethod::PolarClassical,
               NormalMethod::ConcentricModified, NormalMethod::ConcentricClassical>();
}

// ---- the polar formulas (transform/normal_polar_scale.hpp) ----

TEST(NormalPolarScale, FloatOverloads)
{
    using mmj::numerics::transform::NormalPolarScaleClassical;
    using mmj::numerics::transform::NormalPolarScaleModified;
    static_assert(std::is_same_v<decltype(NormalPolarScaleClassical::scale(0.5f, 0.5f)), float>);
    static_assert(std::is_same_v<decltype(NormalPolarScaleModified::scale_from_complement(0.5f)), float>);
    static_assert(std::is_same_v<decltype(NormalPolarScaleModified::scale_from_complement(0.5)), double>);
    EXPECT_TRUE(std::isinf(NormalPolarScaleClassical::scale(0.0f, 1.0f)));
    EXPECT_FLOAT_EQ(NormalPolarScaleModified::scale_from_complement(1.0f), std::sqrt(2.0f)); // the limit, not 0/0
    // u = 1 − 2⁻⁴⁰ rounds to 1; the complement still gives √(2 · 2⁻⁴⁰).
    EXPECT_FLOAT_EQ(NormalPolarScaleClassical::scale(1.0f, 0x1p-40f), std::sqrt(2.0f) * 0x1p-20f);
}

// ---- the polar formulas in double (transform/normal_polar_scale.hpp) ----

TEST(NormalPolarScale, MatchesScalarReference)
{
    using mmj::numerics::transform::NormalPolarScaleClassical;
    using mmj::numerics::transform::NormalPolarScaleModified;
    // Every 32-bit input is exact in double, and so is its complement.
    for (std::uint64_t x = 1; x < (std::uint64_t{1} << 32); x += 65'521)
    {
        const double u = double(x) * 0x1p-32;
        ASSERT_EQ(float(NormalPolarScaleClassical::scale(u)), NormalPolarScaleClassical::reference(std::uint32_t(x))) << x;
        ASSERT_EQ(float(NormalPolarScaleModified::scale_from_complement(1.0 - u)), NormalPolarScaleModified::reference(std::uint32_t(x))) << x;
    }
}

TEST(NormalPolarScale, Ends)
{
    using mmj::numerics::transform::NormalPolarScaleClassical;
    using mmj::numerics::transform::NormalPolarScaleModified;
    EXPECT_TRUE(std::isinf(NormalPolarScaleClassical::scale(0.0)));
    EXPECT_DOUBLE_EQ(NormalPolarScaleModified::scale_from_complement(1.0), std::sqrt(2.0)); // the limit, not 0/0
    EXPECT_DOUBLE_EQ(NormalPolarScaleModified::scale_from_complement(1.0 - 0x1p-53), std::sqrt(2.0));
}

// ---- selecting a version of a transform class (transform/accuracy.hpp) ----

namespace {

using namespace mmj::numerics::transform;

static_assert(HasAccuracy<CosineHemisphere, Accuracy::Improved>);
static_assert(HasAccuracy<UniformHemisphere, Accuracy::Improved>);
static_assert(HasAccuracy<UniformSphere, Accuracy::Improved>);
static_assert(!HasAccuracy<Exponential, Accuracy::Improved>);
static_assert(HasAccuracy<Normal, Accuracy::Improved>);
static_assert(!HasAccuracy<Gumbel, Accuracy::Improved>);
static_assert(HasAccuracy<Lognormal, Accuracy::Improved>);
static_assert(!HasAccuracy<NormalPolarScaleClassical, Accuracy::Improved>);
static_assert(!HasAccuracy<NormalPolarScaleModified, Accuracy::Improved>);
static_assert(!HasAccuracy<NormalF, Accuracy::Improved>);
static_assert(!HasAccuracy<UniformHemisphereF, Accuracy::Improved>);
static_assert(!HasAccuracy<UniformHemisphereComplementF, Accuracy::Improved>);
static_assert(std::is_same_v<InputType<NormalPolarScaleClassical>, std::uint32_t>);
static_assert(std::is_same_v<InputType<UniformHemisphereF>, float>);
static_assert(std::is_same_v<InputType<NormalF>, float>);

template <class D>
struct AccuracySelection : testing::Test {};

using Transforms = testing::Types<CosineHemisphere, Exponential, Gumbel, Lognormal, Normal, NormalF, NormalPolarScaleClassical, NormalPolarScaleModified, UniformHemisphere,
                                     UniformHemisphereF, UniformHemisphereComplementF, UniformSphere>;

} // namespace

TYPED_TEST_SUITE(AccuracySelection, Transforms);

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
            // The absolute part is for the normal variate next to the median, which the baseline rounds to 0.
            ASSERT_NEAR((evaluate<TypeParam, A>(x)), r, 1e-4f * std::abs(r) + 1e-9f) << to_string(A) << " at " << x;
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
