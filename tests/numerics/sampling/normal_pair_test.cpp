// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <numbers>
#include <cstdint>
#include <utility>
#include <vector>

#include "numerics/sampling/normal_pair.hpp"

using namespace mmj::numerics::sampling;

namespace {

// Replays a fixed list of pairs, then fails the test if more are asked for.
struct replay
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
struct splitmix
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

double modified_kernel(double s) { return s == 0 ? std::sqrt(2.0) : std::sqrt(-2.0 * std::log1p(-s) / s); }
double classic_kernel(double s) { return std::sqrt(-2.0 * std::log(s) / s); }

} // namespace

TEST(UnitDiscRejection, RejectsOutsideAndRim)
{
    // (−1, −1) is outside; (−1, 0) is on the rim, r² = 1; (1 − 2⁻³¹, 0) is inside.
    replay gen{{{0u, 0u}, {0u, 0x8000'0000u}, {0xffff'ffffu, 0x8000'0000u}}};
    const disc_point p = unit_disc_rejection(gen);
    EXPECT_EQ(gen.next, 3u);
    EXPECT_EQ(p.x, 0x7fff'ffff);
    EXPECT_EQ(p.y, 0);
    EXPECT_EQ(p.r2, std::uint64_t{0x7fff'ffff} * 0x7fff'ffff);
    EXPECT_EQ(p.u(), 0xffff'fffcu); // ⌊(2³¹ − 1)² / 2³⁰⌋
}

TEST(UnitDiscRejection, RejectsCoordinateOfMinusOne)
{
    // A sample of 0 maps to the coordinate −1 (−2³¹). With the other coordinate 0, r² = 1 exactly;
    // with any other value, r² > 1. Every such candidate is rejected.
    replay gen{{{0u, 0x8000'0000u}, {0x8000'0000u, 0u}, {0u, 0x8000'0001u}, {0u, 0xffff'ffffu}, {0x8000'0001u, 0x8000'0000u}}};
    const disc_point p = unit_disc_rejection(gen);
    EXPECT_EQ(gen.next, 5u);
    EXPECT_EQ(p.x, 1);
    EXPECT_EQ(p.y, 0);
    EXPECT_EQ(p.u(), 0u);
}

TEST(UnitDiscRejection, LargestAcceptedRadiusOnAxis)
{
    // The largest r² accepted on an axis is (2³¹ − 1)², from a sample of 1 (coordinate −1 + 2⁻³¹).
    replay gen{{{1u, 0x8000'0000u}}};
    const disc_point p = unit_disc_rejection(gen);
    EXPECT_EQ(p.x, -0x7fff'ffff);
    EXPECT_LT(p.r2, std::uint64_t{1} << 62);
    EXPECT_EQ(p.u(), 0xffff'fffcu);
}

TEST(DiscPoint, Valid)
{
    static_assert(disc_point{0, 0, 0}.valid());
    static_assert(disc_point{0, 0, (std::uint64_t{1} << 62) - 1}.valid());
    static_assert(!disc_point{-0x7fff'ffff - 1, 0, std::uint64_t{1} << 62}.valid()); // (−1, 0), on the rim
    static_assert(!disc_point{0, 0, ~std::uint64_t{0}}.valid());

    // Every accepted point is valid.
    splitmix sm{5};
    for (int i = 0; i < 100'000; ++i)
        ASSERT_TRUE(unit_disc_rejection(sm).valid());
}

TEST(UnitDiscRejection, CentreAndAcceptRate)
{
    replay gen{{{0x8000'0000u, 0x8000'0000u}}};
    const disc_point p = unit_disc_rejection(gen);
    EXPECT_EQ(p.x, 0);
    EXPECT_EQ(p.y, 0);
    EXPECT_EQ(p.r2, 0u);

    splitmix sm{1};
    std::size_t drawn = 0;
    auto counting = [&] { ++drawn; return sm(); };
    constexpr int n = 200'000;
    for (int i = 0; i < n; ++i)
        (void)unit_disc_rejection(counting);
    EXPECT_NEAR(double(n) / double(drawn), std::numbers::pi / 4, 0.005);
}

TEST(NormalPolarModifiedPair, CentreMapsToOrigin)
{
    const normal_pair g = normal_polar_modified_pair(disc_point{0, 0, 0});
    EXPECT_EQ(g.x, 0.0f);
    EXPECT_EQ(g.y, 0.0f);

    // A point with r² below 2⁻³² keeps its resolution: it is scaled by √2.
    const normal_pair h = normal_polar_modified_pair(disc_point{3, -4, 25});
    EXPECT_FLOAT_EQ(h.x, float(3 * 0x1p-31 * std::sqrt(2.0)));
    EXPECT_FLOAT_EQ(h.y, float(-4 * 0x1p-31 * std::sqrt(2.0)));
}

TEST(NormalPolarModifiedPair, MatchesDoubleReference)
{
    splitmix sm{2};
    for (int i = 0; i < 1'000'000; ++i)
    {
        const disc_point p = unit_disc_rejection(sm);
        const double s = double(p.r2) * 0x1p-62;
        const double sq = double(p.u()) * 0x1p-32;
        const normal_pair g = normal_polar_modified_pair(p);
        // The kernel is evaluated at the rounded-down u, so compare with that; the direction is exact.
        const double k = modified_kernel(p.u() == 0 ? 0x1p-32 : sq);
        const double rx = p.x * 0x1p-31 * k, ry = p.y * 0x1p-31 * k;
        const double tol = 4e-7 * std::hypot(rx, ry) + 1e-30;
        ASSERT_NEAR(g.x, rx, tol) << "s=" << s;
        ASSERT_NEAR(g.y, ry, tol) << "s=" << s;
    }
}

TEST(NormalPolarPair, RadiusIsKernelRadiusNearCentre)
{
    const disc_point p{0, 0x8000, std::uint64_t{0x8000} * 0x8000}; // r² = 2⁻³², u = 1
    const normal_pair g = normal_polar_pair(p);
    EXPECT_NEAR(std::hypot(g.x, g.y), std::sqrt(-2.0 * std::log(0x1p-32)), 1e-5);

    // r² = 1.9 · 2⁻³², which also rounds down to u = 1: the radius is still the kernel's radius at u = 1.
    const disc_point q{0, 0xb06e, std::uint64_t{0xb06e} * 0xb06e};
    ASSERT_EQ(q.u(), 1u);
    const normal_pair h = normal_polar_pair(q);
    EXPECT_NEAR(std::hypot(h.x, h.y), std::sqrt(-2.0 * std::log(0x1p-32)), 1e-5);
    EXPECT_EQ(h.x, 0.0f);
    EXPECT_GT(h.y, 0.0f);
}

TEST(NormalPolarPair, GeneratorFormSkipsCentre)
{
    replay gen{{{0x8000'0000u, 0x8000'0000u}, {0xc000'0000u, 0x8000'0000u}}};
    const normal_pair g = normal_polar_pair(gen);
    EXPECT_EQ(gen.next, 2u);
    // Second point: (½, 0), r² = ¼.
    EXPECT_NEAR(g.x, 0.5 * classic_kernel(0.25), 1e-6);
    EXPECT_EQ(g.y, 0.0f);
}

TEST(NormalPolarPair, MatchesDoubleReference)
{
    splitmix sm{3};
    for (int i = 0; i < 1'000'000; ++i)
    {
        const disc_point p = unit_disc_rejection(sm);
        if (p.u() < (1u << 24))
            continue; // covered by RadiusIsKernelRadiusNearCentre
        const double k = classic_kernel(double(p.u()) * 0x1p-32);
        const double rx = p.x * 0x1p-31 * k, ry = p.y * 0x1p-31 * k;
        const normal_pair g = normal_polar_pair(p);
        const double tol = 4e-7 * std::hypot(rx, ry) + 1e-30;
        ASSERT_NEAR(g.x, rx, tol);
        ASSERT_NEAR(g.y, ry, tol);
    }
}

TEST(NormalPair, Moments)
{
    for (int classic = 0; classic < 2; ++classic)
    {
        splitmix sm{4};
        constexpr int n = 1'000'000;
        double m1 = 0, m2 = 0, m4 = 0, xy = 0;
        for (int i = 0; i < n; ++i)
        {
            const normal_pair g = classic ? normal_polar_pair(sm) : normal_polar_modified_pair(sm);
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
        EXPECT_NEAR(m1 / N, 0.0, 0.005) << classic;
        EXPECT_NEAR(m2 / N, 1.0, 0.01) << classic;
        EXPECT_NEAR(m4 / N, 3.0, 0.05) << classic;
        EXPECT_NEAR(xy / n, 0.0, 0.005) << classic;
    }
}
