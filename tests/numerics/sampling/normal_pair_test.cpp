// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <numbers>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <mmj/numerics/distribution/accuracy.hpp>
#include <mmj/numerics/distribution/cosine_hemisphere.hpp>
#include <mmj/numerics/distribution/exponential.hpp>
#include <mmj/numerics/distribution/normal.hpp>
#include <mmj/numerics/distribution/uniform_hemisphere.hpp>
#include <mmj/numerics/distribution/uniform_sphere.hpp>
#include <mmj/numerics/sampling/normal_pair.hpp>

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

double modified_kernel(double s) { return s == 0 ? std::sqrt(2.0) : std::sqrt(-2.0 * std::log1p(-s) / s); }
double classic_kernel(double s) { return std::sqrt(-2.0 * std::log(s) / s); }

} // namespace

TEST(UnitDisc, RejectsOutsideAndRim)
{
    // (−1, −1) is outside; (−1, 0) is on the rim, r² = 1; (1 − 2⁻³¹, 0) is inside.
    Replay gen{{{0u, 0u}, {0u, 0x8000'0000u}, {0xffff'ffffu, 0x8000'0000u}}};
    const UnitDisc::Point p = UnitDisc::sample(gen);
    EXPECT_EQ(gen.next, 3u);
    EXPECT_EQ(p.x, 0x7fff'ffff);
    EXPECT_EQ(p.y, 0);
    EXPECT_EQ(p.r2, std::uint64_t{0x7fff'ffff} * 0x7fff'ffff);
    EXPECT_EQ(p.u(), 0xffff'fffcu); // ⌊(2³¹ − 1)² / 2³⁰⌋
}

TEST(UnitDisc, RejectsCoordinateOfMinusOne)
{
    // A sample of 0 maps to the coordinate −1 (−2³¹). With the other coordinate 0, r² = 1 exactly;
    // with any other value, r² > 1. Every such candidate is rejected.
    Replay gen{{{0u, 0x8000'0000u}, {0x8000'0000u, 0u}, {0u, 0x8000'0001u}, {0u, 0xffff'ffffu}, {0x8000'0001u, 0x8000'0000u}}};
    const UnitDisc::Point p = UnitDisc::sample(gen);
    EXPECT_EQ(gen.next, 5u);
    EXPECT_EQ(p.x, 1);
    EXPECT_EQ(p.y, 0);
    EXPECT_EQ(p.u(), 0u);
}

TEST(UnitDisc, LargestAcceptedRadiusOnAxis)
{
    // The largest r² accepted on an axis is (2³¹ − 1)², from a sample of 1 (coordinate −1 + 2⁻³¹).
    Replay gen{{{1u, 0x8000'0000u}}};
    const UnitDisc::Point p = UnitDisc::sample(gen);
    EXPECT_EQ(p.x, -0x7fff'ffff);
    EXPECT_LT(p.r2, std::uint64_t{1} << 62);
    EXPECT_EQ(p.u(), 0xffff'fffcu);
}

TEST(UnitDisc, PointValid)
{
    static_assert(UnitDisc::Point{0, 0, 0}.valid());
    static_assert(UnitDisc::Point{0, 0, (std::uint64_t{1} << 62) - 1}.valid());
    static_assert(!UnitDisc::Point{-0x7fff'ffff - 1, 0, std::uint64_t{1} << 62}.valid()); // (−1, 0), on the rim
    static_assert(!UnitDisc::Point{0, 0, ~std::uint64_t{0}}.valid());

    // Every accepted point is valid.
    SplitMix sm{5};
    for (int i = 0; i < 100'000; ++i)
        ASSERT_TRUE(UnitDisc::sample(sm).valid());
}

TEST(UnitDisc, CentreAndAcceptRate)
{
    Replay gen{{{0x8000'0000u, 0x8000'0000u}}};
    const UnitDisc::Point p = UnitDisc::sample(gen);
    EXPECT_EQ(p.x, 0);
    EXPECT_EQ(p.y, 0);
    EXPECT_EQ(p.r2, 0u);

    SplitMix sm{1};
    std::size_t drawn = 0;
    auto counting = [&] { ++drawn; return sm(); };
    constexpr int n = 200'000;
    for (int i = 0; i < n; ++i)
        (void)UnitDisc::sample(counting);
    EXPECT_NEAR(double(n) / double(drawn), std::numbers::pi / 4, 0.005);
}

TEST(NormalPairModified, CentreMapsToOrigin)
{
    const NormalVariates g = NormalPair<PolarMapping::Modified>::from_disc(UnitDisc::Point{0, 0, 0});
    EXPECT_EQ(g.x, 0.0f);
    EXPECT_EQ(g.y, 0.0f);

    // A point with r² below 2⁻³² keeps its resolution: it is scaled by √2.
    const NormalVariates h = NormalPair<PolarMapping::Modified>::from_disc(UnitDisc::Point{3, -4, 25});
    EXPECT_FLOAT_EQ(h.x, float(3 * 0x1p-31 * std::sqrt(2.0)));
    EXPECT_FLOAT_EQ(h.y, float(-4 * 0x1p-31 * std::sqrt(2.0)));
}

TEST(NormalPairModified, MatchesDoubleReference)
{
    SplitMix sm{2};
    for (int i = 0; i < 1'000'000; ++i)
    {
        const UnitDisc::Point p = UnitDisc::sample(sm);
        const double s = double(p.r2) * 0x1p-62;
        const double sq = double(p.u()) * 0x1p-32;
        const NormalVariates g = NormalPair<PolarMapping::Modified>::from_disc(p);
        // The kernel is evaluated at the rounded-down u, so compare with that; the direction is exact.
        const double k = modified_kernel(p.u() == 0 ? 0x1p-32 : sq);
        const double rx = p.x * 0x1p-31 * k, ry = p.y * 0x1p-31 * k;
        const double tol = 4e-7 * std::hypot(rx, ry) + 1e-30;
        ASSERT_NEAR(g.x, rx, tol) << "s=" << s;
        ASSERT_NEAR(g.y, ry, tol) << "s=" << s;
    }
}

TEST(NormalPairClassic, RadiusIsKernelRadiusNearCentre)
{
    const UnitDisc::Point p{0, 0x8000, std::uint64_t{0x8000} * 0x8000}; // r² = 2⁻³², u = 1
    const NormalVariates g = NormalPair<PolarMapping::Classic>::from_disc(p);
    EXPECT_NEAR(std::hypot(g.x, g.y), std::sqrt(-2.0 * std::log(0x1p-32)), 1e-5);

    // r² = 1.9 · 2⁻³², which also rounds down to u = 1: the radius is still the kernel's radius at u = 1.
    const UnitDisc::Point q{0, 0xb06e, std::uint64_t{0xb06e} * 0xb06e};
    ASSERT_EQ(q.u(), 1u);
    const NormalVariates h = NormalPair<PolarMapping::Classic>::from_disc(q);
    EXPECT_NEAR(std::hypot(h.x, h.y), std::sqrt(-2.0 * std::log(0x1p-32)), 1e-5);
    EXPECT_EQ(h.x, 0.0f);
    EXPECT_GT(h.y, 0.0f);
}

TEST(NormalPairClassic, GeneratorFormSkipsCentre)
{
    Replay gen{{{0x8000'0000u, 0x8000'0000u}, {0xc000'0000u, 0x8000'0000u}}};
    const NormalVariates g = NormalPair<PolarMapping::Classic>::sample(gen);
    EXPECT_EQ(gen.next, 2u);
    // Second point: (½, 0), r² = ¼.
    EXPECT_NEAR(g.x, 0.5 * classic_kernel(0.25), 1e-6);
    EXPECT_EQ(g.y, 0.0f);
}

TEST(NormalPairClassic, MatchesDoubleReference)
{
    SplitMix sm{3};
    for (int i = 0; i < 1'000'000; ++i)
    {
        const UnitDisc::Point p = UnitDisc::sample(sm);
        if (p.u() < (1u << 24))
            continue; // covered by RadiusIsKernelRadiusNearCentre
        const double k = classic_kernel(double(p.u()) * 0x1p-32);
        const double rx = p.x * 0x1p-31 * k, ry = p.y * 0x1p-31 * k;
        const NormalVariates g = NormalPair<PolarMapping::Classic>::from_disc(p);
        const double tol = 4e-7 * std::hypot(rx, ry) + 1e-30;
        ASSERT_NEAR(g.x, rx, tol);
        ASSERT_NEAR(g.y, ry, tol);
    }
}

template <PolarMapping Mapping>
void check_moments()
{
    SplitMix sm{4};
    constexpr int n = 1'000'000;
    double m1 = 0, m2 = 0, m4 = 0, xy = 0;
    for (int i = 0; i < n; ++i)
    {
        const NormalVariates g = NormalPair<Mapping>::sample(sm);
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

TEST(NormalPairClassic, Moments) { check_moments<PolarMapping::Classic>(); }
TEST(NormalPairModified, Moments) { check_moments<PolarMapping::Modified>(); }

// ---- selecting a version of a distribution class (distribution/accuracy.hpp) ----

namespace {

using namespace mmj::numerics::distribution;

static_assert(HasAccuracy<CosineHemisphere, Accuracy::Improved>);
static_assert(HasAccuracy<UniformHemisphere, Accuracy::Improved>);
static_assert(HasAccuracy<UniformSphere, Accuracy::Improved>);
static_assert(!HasAccuracy<Exponential, Accuracy::Improved>);
static_assert(!HasAccuracy<NormalPolar, Accuracy::Improved>);
static_assert(!HasAccuracy<NormalPolarModified, Accuracy::Improved>);
static_assert(!HasAccuracy<UniformHemisphereFloat, Accuracy::Improved>);
static_assert(!HasAccuracy<UniformHemisphereReverseFloat, Accuracy::Improved>);
static_assert(std::is_same_v<InputType<NormalPolar>, std::uint32_t>);
static_assert(std::is_same_v<InputType<UniformHemisphereFloat>, float>);

template <class D>
struct AccuracySelection : testing::Test {};

using Distributions = testing::Types<CosineHemisphere, Exponential, NormalPolar, NormalPolarModified, UniformHemisphere,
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

TEST(AccuracySelection, CallsTheNamedFunction)
{
    // At this input the four versions give four different results, so a mix-up would show.
    constexpr std::uint32_t x = 0xffff'ff00u;
    EXPECT_EQ((evaluate<UniformHemisphere, Accuracy::Standard>(x)), UniformHemisphere::standard(x));
    EXPECT_EQ((evaluate<UniformHemisphere, Accuracy::Improved>(x)), UniformHemisphere::improved(x));
    EXPECT_EQ((evaluate<UniformHemisphere, Accuracy::Accurate>(x)), UniformHemisphere::accurate(x));
    EXPECT_EQ((evaluate<UniformHemisphere, Accuracy::Reference>(x)), UniformHemisphere::reference(x));
}
