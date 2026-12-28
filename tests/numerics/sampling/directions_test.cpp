// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include <mmj/numerics/sampling/directions.hpp>
#include <mmj/numerics/sampling/normal_distribution.hpp>

using namespace mmj::numerics::sampling;

namespace {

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

struct Ref3 { double x, y, z; };

Ref3 cosine_ref(DiscSampler::Point p, double s) { return {p.x * 0x1p-31, p.y * 0x1p-31, std::sqrt(1 - s)}; }
Ref3 hemi_ref(DiscSampler::Point p, double s) { double k = std::sqrt(2 - s); return {p.x * 0x1p-31 * k, p.y * 0x1p-31 * k, 1 - s}; }
Ref3 sphere_ref(DiscSampler::Point p, double s) { double k = 2 * std::sqrt(1 - s); return {p.x * 0x1p-31 * k, p.y * 0x1p-31 * k, 1 - 2 * s}; }

template <class Sampler, class R>
void check_against_reference(R ref, std::uint64_t seed)
{
    SplitMix sm{seed};
    for (int i = 0; i < 1'000'000; ++i)
    {
        const DiscSampler::Point p = DiscSampler::sample(sm);
        // r² from the exact integer: long double keeps all 62 bits on x86; double rounds once.
        const double s = static_cast<double>(static_cast<long double>(p.r2) * 0x1p-62L);
        const Ref3 r = ref(p, s);
        const UnitVector v = Sampler::transform(p);
        // Each component is within a few float ulp of the reference, relative to its own size.
        ASSERT_NEAR(v.x, r.x, 3e-7 * std::abs(r.x) + 1e-37);
        ASSERT_NEAR(v.y, r.y, 3e-7 * std::abs(r.y) + 1e-37);
        ASSERT_NEAR(v.z, r.z, 3e-7 * std::abs(r.z) + 1e-37);
        ASSERT_NEAR(double(v.x) * v.x + double(v.y) * v.y + double(v.z) * v.z, 1.0, 5e-7);
    }
}

} // namespace

TEST(Directions, CosineHemisphereMatchesReference) { check_against_reference<CosineHemisphereSampler>(cosine_ref, 11); }
TEST(Directions, UniformHemisphereMatchesReference) { check_against_reference<UniformHemisphereSampler>(hemi_ref, 12); }
TEST(Directions, UniformSphereMatchesReference) { check_against_reference<UniformSphereSampler>(sphere_ref, 13); }

TEST(Directions, CentreAndRim)
{
    const DiscSampler::Point centre{0, 0, 0};
    const UnitVector c = CosineHemisphereSampler::transform(centre);
    EXPECT_EQ(c.z, 1.0f);
    const UnitVector h = UniformHemisphereSampler::transform(centre);
    EXPECT_EQ(h.z, 1.0f);
    const UnitVector s = UniformSphereSampler::transform(centre);
    EXPECT_EQ(s.z, 1.0f);

    // The innermost rim point, (1 − 2⁻³¹, 0): 1 − r² ≈ 2⁻³⁰ keeps full relative precision.
    const DiscSampler::Point rim{0x7fff'ffff, 0, std::uint64_t{0x7fff'ffff} * 0x7fff'ffff};
    const double om = double((std::uint64_t{1} << 62) - rim.r2) * 0x1p-62; // exact: 2⁻³⁰ − 2⁻⁶²
    EXPECT_FLOAT_EQ(CosineHemisphereSampler::transform(rim).z, float(std::sqrt(om)));
    EXPECT_FLOAT_EQ(UniformHemisphereSampler::transform(rim).z, float(om));
    EXPECT_FLOAT_EQ(UniformSphereSampler::transform(rim).z, float(-1 + 2 * om));
    // Near the pole z rounds to −1 in float, but the distance from the axis keeps its resolution.
    EXPECT_FLOAT_EQ(UniformSphereSampler::transform(rim).x, float(2 * (1 - 0x1p-31) * std::sqrt(om)));
}

TEST(Directions, Moments)
{
    constexpr int n = 1'000'000;
    SplitMix sm{14};
    double cz = 0, hz = 0, sz = 0, sz2 = 0, sx = 0;
    for (int i = 0; i < n; ++i)
    {
        cz += CosineHemisphereSampler::sample(sm).z;
        hz += UniformHemisphereSampler::sample(sm).z;
        const UnitVector v = UniformSphereSampler::sample(sm);
        sz += v.z;
        sz2 += double(v.z) * v.z;
        sx += v.x;
    }
    EXPECT_NEAR(cz / n, 2.0 / 3.0, 0.002); // E[cos θ] for the cosine-weighted hemisphere
    EXPECT_NEAR(hz / n, 0.5, 0.002);
    EXPECT_NEAR(sz / n, 0.0, 0.003);
    EXPECT_NEAR(sz2 / n, 1.0 / 3.0, 0.002);
    EXPECT_NEAR(sx / n, 0.0, 0.003);
}

TEST(Directions, LargestPossibleRadius)
{
    // r2 = 2⁶² − 3 is the largest sum of two squares below 2⁶². These are its four points with
    // 0 ≤ x < y; each is tried with every sign and with x and y swapped.
    const std::pair<std::int32_t, std::int32_t> base[] = {
        {337817755, 2120746374}, {368252299, 2115673950}, {1019669874, 1889962795}, {1457098901, 1577513490}};
    constexpr std::uint64_t r2max = (std::uint64_t{1} << 62) - 3;
    const double tiny = 3 * 0x1p-62; // 1 − r²

    for (auto [bx, by] : base)
        for (int variant = 0; variant < 8; ++variant)
        {
            std::int32_t x = (variant & 1) ? -bx : bx, y = (variant & 2) ? -by : by;
            if (variant & 4)
                std::swap(x, y);
            // The generator returns the samples that map to (x, y): flip the top bit back.
            auto next = [&] { return std::pair<std::uint32_t, std::uint32_t>{std::uint32_t(x) ^ 0x8000'0000u, std::uint32_t(y) ^ 0x8000'0000u}; };

            const DiscSampler::Point p = DiscSampler::sample(next);
            ASSERT_EQ(p.x, x);
            ASSERT_EQ(p.y, y);
            ASSERT_EQ(p.r2, r2max);
            ASSERT_TRUE(p.valid());
            ASSERT_EQ(p.u(), 0xffff'ffffu); // not wrapped to 0

            const double cx = x * 0x1p-31, cy = y * 0x1p-31; // the exact coordinates

            // The modified normal pair has its largest radius here, √(−2 ln(3 · 2⁻⁶²)) ≈ 9.15.
            const NormalVariates m = NormalDistributionSampler<NormalMethod::PolarModified>::transform(p);
            const double rm = std::sqrt(-2.0 * std::log(tiny));
            EXPECT_FLOAT_EQ(m.x, float(cx * rm));
            EXPECT_FLOAT_EQ(m.y, float(cy * rm));
            const NormalVariates c = NormalDistributionSampler<NormalMethod::PolarClassical>::transform(p);
            // For the classical pair r² rounds to 1 in `double`, so the exact radius, about 1.1e-9,
            // becomes 0.
            ASSERT_TRUE(std::isfinite(c.x) && std::isfinite(c.y));
            EXPECT_NEAR(c.x, cx * std::sqrt(2 * tiny), 1.2e-9);
            EXPECT_NEAR(c.y, cy * std::sqrt(2 * tiny), 1.2e-9);

            // Directions use the full r2, so 1 − r² = 3 · 2⁻⁶² is exact.
            const UnitVector ch = CosineHemisphereSampler::transform(p);
            EXPECT_FLOAT_EQ(ch.z, float(std::sqrt(tiny)));
            EXPECT_FLOAT_EQ(ch.x, float(cx));
            EXPECT_FLOAT_EQ(ch.y, float(cy));
            const UnitVector uh = UniformHemisphereSampler::transform(p);
            EXPECT_FLOAT_EQ(uh.z, float(tiny));
            EXPECT_FLOAT_EQ(uh.x, float(cx * std::sqrt(1 + tiny)));
            const UnitVector us = UniformSphereSampler::transform(p);
            EXPECT_EQ(us.z, -1.0f); // −1 + 6 · 2⁻⁶² rounds to −1 in float
            EXPECT_FLOAT_EQ(us.x, float(2 * cx * std::sqrt(tiny)));
            EXPECT_FLOAT_EQ(us.y, float(2 * cy * std::sqrt(tiny)));
            for (const UnitVector& v : {ch, uh, us})
                EXPECT_NEAR(double(v.x) * v.x + double(v.y) * v.y + double(v.z) * v.z, 1.0, 5e-7);
        }
}
