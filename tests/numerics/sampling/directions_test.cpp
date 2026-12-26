// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>

#include "numerics/sampling/directions.hpp"

using namespace mmj::numerics::sampling;

namespace {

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

struct ref3 { double x, y, z; };

ref3 cosine_ref(disc_point p, double s) { return {p.x * 0x1p-31, p.y * 0x1p-31, std::sqrt(1 - s)}; }
ref3 hemi_ref(disc_point p, double s) { double k = std::sqrt(2 - s); return {p.x * 0x1p-31 * k, p.y * 0x1p-31 * k, 1 - s}; }
ref3 sphere_ref(disc_point p, double s) { double k = 2 * std::sqrt(1 - s); return {p.x * 0x1p-31 * k, p.y * 0x1p-31 * k, 1 - 2 * s}; }

template <class F, class R>
void check_against_reference(F f, R ref, std::uint64_t seed)
{
    splitmix sm{seed};
    for (int i = 0; i < 1'000'000; ++i)
    {
        const disc_point p = unit_disc_rejection(sm);
        // r² from the exact integer: long double keeps all 62 bits on x86; double rounds once.
        const double s = static_cast<double>(static_cast<long double>(p.r2) * 0x1p-62L);
        const ref3 r = ref(p, s);
        const unit_vector v = f(p);
        // Each component is within a few float ulp of the reference, relative to its own size.
        ASSERT_NEAR(v.x, r.x, 3e-7 * std::abs(r.x) + 1e-37);
        ASSERT_NEAR(v.y, r.y, 3e-7 * std::abs(r.y) + 1e-37);
        ASSERT_NEAR(v.z, r.z, 3e-7 * std::abs(r.z) + 1e-37);
        ASSERT_NEAR(double(v.x) * v.x + double(v.y) * v.y + double(v.z) * v.z, 1.0, 5e-7);
    }
}

} // namespace

TEST(Directions, CosineHemisphereMatchesReference) { check_against_reference([](disc_point p) { return cosine_hemisphere_direction(p); }, cosine_ref, 11); }
TEST(Directions, UniformHemisphereMatchesReference) { check_against_reference([](disc_point p) { return uniform_hemisphere_direction(p); }, hemi_ref, 12); }
TEST(Directions, UniformSphereMatchesReference) { check_against_reference([](disc_point p) { return uniform_sphere_direction(p); }, sphere_ref, 13); }

TEST(Directions, CentreAndRim)
{
    const disc_point centre{0, 0, 0};
    const unit_vector c = cosine_hemisphere_direction(centre);
    EXPECT_EQ(c.z, 1.0f);
    const unit_vector h = uniform_hemisphere_direction(centre);
    EXPECT_EQ(h.z, 1.0f);
    const unit_vector s = uniform_sphere_direction(centre);
    EXPECT_EQ(s.z, 1.0f);

    // The innermost rim point, (1 − 2⁻³¹, 0): 1 − r² ≈ 2⁻³⁰ keeps full relative precision.
    const disc_point rim{0x7fff'ffff, 0, std::uint64_t{0x7fff'ffff} * 0x7fff'ffff};
    const double om = double((std::uint64_t{1} << 62) - rim.r2) * 0x1p-62; // exact: 2⁻³⁰ − 2⁻⁶²
    EXPECT_FLOAT_EQ(cosine_hemisphere_direction(rim).z, float(std::sqrt(om)));
    EXPECT_FLOAT_EQ(uniform_hemisphere_direction(rim).z, float(om));
    EXPECT_FLOAT_EQ(uniform_sphere_direction(rim).z, float(-1 + 2 * om));
    // Near the pole z rounds to −1 in float, but the distance from the axis keeps its resolution.
    EXPECT_FLOAT_EQ(uniform_sphere_direction(rim).x, float(2 * (1 - 0x1p-31) * std::sqrt(om)));
}

TEST(Directions, Moments)
{
    constexpr int n = 1'000'000;
    splitmix sm{14};
    double cz = 0, hz = 0, sz = 0, sz2 = 0, sx = 0;
    for (int i = 0; i < n; ++i)
    {
        cz += cosine_hemisphere_direction(sm).z;
        hz += uniform_hemisphere_direction(sm).z;
        const unit_vector v = uniform_sphere_direction(sm);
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
