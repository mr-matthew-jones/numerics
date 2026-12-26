// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones

/// @file
/// @brief Pairs of normal variates from a generator of 32-bit pairs, by the polar method.
///
/// Takes a point of the unit disc from `disc.hpp` and scales it by a polar-method kernel from
/// `numerics/distribution/normal.hpp`, which this layer reuses unchanged.
#pragma once

#include <cmath>
#include <concepts>
#include <cstdint>

#include "numerics/distribution/normal.hpp"
#include "numerics/sampling/disc.hpp"

namespace mmj::numerics::sampling {

/// @brief Two independent standard normal variates.
struct normal_pair
{
    float x; ///< The first variate.
    float y; ///< The second variate.
};

/// @brief Scales a disc point by the forward polar kernel, `normal_polar_modified::accurate`.
///
/// @param p A point inside the unit disc. Debug builds assert p.valid(), through u().
/// @return The point times √(−2 ln(1 − r²) / r²): two independent standard normal variates.
///
/// The centre of the disc maps to the origin. The kernel is evaluated at u = ⌊r² · 2³²⌋, so the
/// radius of the result has the resolution of the 32-bit kernel, and the direction is exact.
/// Where u rounds to 0, the kernel is evaluated at the smallest input, which is √2 to `float`
/// precision, so points near the centre keep their resolution.
inline normal_pair normal_polar_modified_pair(disc_point p)
{
    const std::uint32_t u = p.u() == 0 ? 1u : p.u();
    const float k = distribution::normal_polar_modified::accurate(u) * 0x1p-31f;
    return {static_cast<float>(p.x) * k, static_cast<float>(p.y) * k};
}

/// @brief Scales a disc point by the classic polar kernel, `normal_polar::accurate`.
///
/// @param p A point inside the unit disc, with p.u() ≥ 1. Debug builds assert p.valid(), through u().
/// @pre p.u() ≥ 1. The classic kernel maps the centre to infinity.
/// @return Two independent standard normal variates.
///
/// The kernel is evaluated at u = ⌊r² · 2³²⌋. Near the centre that rounding is a large part of
/// r², so for u below 2²⁴ the result is rescaled to have exactly the kernel's radius at u,
/// √(−2 ln u), in the direction of p. That keeps the radius at the resolution of the 32-bit kernel.
inline normal_pair normal_polar_pair(disc_point p)
{
    const std::uint32_t u = p.u();
    double k = distribution::normal_polar::accurate(u);
    if (u < (1u << 24))
        k *= std::sqrt(static_cast<double>(u) * 0x1p30 / static_cast<double>(p.r2));
    const double scale = k * 0x1p-31;
    return {static_cast<float>(p.x * scale), static_cast<float>(p.y * scale)};
}

/// @brief Two independent standard normal variates from a generator of 32-bit pairs, by the
///        forward (modified) polar method.
///
/// @tparam Generator As for unit_disc_rejection().
/// @param next The generator.
/// @return normal_polar_modified_pair() of the first candidate inside the unit disc.
///
/// The output is a fixed function of the accepted pair. Rejection skips candidates but draws no
/// extra random bits, so a structured generator keeps its structure among the accepted points.
template <class Generator>
    requires std::invocable<Generator&>
normal_pair normal_polar_modified_pair(Generator&& next)
{
    return normal_polar_modified_pair(unit_disc_rejection(next));
}

/// @brief Two independent standard normal variates from a generator of 32-bit pairs, by the
///        classic polar method.
///
/// @tparam Generator As for unit_disc_rejection().
/// @param next The generator.
/// @return normal_polar_pair() of the first candidate inside the unit disc with u ≥ 1.
///
/// Candidates with r² below 2⁻³² are also rejected, since the classic kernel maps the centre to
/// infinity. That excludes radii beyond about 6.66, with probability about 2⁻³².
template <class Generator>
    requires std::invocable<Generator&>
normal_pair normal_polar_pair(Generator&& next)
{
    for (;;)
    {
        const disc_point p = unit_disc_rejection(next);
        if (p.u() != 0)
            return normal_polar_pair(p);
    }
}

} // namespace mmj::numerics::sampling
