// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones

/// @file
/// @brief Pairs of normal variates from a generator of 32-bit pairs, by the polar method.
///
/// This layer sits above the distribution classes and leaves them unchanged. It draws pairs of
/// 32-bit samples until one lands inside the unit disc, then scales that point by a polar-method
/// kernel from `numerics/distribution/normal.hpp`. The two steps are separate functions, so the
/// disc point can be used on its own.
#pragma once

#include <cmath>
#include <concepts>
#include <cstdint>
#include <utility>

#include "numerics/distribution/normal.hpp"

namespace mmj::numerics::sampling {

/// @brief A point inside the unit disc, held exactly in integers.
///
/// The coordinates are x · 2⁻³¹ and y · 2⁻³¹, in [−1, 1). The squared radius is
/// r2 · 2⁻⁶² = x² + y², computed exactly, and is less than 1.
struct disc_point
{
    std::int32_t x;   ///< x coordinate, in units of 2⁻³¹.
    std::int32_t y;   ///< y coordinate, in units of 2⁻³¹.
    std::uint64_t r2; ///< Squared radius x² + y², in units of 2⁻⁶²; always below 2⁶².

    /// @brief The squared radius as a 0.32 fixed-point input u, rounded down.
    ///
    /// @return ⌊r² · 2³²⌋, the input that the polar-method kernels take.
    constexpr std::uint32_t u() const noexcept { return static_cast<std::uint32_t>(r2 >> 30); }
};

/// @brief Two independent standard normal variates.
struct normal_pair
{
    float x; ///< The first variate.
    float y; ///< The second variate.
};

/// @brief Draws pairs from `next` until one lands strictly inside the unit disc.
///
/// @tparam Generator A callable with no arguments that returns two `uint32_t` values, as a
///         `std::pair`, a `std::array` or any type that a structured binding can split in two.
/// @param next The generator. Each call is one candidate point.
/// @return The first candidate inside the disc.
///
/// Each 32-bit sample a is read as the fixed-point value a · 2⁻³² in [0, 1) and mapped to
/// 2a · 2⁻³² − 1 in [−1, 1) by flipping its top bit. That map is monotone, so neighbouring samples
/// stay neighbours. The accept test x² + y² < 2⁶² is an exact 64-bit integer compare. A candidate
/// is accepted with probability π/4 ≈ 0.785, so on average 1.27 pairs are drawn.
template <class Generator>
    requires std::invocable<Generator&>
disc_point unit_disc_rejection(Generator&& next)
{
    for (;;)
    {
        auto [a, b] = next();
        const auto x = static_cast<std::int32_t>(static_cast<std::uint32_t>(a) ^ 0x8000'0000u);
        const auto y = static_cast<std::int32_t>(static_cast<std::uint32_t>(b) ^ 0x8000'0000u);
        const auto r2 = static_cast<std::uint64_t>(std::int64_t{x} * x) +
                        static_cast<std::uint64_t>(std::int64_t{y} * y);
        if (r2 < (std::uint64_t{1} << 62))
            return {x, y, r2};
    }
}

/// @brief Scales a disc point by the forward polar kernel, `normal_polar_modified::accurate`.
///
/// @param p A point inside the unit disc.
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
/// @param p A point inside the unit disc, with p.u() ≥ 1.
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
