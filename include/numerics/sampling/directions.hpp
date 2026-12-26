// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones

/// @file
/// @brief Directions on the hemisphere and sphere from a point of the unit disc.
///
/// Each mapping takes a disc point (x, y) with squared radius s = x² + y² from `disc.hpp`. No
/// angle is needed, so no sine or cosine is evaluated. Each one forms 1 − s, 1 − 2s or 2 − s
/// exactly in 64-bit integers and rounds once, so near the poles and the rim the small components
/// keep their resolution.
///
/// The scalar classes in `numerics/distribution/` take a 32-bit input, which would round s to a
/// multiple of 2⁻³² first. These mappings use the same technique, the complement in integer
/// arithmetic, on the full 62-bit squared radius instead.
#pragma once

#include <cassert>
#include <concepts>
#include <cstdint>

#include "numerics/sampling/disc.hpp"

namespace mmj::numerics::sampling {

/// @brief A unit vector.
struct unit_vector
{
    float x; ///< x component.
    float y; ///< y component.
    float z; ///< z component.
};

/// @brief A cosine-weighted direction on the hemisphere z ≥ 0: (x, y, √(1 − s)).
///
/// @param p A point inside the unit disc. Debug builds assert p.valid().
/// @return The disc point lifted onto the hemisphere (Malley's method). Its density is
///         proportional to cos θ = z.
///
/// z is the same value as `distribution::cosine_hemisphere`, √(1 − u) with u = s, computed from the
/// exact 62-bit complement.
inline unit_vector cosine_hemisphere_direction(disc_point p)
{
    assert(p.valid());
    const float z = detail::sqrt_fixed62((std::uint64_t{1} << 62) - p.r2);
    return {static_cast<float>(p.x) * 0x1p-31f, static_cast<float>(p.y) * 0x1p-31f, z};
}

/// @brief A uniformly distributed direction on the hemisphere z > 0: (x√(2 − s), y√(2 − s), 1 − s).
///
/// @param p A point inside the unit disc. Debug builds assert p.valid().
/// @return A unit vector with z = 1 − s, which is uniform in (0, 1].
///
/// The distance from the axis, √(s(2 − s)), is the value of
/// `distribution::uniform_hemisphere_reverse_float` for u = s.
inline unit_vector uniform_hemisphere_direction(disc_point p)
{
    assert(p.valid());
    const float k = detail::sqrt_fixed62((std::uint64_t{1} << 63) - p.r2) * 0x1p-31f;
    const float z = static_cast<float>((std::uint64_t{1} << 62) - p.r2) * 0x1p-62f;
    return {static_cast<float>(p.x) * k, static_cast<float>(p.y) * k, z};
}

/// @brief A uniformly distributed direction on the sphere: (2x√(1 − s), 2y√(1 − s), 1 − 2s).
///
/// @param p A point inside the unit disc. Debug builds assert p.valid().
/// @return A unit vector with z = 1 − 2s, which is uniform in (−1, 1] (Marsaglia, 1972).
///
/// The distance from the axis, 2√(s(1 − s)), is the value of `distribution::uniform_sphere` for
/// u = s. Both 1 − s and 1 − 2s are exact integers before rounding, so every component is
/// correctly rounded or close to it, and near both poles x and y keep their resolution.
inline unit_vector uniform_sphere_direction(disc_point p)
{
    assert(p.valid());
    const float k = detail::sqrt_fixed62((std::uint64_t{1} << 62) - p.r2) * 0x1p-30f;
    const auto zi = static_cast<std::int64_t>(std::uint64_t{1} << 62) - 2 * static_cast<std::int64_t>(p.r2);
    const float z = static_cast<float>(zi) * 0x1p-62f;
    return {static_cast<float>(p.x) * k, static_cast<float>(p.y) * k, z};
}

/// @brief cosine_hemisphere_direction() of the first candidate from `next` inside the unit disc.
/// @tparam Generator As for unit_disc_rejection().
/// @param next The generator.
/// @return A cosine-weighted direction on the hemisphere.
template <class Generator>
    requires std::invocable<Generator&>
unit_vector cosine_hemisphere_direction(Generator&& next)
{
    return cosine_hemisphere_direction(unit_disc_rejection(next));
}

/// @brief uniform_hemisphere_direction() of the first candidate from `next` inside the unit disc.
/// @tparam Generator As for unit_disc_rejection().
/// @param next The generator.
/// @return A uniformly distributed direction on the hemisphere.
template <class Generator>
    requires std::invocable<Generator&>
unit_vector uniform_hemisphere_direction(Generator&& next)
{
    return uniform_hemisphere_direction(unit_disc_rejection(next));
}

/// @brief uniform_sphere_direction() of the first candidate from `next` inside the unit disc.
/// @tparam Generator As for unit_disc_rejection().
/// @param next The generator.
/// @return A uniformly distributed direction on the sphere.
template <class Generator>
    requires std::invocable<Generator&>
unit_vector uniform_sphere_direction(Generator&& next)
{
    return uniform_sphere_direction(unit_disc_rejection(next));
}

} // namespace mmj::numerics::sampling
