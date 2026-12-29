// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/directions.hpp
/// @file
/// @brief Directions on the hemisphere and sphere from a point of the unit disc.
///
/// Each mapping takes a disc point (x, y) with squared radius s = x² + y² from `disc.hpp`. No
/// angle is needed, so no sine or cosine is evaluated. Each one forms 1 − s, 1 − 2s or 2 − s
/// exactly in 64-bit integers and rounds once, so near the poles and the rim the small components
/// keep their resolution.
///
/// The scalar classes in `mmj/numerics/distribution/` take a 32-bit input, which would round s to a
/// multiple of 2⁻³² first. These mappings use the same technique, the complement in integer
/// arithmetic, on the full 62-bit squared radius instead.
#pragma once

#include <cassert>
#include <concepts>
#include <cstdint>

#include "../detail/host_device.hpp"
#include "disc.hpp"

namespace mmj::numerics::sampling {

/// @brief A unit vector.
struct UnitVector
{
    float x; ///< x component.
    float y; ///< y component.
    float z; ///< z component.
};

/// @brief A cosine-weighted direction on the hemisphere z ≥ 0, from a point of the unit disc.
class CosineHemisphereSampler
{
public:
    /// @brief Maps a disc point to (x, y, √(1 − s)).
    ///
    /// @param p A point inside the unit disc. Debug builds assert p.valid().
    /// @return The disc point lifted onto the hemisphere (Malley's method). Its density is
    ///         proportional to cos θ = z.
    ///
    /// z is the same value as `distribution::CosineHemisphere`, √(1 − u) with u = s, computed from the
    /// exact 62-bit complement.
    MMJ_NUMERICS_HD static UnitVector transform(DiscSampler::Point p)
    {
        using namespace detail;
        assert(p.valid());
        const float z = fixed62::sqrt(fixed62::one - p.r2);
        return {static_cast<float>(p.x) * fixed31::scale, static_cast<float>(p.y) * fixed31::scale, z};
    }

    /// @brief transform() of the first candidate from `next` inside the unit disc.
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator.
    /// @return A cosine-weighted direction on the hemisphere.
    template <class Generator>
        requires std::invocable<Generator&>
    MMJ_NUMERICS_HD static UnitVector sample(Generator&& next)
    {
        return transform(DiscSampler::sample(next));
    }
};

/// @brief A uniformly distributed direction on the hemisphere z > 0, from a point of the unit disc.
class UniformHemisphereSampler
{
public:
    /// @brief Maps a disc point to (x√(2 − s), y√(2 − s), 1 − s).
    ///
    /// @param p A point inside the unit disc. Debug builds assert p.valid().
    /// @return A unit vector with z = 1 − s, which is uniform in (0, 1].
    ///
    /// The distance from the axis, √(s(2 − s)), is the value of
    /// `distribution::UniformHemisphereComplementF` for u = s.
    MMJ_NUMERICS_HD static UnitVector transform(DiscSampler::Point p)
    {
        using namespace detail;
        assert(p.valid());
        const float k = fixed62::sqrt(2 * fixed62::one - p.r2) * fixed31::scale;
        const float z = static_cast<float>(fixed62::one - p.r2) * fixed62::scale;
        return {static_cast<float>(p.x) * k, static_cast<float>(p.y) * k, z};
    }

    /// @brief transform() of the first candidate from `next` inside the unit disc.
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator.
    /// @return A uniformly distributed direction on the hemisphere.
    template <class Generator>
        requires std::invocable<Generator&>
    MMJ_NUMERICS_HD static UnitVector sample(Generator&& next)
    {
        return transform(DiscSampler::sample(next));
    }
};

/// @brief A uniformly distributed direction on the sphere, from a point of the unit disc.
class UniformSphereSampler
{
public:
    /// @brief Maps a disc point to (2x√(1 − s), 2y√(1 − s), 1 − 2s).
    ///
    /// @param p A point inside the unit disc. Debug builds assert p.valid().
    /// @return A unit vector with z = 1 − 2s, which is uniform in (−1, 1] (Marsaglia, 1972).
    ///
    /// The distance from the axis, 2√(s(1 − s)), is the value of `distribution::UniformSphere` for
    /// u = s. Both 1 − s and 1 − 2s are exact integers before rounding, so every component is
    /// correctly rounded or close to it, and near both poles x and y keep their resolution.
    MMJ_NUMERICS_HD static UnitVector transform(DiscSampler::Point p)
    {
        using namespace detail;
        assert(p.valid());
        const float k = fixed62::sqrt(fixed62::one - p.r2) * (2.0f * fixed31::scale);
        const auto zi = static_cast<std::int64_t>(fixed62::one) - 2 * static_cast<std::int64_t>(p.r2);
        const float z = static_cast<float>(zi) * fixed62::scale;
        return {static_cast<float>(p.x) * k, static_cast<float>(p.y) * k, z};
    }

    /// @brief transform() of the first candidate from `next` inside the unit disc.
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator.
    /// @return A uniformly distributed direction on the sphere.
    template <class Generator>
        requires std::invocable<Generator&>
    MMJ_NUMERICS_HD static UnitVector sample(Generator&& next)
    {
        return transform(DiscSampler::sample(next));
    }
};

} // namespace mmj::numerics::sampling
