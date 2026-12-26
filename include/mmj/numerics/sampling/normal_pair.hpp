// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/normal_pair.hpp
/// @file
/// @brief Pairs of normal variates from a generator of 32-bit pairs, by the polar method.
///
/// Takes a point of the unit disc from `disc.hpp` and scales it by a polar-method kernel from
/// `mmj/numerics/distribution/normal.hpp`, which this layer reuses unchanged.
#pragma once

#include <cmath>
#include <concepts>
#include <cstdint>
#include <type_traits>

#include "../distribution/normal.hpp"
#include "disc.hpp"

namespace mmj::numerics::sampling {

/// @brief Two independent standard normal variates.
struct NormalVariates
{
    float x; ///< The first variate.
    float y; ///< The second variate.
};

/// @brief How the polar method maps a point of the unit disc to a pair of normal variates.
///
/// Both give exactly the same distribution. They differ in where the structure of the input goes.
enum class PolarMapping
{
    /// The Marsaglia–Bray mapping: the rim of the disc maps to the mode and the centre to infinity.
    /// Uses `distribution::NormalPolar`.
    Classic,
    /// The reversed mapping: the centre maps to the mode and the rim to infinity, so a structured
    /// input keeps its structure near the mode. The recommended one.
    /// Uses `distribution::NormalPolarModified`.
    Modified,
};

/// @brief A pair of independent standard normal variates by the polar method.
///
/// ```cpp
/// NormalVariates n = NormalPair<PolarMapping::Modified>::sample(next);
/// ```
///
/// @tparam Mapping The mapping from the disc. There is no default, so that each use shows which
///         one it relies on. Use `PolarMapping::Modified` unless you need the classic one.
template <PolarMapping Mapping>
class NormalPair
{
public:
    /// @brief The scalar class that gives the scale factor. Its `accurate` version is used.
    using Kernel = std::conditional_t<Mapping == PolarMapping::Classic, distribution::NormalPolar,
                                      distribution::NormalPolarModified>;

    /// @brief Scales a disc point by the kernel.
    ///
    /// @param p A point inside the unit disc. Debug builds assert p.valid(), through u().
    /// @pre For the classic mapping, p.u() ≥ 1, because it maps the centre to infinity.
    /// @return The point times √(−2 ln(1 − r²) / r²) for the modified mapping, or
    ///         √(−2 ln r² / r²) for the classic one: two independent standard normal variates.
    ///
    /// The kernel is evaluated at u = ⌊r² · 2³²⌋, so the radius of the result has the resolution of
    /// the 32-bit kernel, and the direction is exact. The mappings treat points near the centre
    /// differently:
    ///
    /// - Modified: the centre maps to the origin. Where u rounds to 0, the kernel is evaluated at
    ///   the smallest input, which is √2 to `float` precision, so points near the centre keep
    ///   their resolution.
    /// - Classic: rounding r² to u is a large part of r² there, so for u below 2²⁴ the result is
    ///   rescaled to have exactly the kernel's radius at u, √(−2 ln u), in the direction of p.
    ///   That keeps the radius at the resolution of the 32-bit kernel.
    static NormalVariates from_disc(UnitDisc::Point p)
    {
        if constexpr (Mapping == PolarMapping::Classic)
        {
            const std::uint32_t u = p.u();
            double k = Kernel::accurate(u);
            if (u < (1u << 24))
                k *= std::sqrt(static_cast<double>(u) * 0x1p30 / static_cast<double>(p.r2));
            const double scale = k * 0x1p-31;
            return {static_cast<float>(p.x * scale), static_cast<float>(p.y * scale)};
        }
        else
        {
            const std::uint32_t u = p.u() == 0 ? 1u : p.u();
            const float k = Kernel::accurate(u) * 0x1p-31f;
            return {static_cast<float>(p.x) * k, static_cast<float>(p.y) * k};
        }
    }

    /// @brief from_disc() of the first usable candidate from `next` inside the unit disc.
    ///
    /// @tparam Generator As for UnitDisc::sample().
    /// @param next The generator.
    /// @return Two independent standard normal variates.
    ///
    /// The output is a fixed function of the accepted pair. Rejection skips candidates but draws no
    /// extra random bits, so a structured generator keeps its structure among the accepted points.
    ///
    /// The classic mapping also rejects candidates with r² below 2⁻³², since it maps the centre to
    /// infinity. That excludes radii beyond about 6.66, with probability about 2⁻³².
    template <class Generator>
        requires std::invocable<Generator&>
    static NormalVariates sample(Generator&& next)
    {
        for (;;)
        {
            const UnitDisc::Point p = UnitDisc::sample(next);
            if (Mapping == PolarMapping::Modified || p.u() != 0)
                return from_disc(p);
        }
    }
};

} // namespace mmj::numerics::sampling
