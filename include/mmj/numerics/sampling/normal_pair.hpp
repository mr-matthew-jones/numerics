// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/normal_pair.hpp
/// @file
/// @brief Pairs of normal variates from a generator of 32-bit pairs, by the polar method.
///
/// Takes a point of the unit disc from `disc.hpp` and scales it. The classic mapping is Marsaglia's
/// method as published, and the modified mapping is the same with r² and 1 − r² exchanged in the
/// logarithm. Both use the point's own r², in `double`. The scalar classes in
/// `mmj/numerics/distribution/normal.hpp` take a 32-bit input instead.
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstdint>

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
    Classic,
    /// The reversed mapping: the centre maps to the mode and the rim to infinity, so a structured
    /// input keeps its structure near the mode. The recommended one.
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
    /// @brief Scales a disc point to a pair of normal variates.
    ///
    /// @param p A point inside the unit disc. Debug builds assert p.valid().
    /// @pre For the classic mapping, p is not the exact centre (p.r2 ≠ 0). Debug builds assert this.
    /// @return Two independent standard normal variates: p times a scale factor k, which depends
    ///         only on the squared radius s = r².
    ///
    /// **Classic**, k = √(−2 ln s / s). This is Marsaglia's method as published. The 1/√s in k
    /// cancels the length of p, which leaves a radius of √(−2 ln s) in the direction of p.
    ///
    /// - The centre is excluded because ln 0 is infinite. The next point out, s = 2⁻⁶², has the
    ///   largest radius, about 9.27.
    /// - The results are correctly rounded or very close to it, except within about 2⁻³⁰ of the
    ///   rim. There, rounding s to `double` matters, but the result is near 0 and its absolute error
    ///   is below 2 × 10⁻⁸.
    ///
    /// **Modified**, k = √(−2 ln(1 − s) / s), which leaves a radius of √(−2 ln(1 − s)).
    ///
    /// - It is computed as √(−2 ln c / (1 − c)), where c is 1 − s, formed exactly in integers and
    ///   then rounded to `double`. Near the centre that rounding loses most of s, but ln c and 1 − c
    ///   use the same rounded c, and their ratio hardly changes with c there. So the ratio stays
    ///   accurate, where ln c / s would not.
    /// - At the centre c would be 1 and k would be 0/0. c is limited to the largest `double` below 1,
    ///   where k is its limit, √2. So the centre maps to the origin.
    /// - The largest radius is about 9.15, at the largest accepted s, 1 − 3 · 2⁻⁶².
    /// - The results are correctly rounded or very close to it over the whole disc.
    static NormalVariates from_disc(UnitDisc::Point p)
    {
        if constexpr (Mapping == PolarMapping::Classic)
        {
            assert(p.valid() && p.r2 != 0);
            const double s = static_cast<double>(p.r2) * 0x1p-62;
            const double k = std::sqrt(-2.0 * std::log(s) / s) * 0x1p-31;
            return {static_cast<float>(p.x * k), static_cast<float>(p.y * k)};
        }
        else
        {
            assert(p.valid());
            const double c = std::min(static_cast<double>((std::uint64_t{1} << 62) - p.r2) * 0x1p-62,
                                      1.0 - 0x1p-53);
            const double k = std::sqrt(-2.0 * std::log(c) / (1.0 - c)) * 0x1p-31;
            return {static_cast<float>(p.x * k), static_cast<float>(p.y * k)};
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
    /// The classic mapping skips the exact centre, which it would map to infinity.
    template <class Generator>
        requires std::invocable<Generator&>
    static NormalVariates sample(Generator&& next)
    {
        for (;;)
        {
            const UnitDisc::Point p = UnitDisc::sample(next);
            if (Mapping == PolarMapping::Classic && p.r2 == 0)
                continue;
            return from_disc(p);
        }
    }
};

} // namespace mmj::numerics::sampling
