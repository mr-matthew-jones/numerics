// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/detail/concentric.hpp
/// @file
/// @brief The concentric map from the square to the disc, before its point is rounded to integers.
#pragma once

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "../../detail/host_device.hpp"
#include "disc.hpp"

namespace mmj::numerics::sampling::detail {

/// A point of the disc in polar form, as the concentric map makes it. See DiscSampler::concentric().
///
/// The point is (r cos φ, r sin φ) with |φ| ≤ π/4 if `wide`, and has its coordinates swapped if not. r has a sign.
template <class Real>
struct ConcentricPolar
{
    bool wide;      ///< Whether x is the longer coordinate of the input.
    std::int32_t m; ///< |r| = m + ½, in units of 2⁻³¹. At least 0.
    Real r;         ///< The signed radius, in units of 2⁻³¹. Never 0. Exact in `double`.
    Real phi;       ///< The angle φ.
};

/// The polar form of the point for the samples a and b.
template <class Real>
MMJ_NUMERICS_HD inline ConcentricPolar<Real> concentric_polar(std::uint32_t a, std::uint32_t b) noexcept
{
    // The coordinates are (s + ½) · 2⁻³¹ and (t + ½) · 2⁻³¹.
    const auto s = static_cast<std::int32_t>(a ^ 0x8000'0000u);
    const auto t = static_cast<std::int32_t>(b ^ 0x8000'0000u);
    // |s + ½| = m + ½, with m = s for s ≥ 0 and −s − 1 below.
    const bool wide = (s < 0 ? ~s : s) >= (t < 0 ? ~t : t);
    const std::int32_t p = wide ? s : t, q = wide ? t : s;

    constexpr auto half = static_cast<Real>(0.5);
    constexpr auto quarter_pi = static_cast<Real>(0.785398163397448309616);
    const Real r = static_cast<Real>(p) + half;
    return {wide, p < 0 ? ~p : p, r, quarter_pi * ((static_cast<Real>(q) + half) / r)};
}

/// A point of the disc in `Real`, with its radius and the distance to the rim. Every field has a small relative error,
/// also next to an axis, to the centre and to the rim.
template <class Real>
struct ConcentricPoint
{
    Real x;     ///< x coordinate, in units of 2⁻³¹. With `Unit`, of a point on the unit circle instead, not scaled.
    Real y;     ///< y coordinate, the same.
    Real r;     ///< The radius, in (0, 1). In `float` it can round to 1.
    Real r_bar; ///< 1 − r, rounded from the exact value.
};

/// The concentric map without rounding to integers. DiscSampler::concentric() rounds x and y to multiples of 2⁻³¹, which leaves few
/// correct digits in a coordinate close to 0.
///
/// @tparam Unit Whether x and y are only the direction of the point, with length 1.
template <class Real, bool Unit>
MMJ_NUMERICS_HD inline ConcentricPoint<Real> concentric_point(std::uint32_t a, std::uint32_t b) noexcept
{
    constexpr auto unit = static_cast<Real>(fixed31::scale);
    const ConcentricPolar<Real> c = concentric_polar<Real>(a, b);
    // copysign, because the sign is random and a branch on it would be mispredicted.
    const Real length = Unit ? std::copysign(Real(1), c.r) : c.r;
    const Real along = length * std::cos(c.phi), across = length * std::sin(c.phi);
    const Real r = std::abs(c.r) * unit;
    Real r_bar;
    if constexpr (std::is_same_v<Real, double>)
        r_bar = 1.0 - r; // exact
    else
        r_bar = (static_cast<float>(0x7fff'ffff - c.m) + 0.5f) * unit; // in integers, because r can round to 1
    return {c.wide ? along : across, c.wide ? across : along, r, r_bar};
}

} // namespace mmj::numerics::sampling::detail
