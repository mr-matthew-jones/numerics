// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/detail/disc.hpp
/// @file
/// @brief The fixed-point formats of a point of the unit disc.
#pragma once

#include <cassert>
#include <cmath>
#include <cstdint>

#include "../../detail/host_device.hpp"
#include "../../transform/detail/conversion.hpp"

namespace mmj::numerics::sampling::detail {

/// Signed fixed point with 31 fractional bits: the integer v stands for v · 2⁻³¹. The coordinates of a
/// disc point are held this way.
namespace fixed31 {

/// The value of one unit, 2⁻³¹. A power of two, so it is also exact when promoted to `double`.
inline constexpr float scale = 0x1p-31f;

} // namespace fixed31

/// Unsigned fixed point with 62 fractional bits: the integer v stands for v · 2⁻⁶². The squared radius
/// of a disc point is held this way.
namespace fixed62 {

/// 1.0 in this format, 2⁶².
inline constexpr std::uint64_t one = std::uint64_t{1} << 62;

/// The value of one unit, 2⁻⁶². A power of two, so it is also exact when promoted to `double`.
inline constexpr float scale = 0x1p-62f;

/// v · 2⁻⁶² for an exact integer v ≤ 2⁶², in `float` or `double`. `Vector` selects a form that suits a loop.
///
/// Without `Vector`, this rounds once. The conversion is from the signed type, which v fits and which is a
/// single instruction on x86-64, unlike the unsigned one.
///
/// With `Vector`, it is written so that SSE and AVX2 can vectorise it. They have no conversion of 64-bit
/// integers, but they do have one from `std::int32_t` to `double`, so v is split into v = hi · 2³² + lo with
/// both halves signed. Both convert exactly and only their sum rounds. For `double` that is the same result
/// as the plain conversion. For `float` it rounds a second time, which changes the result only if the
/// `double` lands exactly halfway between two `float` values, at odds of about 1 in 2²⁹. The
/// callers turn it on only with `-ffast-math`, where the vector logarithm adds a far larger error.
template <class Real, bool Vector>
MMJ_NUMERICS_HD inline Real to_real(std::uint64_t v) noexcept
{
    assert(v <= one);
    if constexpr (Vector)
    {
        const auto hi = static_cast<std::int32_t>((v + 0x8000'0000u) >> 32);
        const auto lo = static_cast<std::int32_t>(static_cast<std::uint32_t>(v));
        return static_cast<Real>(static_cast<double>(hi) * 0x1p32 + static_cast<double>(lo)) * Real{scale};
    }
    else if constexpr (transform::detail::fast_log)
        return static_cast<Real>(static_cast<std::int64_t>(v)) * Real{scale};
    else  // the callers take a logarithm of it, so no loop is vectorised
        return transform::detail::scalar_cast<Real>(static_cast<std::int64_t>(v)) * Real{scale};
}

/// √(v · 2⁻⁶²) for an exact integer v: one rounding to `float`, then a correctly rounded square root.
MMJ_NUMERICS_HD inline float sqrt(std::uint64_t v) noexcept
{
    return std::sqrt(static_cast<float>(v) * scale);
}

} // namespace fixed62

} // namespace mmj::numerics::sampling::detail
