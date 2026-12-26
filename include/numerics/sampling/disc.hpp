// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones

/// @file
/// @brief A point uniformly distributed in the unit disc, from a generator of 32-bit pairs.
///
/// This is the bottom of the sampling layer. `normal_pair.hpp` and `directions.hpp` map the disc
/// point to normal variates and to directions. The point is held exactly in integers, so each
/// mapping can form 1 − r² or 2 − r² exactly before anything is rounded.
#pragma once

#include <cmath>
#include <concepts>
#include <cstdint>

/// @brief Sampling built on the distribution classes: values from a generator of 32-bit pairs.
namespace mmj::numerics::sampling {

/// @brief A point inside the unit disc, held exactly in integers.
///
/// The coordinates are x · 2⁻³¹ and y · 2⁻³¹, and the squared radius is r2 · 2⁻⁶² = x² + y²,
/// computed exactly. For a point from unit_disc_rejection(), r2 < 2⁶², so the point is strictly
/// inside the disc and both coordinates are in (−1, 1). Candidates can have a coordinate of
/// exactly −1 (x = −2³¹), but then r2 ≥ 2⁶², so they are rejected. The rim itself is excluded
/// because it has probability zero and because u() needs r2 < 2⁶².
struct disc_point
{
    std::int32_t x;   ///< x coordinate, in units of 2⁻³¹.
    std::int32_t y;   ///< y coordinate, in units of 2⁻³¹.
    std::uint64_t r2; ///< Squared radius x² + y², in units of 2⁻⁶²; below 2⁶² for an accepted point.

    /// @brief The squared radius as a 0.32 fixed-point input u, rounded down.
    ///
    /// @pre r2 < 2⁶². A point built by hand with r2 = 2⁶² would give a value of 2³², which does not
    ///      fit in 32 bits and wraps to 0.
    /// @return ⌊r² · 2³²⌋, the input that the polar-method kernels take.
    constexpr std::uint32_t u() const noexcept { return static_cast<std::uint32_t>(r2 >> 30); }
};

/// @brief Draws pairs from `next` until one lands strictly inside the unit disc.
///
/// @tparam Generator A callable with no arguments that returns two `uint32_t` values, as a
///         `std::pair`, a `std::array` or any type that a structured binding can split in two.
/// @param next The generator. Each call is one candidate point.
/// @return The first candidate inside the disc.
///
/// Each 32-bit sample a is read as the fixed-point value a · 2⁻³² in [0, 1) and mapped to the
/// candidate coordinate 2a · 2⁻³² − 1 in [−1, 1) by flipping its top bit. That map is monotone, so neighbouring samples
/// stay neighbours. The accept test x² + y² < 2⁶² is an exact 64-bit integer compare. It is
/// strict, so candidates on the rim, including those with a coordinate of exactly −1, are
/// rejected. A candidate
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

namespace detail {

/// √(v · 2⁻⁶²) for an exact integer v: one rounding to `float`, then a correctly rounded square root.
inline float sqrt_fixed62(std::uint64_t v) noexcept
{
    return std::sqrt(static_cast<float>(v) * 0x1p-62f);
}

} // namespace detail

} // namespace mmj::numerics::sampling
