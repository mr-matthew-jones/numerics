// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/disc.hpp
/// @file
/// @brief A point uniformly distributed in the unit disc, from a generator of 32-bit pairs.
///
/// This is the bottom of the sampling layer. `normal_distribution.hpp` and `directions.hpp` map the disc
/// point to normal variates and to directions. The point is held exactly in integers, so each
/// mapping can form 1 − r² or 2 − r² exactly before anything is rounded.
#pragma once

#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>

/// @brief Finished samples, such as normal pairs and directions, from a generator of 32-bit pairs.
namespace mmj::numerics::sampling {

/// Signed fixed point with 31 fractional bits: the integer v stands for v · 2⁻³¹. The coordinates of a
/// disc point are held this way.
namespace detail::fixed31 {

/// The value of one unit, 2⁻³¹. A power of two, so it is also exact when promoted to `double`.
inline constexpr float scale = 0x1p-31f;

} // namespace detail::fixed31

/// Unsigned fixed point with 62 fractional bits: the integer v stands for v · 2⁻⁶². The squared radius
/// of a disc point is held this way.
namespace detail::fixed62 {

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
inline Real to_real(std::uint64_t v) noexcept
{
    assert(v <= one);
    if constexpr (Vector)
    {
        const auto hi = static_cast<std::int32_t>((v + 0x8000'0000u) >> 32);
        const auto lo = static_cast<std::int32_t>(static_cast<std::uint32_t>(v));
        return static_cast<Real>(static_cast<double>(hi) * 0x1p32 + static_cast<double>(lo)) * Real{scale};
    }
    else
        return static_cast<Real>(static_cast<std::int64_t>(v)) * Real{scale};
}

/// √(v · 2⁻⁶²) for an exact integer v: one rounding to `float`, then a correctly rounded square root.
inline float sqrt(std::uint64_t v) noexcept
{
    return std::sqrt(static_cast<float>(v) * scale);
}

} // namespace detail::fixed62

/// @brief A uniformly distributed point of the unit disc.
///
/// The other samplers build on this one: each maps a DiscSampler::Point to its own result with
/// `transform(p)`, and draws the point itself with `sample(next)`.
class DiscSampler
{
public:
    /// @brief A point of the open unit disc, x² + y² < 1, held exactly in integers.
    ///
    /// The coordinates are x · 2⁻³¹ and y · 2⁻³¹, and the squared radius is r2 · 2⁻⁶² = x² + y²,
    /// computed exactly. For a point from DiscSampler::sample(), r2 < 2⁶², so the point is strictly
    /// inside the disc and both coordinates are in (−1, 1). Candidates can have a coordinate of
    /// exactly −1 (x = −2³¹), but then r2 ≥ 2⁶², so they are rejected. The rim itself is excluded
    /// because it has probability zero and because u() needs r2 < 2⁶².
    ///
    /// The largest accepted r2 is 2⁶² − 3, a squared radius of 1 − 3 · 2⁻⁶², for example at
    /// x = 337817755, y = 2120746374. Neither 2⁶² − 1 nor 2⁶² − 2 is a sum of two squares. So u() is
    /// at most 2³² − 1.
    struct Point
    {
        std::int32_t x;   ///< x coordinate, in units of 2⁻³¹.
        std::int32_t y;   ///< y coordinate, in units of 2⁻³¹.
        std::uint64_t r2; ///< Squared radius x² + y², in units of 2⁻⁶²; below 2⁶² for an accepted point.

        /// @brief The squared radius as a 0.32 fixed-point input u, rounded down.
        ///
        /// @pre valid(). A point built by hand with r2 = 2⁶² would give a value of 2³², which does not
        ///      fit in 32 bits and wraps to 0. Debug builds assert this.
        /// @return ⌊r² · 2³²⌋, the input that the scalar classes in `mmj/numerics/distribution/` take.
        ///         The samplers here use the full r2 instead.
        constexpr std::uint32_t u() const noexcept
        {
            assert(valid());
            return static_cast<std::uint32_t>(r2 >> 30);
        }

        /// @brief Whether the squared radius is strictly inside the disc, r2 < 2⁶².
        ///
        /// @return `true` for every point from DiscSampler::sample(), which uses this as its accept
        ///         test.
        ///
        /// It checks only r2. It does not check that r2 equals x² + y², so a point built by hand with a
        /// wrong r2 can still pass.
        constexpr bool valid() const noexcept { return r2 < detail::fixed62::one; }
    };

    /// @brief Draws pairs from `next` until one lands strictly inside the unit disc.
    ///
    /// This is rejection sampling, so one call can use several pairs. That matters for a structured
    /// generator, whose pairs are not all used.
    ///
    /// @tparam Generator A callable with no arguments that returns two `uint32_t` values, as a
    ///         `std::pair`, a `std::array` or any type that a structured binding can split in two.
    /// @param next The generator. Each call is one candidate point.
    /// @return The first candidate inside the disc.
    ///
    /// Each 32-bit sample a is read as the fixed-point value a · 2⁻³² in [0, 1) and mapped to the
    /// candidate coordinate 2a · 2⁻³² − 1 in [−1, 1) by flipping its top bit. That map is monotone,
    /// so neighbouring samples stay neighbours. The accept test x² + y² < 2⁶² is an exact 64-bit integer compare. It is
    /// strict, so candidates on the rim, including those with a coordinate of exactly −1, are
    /// rejected. The test is Point::valid(). A candidate is accepted with probability
    /// π/4 ≈ 0.785, so on average 1.27 pairs are drawn.
    ///
    /// @warning `next` must give a new pair on each call. The loop ends only when a candidate is
    ///          accepted, so if a generator returns the same pair every time and that pair is outside
    ///          the disc, this never returns. An example is a lambda that calls OpenQMC's `drawSample`
    ///          on one domain: that function is `const`, so it repeats its result. Such a lambda has to
    ///          move to a new domain on each call.
    template <class Generator>
        requires std::invocable<Generator&>
    static Point sample(Generator&& next)
    {
        for (;;)
        {
            auto [a, b] = next();
            const auto x = static_cast<std::int32_t>(static_cast<std::uint32_t>(a) ^ 0x8000'0000u);
            const auto y = static_cast<std::int32_t>(static_cast<std::uint32_t>(b) ^ 0x8000'0000u);
            const Point p{x, y,
                          static_cast<std::uint64_t>(std::int64_t{x} * x) +
                              static_cast<std::uint64_t>(std::int64_t{y} * y)};
            if (p.valid())
                return p;
        }
    }
};

namespace detail {

/// The most candidates draw_block() takes. Its arrays and the points then fit in the L1 cache with room to
/// spare, and the loops are long enough for vectors to pay off.
inline constexpr std::size_t block_size = 256;

/// The fewest candidates worth a block. Below this, drawing one point at a time is faster.
inline constexpr std::size_t min_block_size = 8;

/// @brief Draws `n` candidates from `next` and keeps the accepted ones, in order, at the front of `out`.
///
/// @tparam SkipCentre Whether to reject the exact centre too, r2 = 0.
/// @param next The generator, called exactly `n` times.
/// @param out Room for `n` points. Those past the returned count are left with unspecified values.
/// @param n The number of candidates, at most `block_size`.
/// @return The number of points kept.
///
/// The same candidates pass as in DiscSampler::sample(). The work is split into two loops:
///
/// 1. **Draw.** Nothing depends on the accept test, so the compiler can vectorise this loop if it can
///    vectorise `next`, as it can for a generator that hashes a counter.
/// 2. **Compact.** Every candidate is written, and the write position moves on only if it is accepted.
///    That takes the place of a branch that would be mispredicted for about one candidate in five.
template <bool SkipCentre, class Generator>
std::size_t draw_block(Generator& next, DiscSampler::Point* out, std::size_t n)
{
    assert(n <= block_size);
    std::int32_t xs[block_size], ys[block_size];
    for (std::size_t i = 0; i < n; ++i)
    {
        auto [a, b] = next();
        xs[i] = static_cast<std::int32_t>(static_cast<std::uint32_t>(a) ^ 0x8000'0000u);
        ys[i] = static_cast<std::int32_t>(static_cast<std::uint32_t>(b) ^ 0x8000'0000u);
    }
    std::size_t kept = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        const std::int64_t x = xs[i], y = ys[i];
        const DiscSampler::Point p{xs[i], ys[i], static_cast<std::uint64_t>(x * x) + static_cast<std::uint64_t>(y * y)};
        out[kept] = p; // kept <= i, so this is always in range
        kept += static_cast<std::size_t>(p.valid() & (!SkipCentre | (p.r2 != 0)));
    }
    return kept;
}

} // namespace detail

} // namespace mmj::numerics::sampling
