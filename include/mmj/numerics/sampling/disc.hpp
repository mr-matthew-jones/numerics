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

#include <algorithm>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../detail/host_device.hpp"
#include "../distribution/detail/conversion.hpp"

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
MMJ_NUMERICS_HD inline Real to_real(std::uint64_t v) noexcept
{
    assert(v <= one);
    if constexpr (Vector)
    {
        const auto hi = static_cast<std::int32_t>((v + 0x8000'0000u) >> 32);
        const auto lo = static_cast<std::int32_t>(static_cast<std::uint32_t>(v));
        return static_cast<Real>(static_cast<double>(hi) * 0x1p32 + static_cast<double>(lo)) * Real{scale};
    }
    else if constexpr (distribution::detail::fast_log)
        return static_cast<Real>(static_cast<std::int64_t>(v)) * Real{scale};
    else  // the callers take a logarithm of it, so no loop is vectorised
        return distribution::detail::scalar_cast<Real>(static_cast<std::int64_t>(v)) * Real{scale};
}

/// √(v · 2⁻⁶²) for an exact integer v: one rounding to `float`, then a correctly rounded square root.
MMJ_NUMERICS_HD inline float sqrt(std::uint64_t v) noexcept
{
    return std::sqrt(static_cast<float>(v) * scale);
}

} // namespace detail::fixed62

/// @brief How DiscSampler turns pairs of 32-bit samples, points of a square, into points of the disc.
///
/// Both give a uniform distribution over the disc. They differ in how many pairs they use, and in what
/// happens to the structure of a low-discrepancy or blue-noise generator.
enum class DiscMethod
{
    /// Draw pairs until one is inside the disc, which takes 1.27 on average. Exact in integers, and the
    /// default. With a structured generator, the cut along the rim adds an error of its own: the number of
    /// points near the rim is no longer as even as the generator made it.
    Rejection,
    /// Shirley and Chiu's concentric map, which squeezes the whole square into the disc. Each pair gives one
    /// point, so there is no loop and nothing is cut off. It keeps areas, and keeps neighbours together.
    /// The better choice for a structured generator. It needs a sine and a cosine.
    Concentric,
};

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
    ///
    /// That describes points found by rejection. A point from concentric() has the exact squared radius of
    /// the map in r2, but x and y are rounded, so there x² + y² differs slightly from r2. The samplers
    /// take the length from r2 and only the direction from x and y.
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
        MMJ_NUMERICS_HD constexpr std::uint32_t u() const noexcept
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
        MMJ_NUMERICS_HD constexpr bool valid() const noexcept { return r2 < detail::fixed62::one; }
    };

    /// @brief The concentric map: the point of the disc for one pair of samples.
    ///
    /// @tparam Real The type the direction is computed in, `double` or `float`. With `float`, only integers
    ///         and `float` are used.
    /// @param a, b The two samples. Every pair gives a point.
    /// @return A point strictly inside the disc, and never the exact centre.
    ///
    /// The square [−1, 1]² is made of square rings around its centre, and the map bends each ring into the
    /// circle of the same half-width r. It maps equal areas to equal areas, so uniform points stay uniform.
    /// In the part of the square where |p| ≥ |q|, for coordinates p and q:
    ///
    ///     (p, q) → (p cos φ, p sin φ),   φ = (π/4) (q / p)
    ///
    /// and with the two coordinates swapped in the other part. So |φ| ≤ π/4, where sine and cosine
    /// are both well conditioned.
    ///
    /// Each sample a is read as the middle of its step, (a + ½) · 2⁻³², so p is never 0 or ±1 and the points
    /// are symmetric about the centre.
    ///
    /// - **r2** is formed in integers: p² rounded down to a multiple of 2⁻⁶². So 1 − r² is accurate
    ///   near the rim, where the modified normal mapping needs it.
    /// - **x and y** are within about 2⁻³¹ in `double`. In `float` they have a relative error of a few ulp too.
    /// - **The centre** is replaced by the point next to it, (2⁻³¹, 0), because the classical normal mapping
    ///   sends the centre to infinity. This affects only the 4 innermost of the 2⁶⁴ pairs.
    ///
    /// The radius depends on one 32-bit sample, not on both, so 1 − r² is at least 2⁻³¹. Rejection gets much
    /// closer to the rim, 3 · 2⁻⁶².
    ///
    /// Reference: P. Shirley and K. Chiu, A Low Distortion Map Between Disk and Square, Journal of
    /// Graphics Tools 2(3), 1997.
    template <class Real = double>
        requires std::same_as<Real, double> || std::same_as<Real, float>
    MMJ_NUMERICS_HD static Point concentric(std::uint32_t a, std::uint32_t b) noexcept
    {
        // The coordinates are (s + ½) · 2⁻³¹ and (t + ½) · 2⁻³¹.
        const auto s = static_cast<std::int32_t>(a ^ 0x8000'0000u);
        const auto t = static_cast<std::int32_t>(b ^ 0x8000'0000u);
        // |s + ½| = m + ½, with m = s for s ≥ 0 and −s − 1 below.
        const bool wide = (s < 0 ? ~s : s) >= (t < 0 ? ~t : t);
        const std::int32_t p = wide ? s : t, q = wide ? t : s;
        const auto m = static_cast<std::uint64_t>(p < 0 ? ~p : p);
        const std::uint64_t r2 = m * m + m; // ⌊(m + ½)²⌋, below 2⁶²

        constexpr auto half = static_cast<Real>(0.5);
        constexpr auto quarter_pi = static_cast<Real>(0.785398163397448309616);
        const Real r = static_cast<Real>(p) + half;
        const Real phi = quarter_pi * ((static_cast<Real>(q) + half) / r);
        const std::int32_t along = to_coordinate(r * std::cos(phi)), across = to_coordinate(r * std::sin(phi));
        // The four innermost inputs all have m = 0, and get the point next to the centre. There is no branch,
        // so that a loop can be vectorised.
        const bool inner = m == 0;
        return {inner ? 1 : wide ? along : across, inner ? 0 : wide ? across : along, inner ? 1 : r2};
    }

    /// @brief A point of the disc from the pairs that `next` returns, by the chosen method.
    ///
    /// ```cpp
    /// DiscSampler::Point p = DiscSampler::sample(next);                         // rejection
    /// DiscSampler::Point q = DiscSampler::sample<DiscMethod::Concentric>(next); // one pair, no loop
    /// ```
    ///
    /// **Rejection**, the default, draws pairs from `next` until one lands strictly inside the unit disc.
    /// So one call can use several pairs. That matters for a structured generator, whose pairs are not
    /// all used. The rest of this description is about rejection.
    ///
    /// **Concentric** calls `next` exactly once and returns concentric() of the pair.
    ///
    /// @tparam Method How to get from the square to the disc.
    /// @tparam Real The type concentric() works in. Rejection uses only integers and ignores it.
    /// @tparam Generator A callable with no arguments that returns two `uint32_t` values, as a
    ///         `std::pair`, a `std::array` or any type that a structured binding can split in two.
    /// @param next The generator. Each call is one candidate point.
    /// @return The first candidate inside the disc, or the concentric map of the one pair.
    ///
    /// Each 32-bit sample a is read as the fixed-point value a · 2⁻³² in [0, 1) and mapped to the
    /// candidate coordinate 2a · 2⁻³² − 1 in [−1, 1) by flipping its top bit. That map is monotone,
    /// so neighbouring samples stay neighbours. The accept test x² + y² < 2⁶² is an exact 64-bit integer compare. It is
    /// strict, so candidates on the rim, including those with a coordinate of exactly −1, are
    /// rejected. The test is Point::valid(). A candidate is accepted with probability
    /// π/4 ≈ 0.785, so on average 1.27 pairs are drawn.
    ///
    /// @warning With rejection, `next` must give a new pair on each call. The loop ends only when a candidate is
    ///          accepted, so if a generator returns the same pair every time and that pair is outside
    ///          the disc, this never returns. An example is a lambda that calls OpenQMC's `drawSample`
    ///          on one domain: that function is `const`, so it repeats its result. Such a lambda has to
    ///          move to a new domain on each call. The concentric method has no such requirement.
    template <DiscMethod Method = DiscMethod::Rejection, class Real = double, class Generator>
        requires std::invocable<Generator&>
    MMJ_NUMERICS_HD static Point sample(Generator&& next)
    {
        if constexpr (Method == DiscMethod::Concentric)
        {
            auto [a, b] = next();
            return concentric<Real>(static_cast<std::uint32_t>(a), static_cast<std::uint32_t>(b));
        }
        else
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
    }

private:
    /// Rounds towards zero. In `float`, a coordinate just below 2³¹ can round up to it, which does not fit.
    template <class Real>
    MMJ_NUMERICS_HD static std::int32_t to_coordinate(Real v) noexcept
    {
        constexpr Real largest = std::is_same_v<Real, float> ? static_cast<Real>(0x1p31 - 128) : static_cast<Real>(0x1p31 - 1);
        return static_cast<std::int32_t>(std::clamp(v, -largest, largest));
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
