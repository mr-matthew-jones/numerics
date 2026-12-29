// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// distribution/normal_polar_scale.hpp
/// @file
/// @brief Scale factors for the Marsaglia polar method, a building block of the normal distribution.
///
/// These classes are radius scaling functions: an operation applied to the radius of each point of the
/// unit disc. They return the factor k(r²) that the point is multiplied by, which moves it from radius
/// r to k · r and leaves its angle alone. They don't return a normal variate. For those, use
/// `distribution::Normal` in `mmj/numerics/distribution/normal.hpp`, or
/// `sampling::NormalDistributionSampler` in `mmj/numerics/sampling/normal_distribution.hpp`.
///
/// Notation, the same in both classes:
///
/// - u = r² is the squared radius of the disc point: 0 at the centre and 1 at the rim.
/// - ū = 1 − u is its complement, `u_bar` in code: 1 at the centre and 0 at the rim.
///
/// What each function takes:
///
/// | Function | `NormalPolarScaleClassical` | `NormalPolarScaleModified` |
/// |---|---|---|
/// | `standard`, `accurate`, `reference` | u, as a 32-bit integer | u, as a 32-bit integer |
/// | in `double` | `scale(u)` | `scale_from_complement(u_bar)` |
/// | in `float` only | `scale(u, u_bar)` | `scale_from_complement(u_bar)` |
///
/// So the 32-bit input is always u, never ū, and a function that takes ū alone says so in its name.
/// The `scale` functions are the formula itself, for code that has the squared radius to higher
/// precision, such as `sampling::NormalDistributionSampler`.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "../detail/host_device.hpp"
#include "../conversion/round_cast.hpp"
#include "../conversion/fixed_point.hpp"
#include "detail/conversion.hpp"

namespace mmj::numerics::distribution {

/// @brief The Marsaglia–Bray polar method scale factor √(−2 ln u / u), where u = r².
///
/// A point p of the unit disc with squared radius u, times this factor, gives two independent
/// standard normal variates. The caller supplies the disc point. The centre of the disc maps to
/// infinity and the rim to the mode, so precision near the mode needs ln u for u → 1.
///
/// For a uniform u, the factor k is itself a random variable, on (0, ∞). With z = k² / 2 and W the
/// Lambert W function, its distribution function is P(K ≤ k) = 1 − W(z) / z. The factor falls as u rises,
/// so this class is the inverse of the survival function 1 − P(K ≤ k), and not of P(K ≤ k) itself.
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
///
/// @see [Accuracy and timing results](results.html#NormalPolarScaleClassical)
class NormalPolarScaleClassical
{
public:
    /// @brief √(−2 ln u / u) in `double`: Marsaglia's formula as published.
    ///
    /// @param u The squared radius r² of the disc point, in (0, 1).
    /// @return The scale factor. It grows without limit as u → 0 and is infinite at 0.
    ///
    /// Accurate to a few `double` ulp for the u it is given. Near the rim, ln u is close to 0, so
    /// any rounding already in u is magnified by about 1 / (1 − u).
    MMJ_NUMERICS_HD static double scale(double u) { return std::sqrt(-2.0 * std::log(u) / u); }

    /// @brief √(−2 ln u / u) entirely in `float`, from both u and its complement ū = 1 − u.
    ///
    /// @param u The squared radius r² of the disc point, in (0, 1], rounded once from its exact value.
    /// @param u_bar The complement ū = 1 − r², in (0, 1], also rounded once from its exact value. Do
    ///        not compute it as `1.0f - u`, which has already lost the digits that matter near the rim.
    /// @return The scale factor. It grows without limit as u → 0 and is infinite at 0.
    ///
    /// This is √(−2 ln u / u). The only difficulty is ln u near the rim. There ln u ≈ −ū, a tiny
    /// number, but the nearest `float` to u is a multiple of 2⁻²⁴ away from 1, so `log(u)` is far off
    /// or 0. ū is still precise, so the code gets the size of ln u from ū instead, in three steps.
    ///
    /// 1. **An exact identity.** Multiply and divide by the same number, written as 1 − u below the
    ///    line and as ū above it:
    ///
    ///        ln u = ln u · ū / (1 − u) = L(u) · ū,   where L(x) = ln x / (1 − x)
    ///
    /// 2. **An approximation.** Replace u with its `float` value t, but only inside L:
    ///
    ///        ln u ≈ L(t) · ū
    ///
    ///    This is safe because L is nearly flat near 1: L(x) = −(1 + (1 − x)/2 + (1 − x)²/3 + …), so
    ///    an error of 2⁻²⁴ in x changes L by a factor of only about 1 + 2⁻²⁵. The numerator ln t and
    ///    the denominator 1 − t are each far off, but by the same factor, which cancels.
    ///
    /// 3. **The same product, regrouped** as the code has it:
    ///
    ///        ln u ≈ ln t · [ū / (1 − t)]
    ///
    ///    The bracket is `correction`: the true distance from the rim over the distance that t has. It
    ///    would be exactly 1 if t were u, and it is 1 to within rounding away from the rim.
    ///
    /// For example, at ū = 10⁻⁸, t is 1 − 5.96 × 10⁻⁸:
    ///
    /// | Quantity | Value |
    /// |---|---|
    /// | ln t | −5.96 × 10⁻⁸, about 6 times too large |
    /// | correction = 10⁻⁸ / (5.96 × 10⁻⁸) | 0.168 |
    /// | ln t · correction | −1.00 × 10⁻⁸, which is ln u |
    ///
    /// t is kept below 1, because at 1 the product would be 0 · (ū / 0). Its error is then up to 2⁻²⁴
    /// instead of 2⁻²⁵, which step 2 allows for. No `log1p` or branch is needed.
    ///
    /// **Reference.** This is a known way to compute log1p(x) from a plain `log`, credited to William
    /// Kahan: with w = 1 + x rounded, log1p(x) ≈ ln w · x / (w − 1). Here x = −ū and w = t. See
    /// D. Goldberg,
    /// [What Every Computer Scientist Should Know About Floating-Point Arithmetic](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html),
    /// ACM Computing Surveys 23(1), 1991, Theorem 4. Two things differ here:
    ///
    /// - Goldberg's error bound is stated for 0 ≤ x < ¾, and here x is negative. The explanation above
    ///   still holds, but the accuracy stated for `sampling::NormalDistributionSampler` is
    ///   measured, not taken from the theorem.
    /// - Where w rounds to 1, the usual method returns x. Here t is kept below 1 instead, which gives
    ///   the same result to within rounding, without a branch.
    ///
    /// **Why not simply `log1p`?** `log1p(-u_bar)` is accurate near the rim, but as u → 0, ū rounds to
    /// 1 and the small u is lost. That is the tail of the distribution, and at ū = 1 the result is
    /// infinite. Covering both ends takes a split: `log(u)` for u < ½ and `log1p(-u_bar)` above. The
    /// split is simpler to follow and slightly more accurate, but slower, so it is kept only as a
    /// comment in the function body. Measured for this function alone:
    ///
    /// | | This version | Split | `log1p` only |
    /// |---|---|---|---|
    /// | Largest error, u < ½ | 2.2 ulp | 1.7 ulp | infinite |
    /// | Largest error, u ≥ ½ | 2.3 ulp | 1.7 ulp | 1.8 ulp |
    /// | Time, scalar | 3.1 ns | 6.0 ns | 6.9 ns |
    /// | Time, vectorised (AVX2) | 0.7 ns | 1.2 ns | 0.8 ns |
    ///
    /// Errors are over 16 million points, spread evenly in the logarithm of the smaller of u and ū.
    /// Times are per call on uniform random u, with GCC 13 and glibc 2.39 on a 2.3 GHz Xeon: scalar at
    /// `-O2`, vectorised at `-O3 -mavx2 -mfma -ffast-math`. Errors were measured in the scalar build.
    MMJ_NUMERICS_HD static float scale(float u, float u_bar)
    {
        // Alternative: split at the median. Slightly more accurate, but about half the speed (see above).
        //
        //   const float ln_u = u < 0.5f ? std::log(u) : std::log1p(-u_bar);
        //   return std::sqrt(-2.0f * ln_u / u);

        const float t = std::min(u, 1.0f - 0x1p-24f);  // u, kept below 1
        const float correction = u_bar / (1.0f - t);   // 1 if t were exactly u
        const float ln_u = std::log(t) * correction;
        return std::sqrt(-2.0f * ln_u / u);
    }

    /// @brief √(−2 ln u / u), with u rounded to `float` and the logarithm in `double`.
    ///
    /// @param x The squared radius u = r² as a 0.32 fixed-point value, u = x / 2³² in [0, 1).
    /// @return The scale factor; it grows without limit as u → 0.
    ///
    /// Loses precision near the mode (u → 1). Its maximum error, over every input except x = 0, is about 1.7 × 10⁷ ulp.
    MMJ_NUMERICS_HD static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, FixedRange::Unit, RoundDirection::Nearest>(x);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u) / u));
    }

    /// @brief √(−2 ln u / u) in `float`, by scale(u, u_bar) with u and ū = 1 − u each exact in integers.
    ///
    /// Each is rounded to `float` once, so both ends keep their precision. There is no branch and no
    /// `double`. See scale(float, float) for the method, and for the alternative that splits at the median.
    ///
    /// @param x The squared radius u = r² as a 0.32 fixed-point value, u = x / 2³² in [0, 1).
    /// @return The scale factor; it grows without limit as u → 0.
    ///
    /// Measured over every input except x = 0: maximum error under 3 ulp against `reference`. The recommended version.
    MMJ_NUMERICS_HD static float accurate(uint32_t x)
    {
        const float u = detail::to_float<detail::for_log>(x) * 0x1p-32f;
        const float u_bar = detail::complement_to_float<detail::for_log>(x) * 0x1p-32f;
        return scale(u, u_bar);
    }

    /// @brief The scale factor √(−2 ln u / u), by the recommended version. Call this one by default.
    ///
    /// @param x The squared radius u = r² as a 0.32 fixed-point value, u = x / 2³² in [0, 1).
    /// @return The scale factor; it grows without limit as u → 0.
    ///
    /// The result is a scale factor, not a normal variate. Multiply both coordinates of the disc point by
    /// it to get two independent standard normal variates.
    ///
    /// This is always the recommended function in the current release of the library. At present it
    /// forwards to `accurate`.
    MMJ_NUMERICS_HD static float transform(uint32_t x)
    {
        return accurate(x);
    }

    /// @brief The same formula in `double`, rounded once to `float`.
    ///
    /// The accuracy tests compare every other version with this one. It is not meant for production use.
    ///
    /// @param x The squared radius u = r² as a 0.32 fixed-point value, u = x / 2³² in [0, 1).
    /// @return The formula evaluated in `double`, rounded to `float`.
    MMJ_NUMERICS_HD static float reference(uint32_t x)
    {
        auto u = fixed_point_cast<double, FixedRange::Unit, RoundDirection::Nearest>(x);
        return static_cast<float>(scale(u));
    }
};

/// @brief A reversed polar method scale factor √(−2 ln ū / u), where u = r² and ū = 1 − u.
///
/// This is the classical factor with ū in place of u inside the logarithm. The divisor is still u,
/// because it cancels the length of the disc point.
///
/// Since ū is also uniform the output is still normal, but the origin stays at the origin and
/// the rim maps to infinity. The classical mapping can badly distort the local structure of
/// low-discrepancy or blue-noise input. This one preserves it much better around the origin, where the
/// normal distribution is densest.
/// See https://observablehq.com/@workspace-zero/marsaglia-modified for background.
///
/// For a uniform u, the factor k is itself a random variable, on (√2, ∞). With z = k² / 2 and W the
/// Lambert W function (principal branch), its distribution function is P(K ≤ k) = 1 + W(−z e⁻ᶻ) / z. The
/// factor rises with u, so this class is its inverse, like the other inverse distribution functions here.
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
///
/// @see [Accuracy and timing results](results.html#NormalPolarScaleModified)
class NormalPolarScaleModified
{
public:
    /// @brief √(−2 ln ū / u) in `double`, from the complement ū = 1 − r² alone: √(−2 ln ū / (1 − ū)).
    ///
    /// @param u_bar The complement ū = 1 − r² of the squared radius, in (0, 1], not r² itself. Form it
    ///        exactly and round it once, so that the tail, ū → 0, keeps its precision.
    /// @return The scale factor, at least √2.
    ///
    /// The divisor u is not a parameter, because u = 1 − ū exactly:
    ///
    ///     ln ū / u = ln ū / (1 − ū) = L(ū),   where L(x) = ln x / (1 − x)
    ///
    /// Near the centre, ū is close to 1, and rounding it to `double` loses most of u. But L is nearly
    /// flat near 1, so evaluating it at the rounded ū is accurate. That only works if the same rounded
    /// ū is in both places. Dividing by a more precise u would be worse, because the errors would no
    /// longer cancel. No `log1p` or branch is needed. The `float` overload of
    /// NormalPolarScaleClassical::scale uses the same L, explains why it is flat, and gives the reference.
    ///
    /// At ū = 1 the ratio would be 0/0. So ū is limited to the largest `double` below 1, which gives
    /// the limit, √2.
    MMJ_NUMERICS_HD static double scale_from_complement(double u_bar)
    {
        u_bar = std::min(u_bar, 1.0 - 0x1p-53);
        return std::sqrt(-2.0 * std::log(u_bar) / (1.0 - u_bar));
    }

    /// @brief The same formula entirely in `float`, √(−2 ln ū / (1 − ū)).
    ///
    /// @param u_bar The complement ū = 1 − r² of the squared radius, in (0, 1], not r² itself, rounded
    ///        once from its exact value.
    /// @return The scale factor, at least √2.
    ///
    /// As in the `double` overload, ln ū / u = L(ū) with L(x) = ln x / (1 − x), which is nearly flat
    /// near 1, so rounding ū to `float` does no harm. The classical `scale(u, u_bar)` has to multiply
    /// L(u) by ū / u. Here nothing is left over, so ū is enough. See there for the reference, to Goldberg
    /// and Kahan. ū is limited to the largest `float` below 1, which gives the limit, √2.
    ///
    /// A split, with ln ū from `log1p(-u)` for u < ½ and `log(u_bar)` above, would need u as well. It
    /// has the same largest error, 1.6 ulp, and takes about twice the time (scalar 5.5 ns against
    /// 2.7 ns), so there is no reason to prefer it here. The conditions are those given there.
    MMJ_NUMERICS_HD static float scale_from_complement(float u_bar)
    {
        u_bar = std::min(u_bar, 1.0f - 0x1p-24f);
        return std::sqrt(-2.0f * std::log(u_bar) / (1.0f - u_bar));
    }

    /// @brief √(−2 ln ū / u), with u and ū = 1 − u in `float` and the logarithm in `double`.
    ///
    /// @param x The squared radius u = r² as a 0.32 fixed-point value, u = x / 2³² in [0, 1).
    /// @return The scale factor, at least √2.
    ///
    /// Loses precision near the mode (u → 0) and cuts off the tail (u → 1). Its maximum error, over every input except x = 0, is about 1.2 × 10⁷ ulp,
    /// apart from the last 128 inputs, where u rounds to 1 and the result is infinite.
    MMJ_NUMERICS_HD static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, FixedRange::Unit, RoundDirection::Nearest>(x);
        return static_cast<float>(std::sqrt(-2.0 * std::log(1.0f - u) / u));
    }

    /// @brief √(−2 ln ū / u) in `float`, by scale_from_complement(u_bar) with ū = 1 − u exact in integers.
    ///
    /// The input is still u, not ū. ū is rounded to `float` once, so both ends keep their precision.
    /// There is no branch and no `double`. See scale_from_complement(float) for the method, and for the
    /// alternative that splits at the median.
    ///
    /// @param x The squared radius u = r² as a 0.32 fixed-point value, u = x / 2³² in [0, 1).
    /// @return The scale factor, at least √2. x = 0 gives the limit, √2.
    ///
    /// Measured over every input except x = 0: maximum error under 3 ulp against `reference`. The recommended version.
    MMJ_NUMERICS_HD static float accurate(uint32_t x)
    {
        const float u_bar = detail::complement_to_float<detail::for_log>(x) * 0x1p-32f;
        return scale_from_complement(u_bar);
    }

    /// @brief The scale factor √(−2 ln ū / u), by the recommended version. Call this one by default.
    ///
    /// @param x The squared radius u = r² as a 0.32 fixed-point value, u = x / 2³² in [0, 1).
    /// @return The scale factor, at least √2. x = 0 gives the limit, √2.
    ///
    /// The result is a scale factor, not a normal variate. Multiply both coordinates of the disc point by
    /// it to get two independent standard normal variates.
    ///
    /// This is always the recommended function in the current release of the library. At present it
    /// forwards to `accurate`.
    MMJ_NUMERICS_HD static float transform(uint32_t x)
    {
        return accurate(x);
    }

    /// @brief The same formula in `double`, rounded once to `float`.
    ///
    /// The accuracy tests compare every other version with this one. It is not meant for production use.
    ///
    /// @param x The squared radius u = r² as a 0.32 fixed-point value, u = x / 2³² in [0, 1).
    /// @return The formula evaluated in `double`, rounded to `float`.
    MMJ_NUMERICS_HD static float reference(uint32_t x)
    {
        auto u = fixed_point_cast<double, FixedRange::Unit, RoundDirection::Nearest>(x);
        return static_cast<float>(std::sqrt(-2.0 * std::log(1.0 - u) / u));
    }
};

} // namespace mmj::numerics::distribution
