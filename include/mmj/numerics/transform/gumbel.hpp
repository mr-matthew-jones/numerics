// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// transform/gumbel.hpp
/// @file
/// @brief Gumbel variates by inversion: x = −ln(−ln u).
#pragma once

#include <cmath>
#include <cstdint>

#include "../detail/host_device.hpp"
#include "../conversion/fixed_point.hpp"
#include "detail/conversion.hpp"

namespace mmj::numerics::transform {

/// @brief A standard Gumbel variate, by inverting its distribution function, −ln(−ln u).
///
/// This is the type I extreme value distribution, the one of `std::extreme_value_distribution`: the limit of the largest of
/// many values. Its location is 0 and its scale 1.
///
/// A 32-bit sample x is read as the middle of its step, u = (x + ½) / 2³², as Normal does. So u is never 0 or 1, and the result is
/// always finite, in [−3.13, 22.87].
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure. The result increases with x, apart from rounding.
///
/// @see [Accuracy and timing results](results.html#Gumbel)
class Gumbel
{
public:
    /// @brief −ln(−ln u) in `float`, with u rounded to `float` first.
    ///
    /// @param x A uniform sample, read as u = x / 2³² in [0, 1), rounded to nearest.
    /// @return The Gumbel variate. It is −∞ at x = 0, and +∞ for the last 128 inputs, where u rounds to 1.
    ///
    /// The upper tail is coarse, because floats just below 1 are 2⁻²⁴ apart. Near u = 1/e, where the result crosses 0, the
    /// inner logarithm is close to −1, and its rounding leaves few correct digits.
    MMJ_NUMERICS_HD static float standard(std::uint32_t x)
    {
        const float u = fixed_point_cast<float, FixedRange::Unit, RoundDirection::Nearest>(x);
        return -std::log(-std::log(u));
    }

    /// @brief −ln(−ln u), using only integers and `float`, by a formula for each of three ranges of u.
    ///
    /// @tparam BranchFree Whether to evaluate every formula, and choose one. The results are the same. A single call
    ///         is slower, but a compiler that has a vector logarithm, usually only with `-ffast-math`, can then vectorise a loop of calls.
    /// @param x A uniform sample, read as u = (x + ½) / 2³².
    /// @return The Gumbel variate, in [−3.13, 22.87].
    ///
    /// 1. **The middle, 0.1 ≤ u < 0.8,** has 70% of the inputs and needs no logarithm. The result is 0 at u = 1/e, so the formula is in
    ///    q = u − 1/e. The nearest input to 1/e is subtracted in integers, so q has no cancellation:
    ///
    ///        e · q + q² · num / den
    ///
    ///    The first term is the slope at 1/e. The ratio is a rational minimax fit of degree (5, 5), made for this library: see centre(). Before rounding, the relative error of
    ///    the result is about 2.3 × 10⁻⁸, less than half an ulp, also next to 0.
    /// 2. **The upper tail, u ≥ 0.8,** uses ū = 1 − u, formed in integers. −ln u is ū (1 + ū/2 + ū²/3 + …), so
    ///
    ///        −ln(−ln u) = −ln ū − ū · poly(ū)
    ///
    ///    with one logarithm, and ū keeps the tail precise. The polynomial is a minimax fit too.
    /// 3. **The lower tail, u < 0.1,** is −ln(−ln u) as it stands. Neither logarithm is near 0 there, so nothing is lost.
    template <bool BranchFree = false>
    MMJ_NUMERICS_HD static float quantile(std::uint32_t x)
    {
        // Only the form without a branch can be vectorised, so the other one uses the scalar conversion.
        const auto real = [](std::int32_t i) {
            if constexpr (BranchFree)
                return static_cast<float>(i);
            else
                return detail::scalar_cast<float>(i);
        };
        const bool lower = x < lower_end;
        if constexpr (BranchFree)
        {
            // The mask only matters in the middle, where this result is not used. It keeps the logarithm's argument above 0.
            const auto tail = static_cast<std::int32_t>((lower ? x : ~x) & 0x7fff'ffffu);
            const float p = middle_of_step(real(tail));
            const float l = -std::log(p);
            const float lower_tail = -std::log(l);
            const float upper_tail = l - p * log_ratio(p);

            const auto dx = static_cast<std::int32_t>(x - origin);
            const float middle = centre(real(dx));

            const bool in_middle = x - lower_end < upper_start - lower_end;
            return in_middle ? middle : lower ? lower_tail : upper_tail;
        }
        else
        {
            if (x - lower_end < upper_start - lower_end)
            {
                const auto dx = static_cast<std::int32_t>(x - origin);
                return centre(real(dx));
            }
            // With -ffast-math, GCC would otherwise evaluate every formula for every sample. Outside its own range, a
            // formula takes the logarithm of a negative number, for which glibc's vector logarithm is very slow.
            detail::keep_branch<true>();
            if (lower)
            {
                const float u = middle_of_step(real(static_cast<std::int32_t>(x)));
                return -std::log(-std::log(u));
            }
            const float p = middle_of_step(real(static_cast<std::int32_t>(~x))); // ū
            return -std::log(p) - p * log_ratio(p);
        }
    }

    /// @brief −ln(−ln u), by quantile(), using only integers and `float`.
    ///
    /// @param x A uniform sample, read as u = (x + ½) / 2³².
    /// @return The Gumbel variate, in [−3.13, 22.87].
    ///
    /// Measured over all 2³² inputs, the error is at most 3 ulp, and 0.42 ulp on average. The recommended version.
    MMJ_NUMERICS_HD static float accurate(std::uint32_t x) { return quantile<detail::fast_two_logs>(x); }

    /// @brief The standard Gumbel variate −ln(−ln u), by the recommended version. Call this one by default.
    ///
    /// @param x A uniform sample, read as u = (x + ½) / 2³².
    /// @return The Gumbel variate, in [−3.13, 22.87].
    ///
    /// This is always the recommended function in the current release of the library. At present it
    /// forwards to `accurate`.
    MMJ_NUMERICS_HD static float transform(std::uint32_t x) { return accurate(x); }

    /// @brief The same function in `double`, rounded once to `float`.
    ///
    /// The accuracy tests compare every other version with this one. It is not meant for production use.
    ///
    /// @param x A uniform sample, read as u = (x + ½) / 2³².
    /// @return The function evaluated in `double`, rounded to `float`.
    ///
    /// Near u = 1/e, even `double` loses digits in −ln(−ln u). With u = 1/e + q, −ln u is 1 − ln(1 + e·q), so the middle uses
    /// −ln(1 − ln(1 + e·q)), as two calls of `log1p`.
    MMJ_NUMERICS_HD static float reference(std::uint32_t x)
    {
        if (x - lower_end < upper_start - lower_end)
        {
            const auto dx = static_cast<std::int32_t>(x - origin);
            const double q = static_cast<double>(dx) * 0x1p-32 - 4.7055236157749112e-11;
            return static_cast<float>(-std::log1p(-std::log1p(2.7182818284590452 * q)));
        }
        const double u = static_cast<double>(x) * 0x1p-32 + 0x1p-33;
        return static_cast<float>(-std::log(-std::log(u)));
    }

private:
    static constexpr std::uint32_t lower_end = 0x1999'999a;   ///< 0.1 · 2³², where the middle formula starts
    static constexpr std::uint32_t upper_start = 0xcccc'cccd; ///< 0.8 · 2³², where the upper tail starts
    static constexpr std::uint32_t origin = 0x5e2d'58d8;      ///< the x whose u is nearest to 1/e: u − 1/e = −4.7 · 10⁻¹¹

    /// (i + ½) · 2⁻³². The product comes first so that it can be one FMA.
    MMJ_NUMERICS_HD static float middle_of_step(float i) { return i * 0x1p-32f + 0x1p-33f; }

    /// −ln(−ln u) for 0.1 ≤ u < 0.8, from dx, the distance of x to `origin`.
    ///
    /// Custom fit, not from a publication: a rational minimax approximation of degree (5, 5), fitted for this library by Lawson's
    /// method (reweighted least squares). The form is the well-known one of Wichura's AS 241 and Acklam's formula. It is in Horner's
    /// form, and each polynomial is one expression, because by default Clang does not fuse multiply-adds across statements.
    MMJ_NUMERICS_HD static float centre(float dx)
    {
        const float q = dx * 0x1p-32f - 4.70552362e-11f;
        const float num = ((((       1.928404559f
                              * q - 10.02676219f)
                              * q -  8.087243397f)
                              * q +  6.458003144f)
                              * q +  3.347595509f)
                              * q -  1.422473228e-06f;
        const float den = ((((      5.305568027f
                              * q + 3.968900502f)
                              * q - 8.795390982f)
                              * q - 3.598519073f)
                              * q + 2.608642362f)
                              * q + 1.0f;
        return 2.71828183f * q + q * q * num / den;
    }

    /// ln(−ln(1 − p) / p) / p for 0 < p ≤ 0.2. Before rounding, it adds a relative error of about 10⁻⁸ to the result.
    ///
    /// Custom fit: a polynomial minimax approximation of degree 5 in Horner's form, fitted in the same way as centre().
    MMJ_NUMERICS_HD static float log_ratio(float p)
    {
        return ((((      0.1004017348f
                   * p + 0.05054061035f)
                   * p + 0.08948201137f)
                   * p + 0.1248234844f)
                   * p + 0.2083395775f)
                   * p + 0.5f;
    }
};

} // namespace mmj::numerics::transform
