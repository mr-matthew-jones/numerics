// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// distribution/normal_inverse_cdf.hpp
/// @file
/// @brief One uniform sample to one standard normal variate, by the inverse of the distribution function.
///
/// This is the building block of `sampling::NormalDistributionSampler` for its default method. Use it
/// directly when each dimension of a point is needed on its own, such as a 3D or 4D low-discrepancy point:
/// apply it to each coordinate, and the point keeps its structure.
#pragma once

#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "../conversion/fixed_point.hpp"

namespace mmj::numerics::distribution {

/// @brief A standard normal variate Φ⁻¹(u), where Φ is the normal distribution function.
///
/// Φ⁻¹ has no closed form, so it is approximated by ratios of polynomials: one in the middle, and one in
/// √(−2 ln u) for each tail.
///
/// A 32-bit sample x is read as the middle of its step, u = (x + ½) / 2³². So u is never 0 or 1, the result
/// is always finite, and `accurate(~x)` is exactly `-accurate(x)`. The largest result is
/// Φ⁻¹(1 − 2⁻³³) ≈ 6.34.
///
/// Every version is a fixed, increasing function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
class NormalInverseCdf
{
public:
    /// @brief Φ⁻¹(u) by the formula that accurate() uses, but with u rounded to `float` first.
    ///
    /// @param x A uniform sample, read as u = x / 2³² in [0, 1), rounded to nearest.
    /// @return The normal variate. It is −∞ at x = 0, and +∞ for the last 128 inputs, where u rounds to 1.
    ///
    /// Rounding u loses precision near the median, where the result is close to 0, and in the upper tail.
    static float standard(std::uint32_t x)
    {
        const float u = fixed_point_cast<float, FixedRange::Unit, RoundDirection::Nearest>(x);
        const double p = u, p_bar = 1.0 - p;
        if (p == 0 || p_bar == 0)
            return p == 0 ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
        if (p < breakpoint)
            return static_cast<float>(acklam_tail(p));
        if (p_bar < breakpoint)
            return static_cast<float>(-acklam_tail(p_bar));
        return static_cast<float>(acklam_centre(p - 0.5));
    }

    /// @brief Φ⁻¹(u) in the arithmetic of `Real`, from u formed exactly in integers.
    ///
    /// @tparam Real `double` or `float`. With `float`, only integers and `float` are used.
    /// @param x A uniform sample, read as u = (x + ½) / 2³².
    /// @return The normal variate, in [−6.34, 6.34].
    ///
    /// The distance of u from the median, u − ½, and its distance from the nearer end are each formed in
    /// integers and rounded once. So nothing is lost where the textbook code subtracts from 1.
    ///
    /// - **`double`** uses P. J. Acklam's approximation. Its relative error is below 1.15 × 10⁻⁹, far less
    ///   than the rounding to `float`. Acklam made it freely available; for a description, see
    ///   [this account](https://stackedboxes.org/2017/05/01/acklams-normal-quantile-function/).
    /// - **`float`** uses the single-precision form, PPND7, of M. J. Wichura, Algorithm AS 241: The Percentage
    ///   Points of the Normal Distribution, Applied Statistics 37(3), 1988. Acklam's coefficients
    ///   cancel too much for `float`: evaluated in `float`, they are off by up to about 3000 ulp.
    ///   Measured over all 2³² inputs, the error of this version is at most 6 ulp, and 0.84 ulp on average.
    template <class Real>
        requires std::same_as<Real, double> || std::same_as<Real, float>
    static float quantile(std::uint32_t x)
    {
        // |u − ½| = (|s| + ½) · 2⁻³², from the magnitude so that both sides round alike.
        const auto s = static_cast<std::int32_t>(x ^ 0x8000'0000u);
        const Real q = (static_cast<Real>(s < 0 ? ~s : s) + Real(0.5)) * Real(0x1p-32);
        const std::uint32_t m = tail_steps(s, x);
        Real v;
        if constexpr (std::is_same_v<Real, double>)
        {
            const double p = (static_cast<double>(m) + 0.5) * 0x1p-32;
            v = p >= breakpoint ? acklam_centre(q) : -acklam_tail(p);
        }
        else
        {
            if (q <= 0.425f)
            {
                const float r = 0.180625f - q * q;
                const float num = ((59.109374720f * r + 159.29113202f) * r + 50.434271938f) * r + 3.3871327179f;
                const float den = ((67.187563600f * r + 78.757757664f) * r + 17.895169469f) * r + 1.0f;
                v = q * num / den;
            }
            else
            {
                float r = std::sqrt(-std::log((static_cast<float>(m) + 0.5f) * 0x1p-32f));
                float num, den;
                if (r <= 5.0f)
                {
                    r -= 1.6f;
                    num = ((0.17023821103f * r + 1.3067284816f) * r + 2.7568153900f) * r + 1.4234372777f;
                    den = (0.12021132975f * r + 0.73700164250f) * r + 1.0f;
                }
                else
                {
                    r -= 5.0f;
                    num = ((0.017337203997f * r + 0.42868294337f) * r + 3.0812263860f) * r + 6.6579051150f;
                    den = (0.012258202635f * r + 0.24197894225f) * r + 1.0f;
                }
                v = num / den;
            }
        }
        return static_cast<float>(s < 0 ? -v : v);
    }

    /// @brief Φ⁻¹(u), by quantile() in `double`.
    ///
    /// @param x A uniform sample, read as u = (x + ½) / 2³².
    /// @return The normal variate, in [−6.34, 6.34].
    ///
    /// Measured over all 2³² inputs, it equals `reference` for 99.15% of them, and is never more than 1 ulp
    /// away. The recommended version.
    static float accurate(std::uint32_t x) { return quantile<double>(x); }

    /// @brief The standard normal variate Φ⁻¹(u), by the recommended version. Call this one by default.
    ///
    /// @param x A uniform sample, read as u = (x + ½) / 2³².
    /// @return The normal variate, in [−6.34, 6.34].
    ///
    /// This is always the recommended function in the current release of the library. At present it
    /// forwards to `accurate`.
    static float transform(std::uint32_t x) { return accurate(x); }

    /// @brief Φ⁻¹(u) to nearly full `double` precision, rounded once to `float`.
    ///
    /// The accuracy tests compare every other version with this one. It is not meant for production use.
    ///
    /// @param x A uniform sample, read as u = (x + ½) / 2³².
    /// @return Wichura's PPND16 approximation (AS 241), whose relative error is about 10⁻¹⁶.
    static float reference(std::uint32_t x) { return static_cast<float>(wichura16(x)); }

private:
    /// Acklam's approximation changes from the middle formula to the tail one here.
    static constexpr double breakpoint = 0.02425;

    /// The whole steps between u and the nearer end of [0, 1]: x below the median, ~x above it.
    static std::uint32_t tail_steps(std::int32_t s, std::uint32_t x) { return s < 0 ? x : ~x; }

    /// Φ⁻¹(½ + q) for |q| ≤ ½ − breakpoint.
    static double acklam_centre(double q)
    {
        const double r = q * q;
        const double num = ((((-3.969683028665376e+01 * r + 2.209460984245205e+02) * r - 2.759285104469687e+02) * r +
                              1.383577518672690e+02) * r - 3.066479806614716e+01) * r + 2.506628277459239e+00;
        const double den = ((((-5.447609879822406e+01 * r + 1.615858368580409e+02) * r - 1.556989798598866e+02) * r +
                              6.680131188771972e+01) * r - 1.328068155288572e+01) * r + 1.0;
        return q * num / den;
    }

    /// Φ⁻¹(p) for the lower tail, p < breakpoint. The result is negative.
    static double acklam_tail(double p)
    {
        const double q = std::sqrt(-2.0 * std::log(p));
        const double num = ((((-7.784894002430293e-03 * q - 3.223964580411365e-01) * q - 2.400758277161838e+00) * q -
                              2.549732539343734e+00) * q + 4.374664141464968e+00) * q + 2.938163982698783e+00;
        const double den = (((7.784695709041462e-03 * q + 3.224671290700398e-01) * q + 2.445134137142996e+00) * q +
                             3.754408661907416e+00) * q + 1.0;
        return num / den;
    }

    static double wichura16(std::uint32_t x)
    {
        const auto s = static_cast<std::int32_t>(x ^ 0x8000'0000u);
        const double q = (static_cast<double>(s) + 0.5) * 0x1p-32;
        if (std::abs(q) <= 0.425)
        {
            const double r = 0.180625 - q * q;
            const double num = (((((((2.5090809287301226727e+3 * r + 3.3430575583588128105e+4) * r + 6.7265770927008700853e+4) * r + 4.5921953931549871457e+4)
                               * r + 1.3731693765509461125e+4) * r + 1.9715909503065514427e+3) * r + 1.3314166789178437745e+2) * r + 3.3871328727963666080e+0);
            const double den = (((((((5.2264952788528545610e+3 * r + 2.8729085735721942674e+4) * r + 3.9307895800092710610e+4) * r + 2.1213794301586595867e+4)
                               * r + 5.3941960214247511077e+3) * r + 6.8718700749205790830e+2) * r + 4.2313330701600911252e+1) * r + 1.0);
            return q * num / den;
        }
        double r = std::sqrt(-std::log((static_cast<double>(tail_steps(s, x)) + 0.5) * 0x1p-32));
        double num, den;
        if (r <= 5.0)
        {
            r -= 1.6;
            num = (((((((7.74545014278341407640e-4 * r + 2.27238449892691845833e-2) * r + 2.41780725177450611770e-1) * r + 1.27045825245236838258e+0)
                  * r + 3.64784832476320460504e+0) * r + 5.76949722146069140550e+0) * r + 4.63033784615654529590e+0) * r + 1.42343711074968357734e+0);
            den = (((((((1.05075007164441684324e-9 * r + 5.47593808499534494600e-4) * r + 1.51986665636164571966e-2) * r + 1.48103976427480074590e-1)
                  * r + 6.89767334985100004550e-1) * r + 1.67638483018380384940e+0) * r + 2.05319162663775882187e+0) * r + 1.0);
        }
        else
        {
            r -= 5.0;
            num = (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + 1.24266094738807843860e-3) * r + 2.65321895265761230930e-2)
                  * r + 2.96560571828504891230e-1) * r + 1.78482653991729133580e+0) * r + 5.46378491116411436990e+0) * r + 6.65790464350110377720e+0);
            den = (((((((2.04426310338993978564e-15 * r + 1.42151175831644588870e-7) * r + 1.84631831751005468180e-5) * r + 7.86869131145613259100e-4)
                  * r + 1.48753612908506148525e-2) * r + 1.36929880922735805310e-1) * r + 5.99832206555887937690e-1) * r + 1.0);
        }
        return std::copysign(num / den, q);
    }
};

} // namespace mmj::numerics::distribution
