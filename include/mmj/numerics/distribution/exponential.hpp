// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// distribution/exponential.hpp
/// @file
/// @brief Exponential variates by inversion: x = −ln(1 − u).
#pragma once

#include <cmath>
#include <cstdint>

#include "../conversion/round_cast.hpp"
#include "../conversion/fixed_point.hpp"

namespace mmj::numerics::distribution {

/// @brief An exponential variate with rate 1, by inverting its distribution function, −ln(1 − u).
///
/// Divide the result by λ for rate λ. Forming 1 − u in `float` loses the small values of 1 − u
/// that make the tail, so the standard version stops at about 16.64. The `accurate` version forms
/// ū = 1 − u exactly in integers and reaches −ln 2⁻³² ≈ 22.18.
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
///
/// @see [Accuracy and timing results](results.html#Exponential)
class Exponential
{
public:
    /// @brief −ln(1 − u) in `float`, with u rounded down so that 1 − u is never 0.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return A value in [0, about 16.64].
    ///
    /// Small outputs lose resolution (u → 0) and the tail stops early (u → 1). Measured maximum error about 1.7 × 10⁷ ulp.
    static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, FixedRange::Unit, RoundDirection::Down>(x);
        return -std::log(1.0f - u);
    }

    /// @brief −ln ū, with ū = 1 − u exact in integers and its rounding to `float` corrected.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return A value in [0, about 22.18].
    ///
    /// Full resolution at both ends, without `double` or a branch. In the tail (u → 1), ū is small and
    /// `float` holds it precisely. Near u → 0, ū is close to 1, and rounding it to a `float` t loses most
    /// of u. But both are integers in units of 2⁻³², so the amount lost, t − ū, is known exactly, and
    /// the logarithm can be corrected for it:
    ///
    ///     ln ū = ln t + ln(ū / t) = ln t + ln(1 − d) ≈ ln t − d,   where d = (t − ū) / t
    ///
    /// d is at most 2⁻²⁴, so the approximation leaves out only about d² / 2 ≤ 2⁻⁴⁹. For the smallest u, t is
    /// exactly 1, ln t is 0, and d is u itself.
    ///
    /// The function body keeps the alternative as a comment: a split at the median, with `log1p` on
    /// one side and `log` on the other. Its branch depends on the input's top bit, so for input in random
    /// order it is mispredicted half the time, which made it slower than `reference`.
    ///
    /// Measured over all 2³² inputs: maximum error under 2 ulp against `reference`. The recommended version.
    static float accurate(uint32_t x)
    {
        // Alternative: split at the median. Simpler, but slower than `reference` (see above).
        //
        //   const float s = fixed_point_cast<float, FixedRange::Split, RoundDirection::Nearest>(x);
        //   return s >= 0.0f ? -std::log1p(-s) : -std::log(-s);   // s is u, or -u_bar from the median

        const int64_t u_bar = (int64_t(1) << 32) - x;          // exact, in units of 2^-32
        const float t = float(u_bar);                          // rounded
        const float d = float(int64_t(t) - u_bar) / t;         // the rounding error, relative to t
        return d - std::log(t * 0x1p-32f);
    }

    /// @brief The exponential variate −ln(1 − u), by the recommended version. Call this one by default.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return A value in [0, about 22.18].
    ///
    /// This is always the recommended function in the current release of the library. At present it
    /// forwards to `accurate`.
    static float transform(uint32_t x)
    {
        return accurate(x);
    }

    /// @brief The same formula in `double`, rounded once to `float`.
    ///
    /// The accuracy tests compare every other version with this one. It is not meant for production use.
    ///
    /// @param x A uniform sample, read as u = x / 2³² in [0, 1).
    /// @return The formula evaluated in `double`, rounded to `float`.
    static float reference(uint32_t x)
    {
        auto u = fixed_point_cast<double, FixedRange::Unit, RoundDirection::Nearest>(x);
        return static_cast<float>(-std::log(1.0 - u));
    }
};

} // namespace mmj::numerics::distribution
