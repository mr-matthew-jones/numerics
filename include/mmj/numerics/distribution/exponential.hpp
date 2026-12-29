// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// distribution/exponential.hpp
/// @file
/// @brief Exponential variates by inversion: x = −ln(1 − u).
#pragma once

#include <cmath>
#include <cstdint>

#include "../detail/host_device.hpp"
#include "../conversion/round_cast.hpp"
#include "../conversion/fixed_point.hpp"
#include "detail/conversion.hpp"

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
    MMJ_NUMERICS_HD static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, FixedRange::Unit, RoundDirection::Down>(x);
        return -std::log(1.0f - u);
    }

    /// @brief −ln ū, with ū = 1 − u exact in integers and its rounding to `float` corrected.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return A value in [0, about 22.18].
    ///
    /// Full resolution at both ends, without `double` or a branch. The difficulty is u → 0. There ū is
    /// close to 1, where neighbouring `float` values are 2⁻²⁴ apart, so rounding ū to a `float` t loses most
    /// of u. The trick is that the amount lost can be measured exactly, and paid back after the logarithm.
    ///
    /// 1. **Measure the loss.** ū and t are both whole numbers of steps of 2⁻³², so t − ū is an exact
    ///    integer subtraction. It is at most 128 steps. Relative to t, the loss is
    ///
    ///        d = (t − ū) / t,   which rearranges to   ū = t · (1 − d)   exactly
    ///
    /// 2. **Take the logarithm.** It turns the product into a sum, so the loss becomes a separate term:
    ///
    ///        −ln ū = −ln t − ln(1 − d)
    ///
    /// 3. **Expand the small term.** −ln(1 − d) = d + d²/2 + d³/3 + …, and |d| ≤ 2⁻²⁴, so d alone is enough:
    ///
    ///        −ln ū ≈ d − ln t
    ///
    ///    What is dropped, about d²/2, is at most 2⁻⁴⁹, and never more than ¼ ulp of the result.
    ///
    /// For example, at x = 1000, where u = 2.3283064 × 10⁻⁷:
    ///
    /// | Quantity | Value |
    /// |---|---|
    /// | ū, in steps | 4294966296 |
    /// | t, in steps | 4294966272, so t − ū = −24 |
    /// | −ln t | 2.3841861 × 10⁻⁷, 2.4% too large |
    /// | d | −0.0558794 × 10⁻⁷ |
    /// | d − ln t | 2.3283067 × 10⁻⁷, which is −ln ū |
    ///
    /// The same operations cover the whole range, so no branch is needed. In the tail, ū ≤ 2⁻⁸ fits in the
    /// 24 bits of a `float`, so d is 0. For x ≤ 128, t rounds to 1, its logarithm is 0, and d is the whole
    /// result.
    ///
    /// **Reference.** The `log1p` of Sun's fdlibm corrects the rounding of 1 + y in the same way: with
    /// w = 1 + y rounded and c = (1 + y) − w, it uses log(1 + y) ≈ log(w) + c / w. See the comment in
    /// [its source](https://www.netlib.org/fdlibm/s_log1p.c). Here y = −u, w = t and d = −c / w, and c comes
    /// from an integer subtraction. NormalPolarScaleClassical::scale(float, float) uses a different correction,
    /// which multiplies the logarithm. The guide, `docs/distributions.md`, derives the bounds above and
    /// compares the two.
    ///
    /// The function body keeps the alternative as a comment: a split at the median, with `log1p` on
    /// one side and `log` on the other. Its branch depends on the input's top bit, so for input in random
    /// order it is mispredicted half the time, which made it slower than `reference`.
    ///
    /// Measured over all 2³² inputs: maximum error under 2 ulp against `reference`. The recommended version.
    MMJ_NUMERICS_HD static float accurate(uint32_t x)
    {
        // Alternative: split at the median. Simpler, but slower than `reference` (see above).
        //
        //   const float s = fixed_point_cast<float, FixedRange::Split, RoundDirection::Nearest>(x);
        //   return s >= 0.0f ? -std::log1p(-s) : -std::log(-s);   // s is u, or -u_bar from the median

        const float t = detail::complement_to_float<detail::for_log>(x);         // 2^32 - x, rounded
        const float d = detail::complement_rounding<detail::for_log>(x, t) / t;  // the exact loss, relative to t
        return d - std::log(t * 0x1p-32f);                                          // -ln(t) - ln(1 - d)
    }

    /// @brief The exponential variate −ln(1 − u), by the recommended version. Call this one by default.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return A value in [0, about 22.18].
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
    /// @param x A uniform sample, read as u = x / 2³² in [0, 1).
    /// @return The formula evaluated in `double`, rounded to `float`.
    MMJ_NUMERICS_HD static float reference(uint32_t x)
    {
        auto u = fixed_point_cast<double, FixedRange::Unit, RoundDirection::Nearest>(x);
        return static_cast<float>(-std::log(1.0 - u));
    }
};

} // namespace mmj::numerics::distribution
