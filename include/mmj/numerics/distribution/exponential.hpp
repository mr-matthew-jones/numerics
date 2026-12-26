// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// distribution/exponential.hpp
/// @file
/// @brief Exponential variates by inversion: x = −ln(1 − u).
#pragma once

#include "../conversion/round_cast.hpp"
#include "../conversion/fixed_point.hpp"

namespace mmj::numerics::distribution {

/// @brief An exponential variate with rate 1, by inverting its distribution function, −ln(1 − u).
///
/// Divide the result by λ for rate λ. Forming 1 − u in `float` loses the small values of 1 − u
/// that make the tail, so the standard version stops at about 16.64. The `accurate` version reads
/// the input in the split representation and reaches −ln 2⁻³² ≈ 22.18.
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

    /// @brief Split representation s: −log1p(−s) for s ≥ 0, −ln(−s) for s < 0.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return A value in [0, about 22.18].
    ///
    /// Full resolution at both ends; the half is picked by the input's top bit, not by an extra random bit. Measured over all 2³² inputs: maximum error under 3 ulp against `reference`. The recommended version.
    static float accurate(uint32_t x)
    {
        auto s = fixed_point_cast<float, FixedRange::Split, RoundDirection::Nearest>(x);
        if (s >= 0.0)
            return -std::log1p(-s);
        else
            return -std::log(-s);
    }

    /// @brief The exponential variate −ln(1 − u), by the recommended version. Call this one by default.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return A value in [0, about 22.18].
    ///
    /// Forwards to `accurate`. If a better version is added, this function may forward to that instead, so
    /// results can change between releases. To keep one fixed method, call it by name.
    static float transform(uint32_t x)
    {
        return accurate(x);
    }

    /// @brief The same formula in `double`, rounded once to `float`.
    ///
    /// The accuracy tests compare every other version with this one. It is slower and is not meant for production use.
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
