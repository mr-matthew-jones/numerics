// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// distribution/normal.hpp
/// @file
/// @brief Scale factors for the Marsaglia polar method for normal variates.
#pragma once

#include "../conversion/round_cast.hpp"
#include "../conversion/fixed_point.hpp"

namespace mmj::numerics::distribution {

/// @brief The Marsaglia–Bray polar method scale factor √(−2 ln s / s).
///
/// A point p of the unit disc with squared radius s = u, times this factor, gives two independent
/// standard normal variates. The caller supplies the disc point. The centre of the disc maps to
/// infinity and the rim to the mode, so precision near the mode needs ln s for s → 1.
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
///
/// @see [Accuracy and timing results](results.html#NormalPolar)
class NormalPolar
{
public:
    /// @brief √(−2 ln u / u), with u rounded to `float` and the logarithm in `double`.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return The scale factor; it grows without limit as u → 0.
    ///
    /// Loses precision near the mode (u → 1). The accuracy test covers only u ≥ 15/16, where its maximum error is about 1.7 × 10⁷ ulp.
    static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, FixedRange::Unit, RoundDirection::Nearest>(x);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u) / u));
    }

    /// @brief Split representation s: ln s for s ≥ 0, log1p(s) for s < 0.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return The scale factor; it grows without limit as u → 0.
    ///
    /// Measured over every input except x = 0: maximum error under 3 ulp against `reference`. The recommended version.
    static float accurate(uint32_t x)
    {
        auto s = fixed_point_cast<float, FixedRange::Split, RoundDirection::Nearest>(x);
        if (s >= 0.0)
            return static_cast<float>(std::sqrt(-2.0 * std::log(s) / s));

        float u = static_cast<float>(s + 1.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log1p(s) / u));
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
        return static_cast<float>(std::sqrt(-2.0 * std::log(u) / u));
    }
};

/// @brief A reversed polar method scale factor √(−2 ln(1 − s) / s).
///
/// Since 1 − s is also uniform the output is still normal, but the origin stays at the origin and
/// the rim maps to infinity. Low-discrepancy or blue-noise structure in the disc therefore carries
/// over to most of the distribution, especially near the mode.
/// See https://observablehq.com/d/477023cce85ca3ee for background.
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
///
/// @see [Accuracy and timing results](results.html#NormalPolarModified)
class NormalPolarModified
{
public:
    /// @brief √(−2 ln(1 − u) / u), with u and 1 − u in `float` and the logarithm in `double`.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return The scale factor, at least √2.
    ///
    /// Loses precision near the mode (u → 0) and cuts off the tail (u → 1). The accuracy test covers only u < ½, where its maximum error is about 1.2 × 10⁷ ulp.
    static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, FixedRange::Unit, RoundDirection::Nearest>(x);
        return static_cast<float>(std::sqrt(-2.0 * std::log(1.0f - u) / u));
    }

    /// @brief Split representation s: log1p(−s) for s ≥ 0, ln(−s) for s < 0.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return The scale factor, at least √2.
    ///
    /// Measured over every input except x = 0: maximum error under 2 ulp against `reference`. The recommended version.
    static float accurate(uint32_t x)
    {
        auto s = fixed_point_cast<float, FixedRange::Split, RoundDirection::Nearest>(x);
        if (s >= 0.0)
            return static_cast<float>(std::sqrt(-2.0 * std::log1p(-s) / s));

        float u = static_cast<float>(s + 1.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log(-s) / u));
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
        return static_cast<float>(std::sqrt(-2.0 * std::log(1.0 - u) / u));
    }
};

} // namespace mmj::numerics::distribution
