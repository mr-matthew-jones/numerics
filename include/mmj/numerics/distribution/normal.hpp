// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// distribution/normal.hpp
/// @file
/// @brief Scale factors for the Marsaglia polar method for normal variates.
///
/// Each class has the usual versions for a 32-bit input, and `scale`, the formula itself, for code
/// that has the squared radius to higher precision. `scale` has a `double` overload and a `float`
/// one that uses no `double`. `sampling::NormalPair` uses `scale`.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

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
/// @see [Accuracy and timing results](results.html#NormalPolarClassical)
class NormalPolarClassical
{
public:
    /// @brief √(−2 ln s / s) in `double`: Marsaglia's formula as published.
    ///
    /// @param s The squared radius of the disc point, in (0, 1).
    /// @return The scale factor. It grows without limit as s → 0 and is infinite at 0.
    ///
    /// Accurate to a few `double` ulp for the s it is given. Near the rim, ln s is close to 0, so
    /// any rounding already in s is magnified by about 1 / (1 − s).
    static double scale(double s) { return std::sqrt(-2.0 * std::log(s) / s); }

    /// @brief √(−2 ln s / s) entirely in `float`, from both tails: s and its complement c = 1 − s.
    ///
    /// @param s The squared radius of the disc point, in (0, 1], rounded once from its exact value.
    /// @param c One minus the squared radius, in (0, 1], also rounded once from its exact value. Do
    ///        not compute it as `1.0f - s`, which has already lost the digits that matter near the rim.
    /// @return The scale factor. It grows without limit as s → 0 and is infinite at 0.
    ///
    /// Near the rim, a `float` s has lost most of 1 − s, and with it ln s. So this evaluates
    /// ln s as c · (ln t / (1 − t)), where t is s rounded to `float`. The ratio in brackets hardly
    /// changes with t near 1, so the rounding of t does no harm there, and c supplies the small
    /// factor to full precision. Far from the rim, 1 − t and c agree and cancel. One `log` covers
    /// both tails, with no `log1p` or branch.
    ///
    /// t is limited to the largest `float` below 1, because the ratio would be 0/0 at 1.
    static float scale(float s, float c)
    {
        const float t = std::min(s, 1.0f - 0x1p-24f);
        return std::sqrt(-2.0f * std::log(t) * c / ((1.0f - t) * s));
    }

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
        return static_cast<float>(scale(u));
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
    /// @brief √(−2 ln(1 − s) / s) in `double`, from the complement c = 1 − s: √(−2 ln c / (1 − c)).
    ///
    /// @param c One minus the squared radius of the disc point, in (0, 1]. Form it exactly and round
    ///        it once, so that the tail, c → 0, keeps its precision.
    /// @return The scale factor, at least √2.
    ///
    /// Near the centre, rounding c to `double` loses most of s. But ln c and 1 − c use the same
    /// rounded c, and their ratio hardly changes with c there, so the ratio stays accurate where
    /// ln c / s would not. No `log1p` or branch is needed.
    ///
    /// At c = 1 the ratio would be 0/0. So c is limited to the largest `double` below 1, which gives
    /// the limit, √2.
    static double scale(double c)
    {
        c = std::min(c, 1.0 - 0x1p-53);
        return std::sqrt(-2.0 * std::log(c) / (1.0 - c));
    }

    /// @brief The same formula entirely in `float`, √(−2 ln c / (1 − c)).
    ///
    /// @param c One minus the squared radius of the disc point, in (0, 1], rounded once from its exact
    ///        value.
    /// @return The scale factor, at least √2.
    ///
    /// The `double` overload's reasoning holds in `float` too: ln c and 1 − c use the same rounded c,
    /// so the squared radius itself is not needed, even near the centre. c is limited to the largest
    /// `float` below 1, which gives the limit, √2.
    static float scale(float c)
    {
        c = std::min(c, 1.0f - 0x1p-24f);
        return std::sqrt(-2.0f * std::log(c) / (1.0f - c));
    }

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
