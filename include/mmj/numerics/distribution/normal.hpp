// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// distribution/normal.hpp
/// @file
/// @brief Scale factors for the Marsaglia polar method for normal variates.
///
/// Notation, the same in both classes:
///
/// - u = r² is the squared radius of the disc point: 0 at the centre and 1 at the rim.
/// - ū = 1 − u is its complement, `u_bar` in code: 1 at the centre and 0 at the rim.
///
/// What each function takes:
///
/// | Function | `NormalPolarClassical` | `NormalPolarModified` |
/// |---|---|---|
/// | `standard`, `accurate`, `reference` | u, as a 32-bit integer | u, as a 32-bit integer |
/// | in `double` | `scale(u)` | `scale_from_complement(u_bar)` |
/// | in `float` only | `scale(u, u_bar)` | `scale_from_complement(u_bar)` |
///
/// So the 32-bit input is always u, never ū, and a function that takes ū alone says so in its name.
/// The `scale` functions are the formula itself, for code that has the squared radius to higher
/// precision, such as `sampling::NormalPair`.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "../conversion/round_cast.hpp"
#include "../conversion/fixed_point.hpp"

namespace mmj::numerics::distribution {

/// @brief The Marsaglia–Bray polar method scale factor √(−2 ln u / u), where u = r².
///
/// A point p of the unit disc with squared radius u, times this factor, gives two independent
/// standard normal variates. The caller supplies the disc point. The centre of the disc maps to
/// infinity and the rim to the mode, so precision near the mode needs ln u for u → 1.
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
///
/// @see [Accuracy and timing results](results.html#NormalPolarClassical)
class NormalPolarClassical
{
public:
    /// @brief √(−2 ln u / u) in `double`: Marsaglia's formula as published.
    ///
    /// @param u The squared radius r² of the disc point, in (0, 1).
    /// @return The scale factor. It grows without limit as u → 0 and is infinite at 0.
    ///
    /// Accurate to a few `double` ulp for the u it is given. Near the rim, ln u is close to 0, so
    /// any rounding already in u is magnified by about 1 / (1 − u).
    static double scale(double u) { return std::sqrt(-2.0 * std::log(u) / u); }

    /// @brief √(−2 ln u / u) entirely in `float`, from both u and its complement ū = 1 − u.
    ///
    /// @param u The squared radius r² of the disc point, in (0, 1], rounded once from its exact value.
    /// @param u_bar The complement ū = 1 − r², in (0, 1], also rounded once from its exact value. Do
    ///        not compute it as `1.0f - u`, which has already lost the digits that matter near the rim.
    /// @return The scale factor. It grows without limit as u → 0 and is infinite at 0.
    ///
    /// Near the rim, a `float` u has lost most of 1 − u, and with it ln u. So this evaluates
    /// ln u as ū · (ln t / (1 − t)), where t is u rounded to `float`. The ratio in brackets hardly
    /// changes with t near 1, so the rounding of t does no harm there, and ū supplies the small
    /// factor to full precision. Far from the rim, 1 − t and ū agree and cancel. One `log` covers
    /// both tails, with no `log1p` or branch.
    ///
    /// t is limited to the largest `float` below 1, because the ratio would be 0/0 at 1.
    static float scale(float u, float u_bar)
    {
        const float t = std::min(u, 1.0f - 0x1p-24f);
        return std::sqrt(-2.0f * std::log(t) * u_bar / ((1.0f - t) * u));
    }

    /// @brief √(−2 ln u / u), with u rounded to `float` and the logarithm in `double`.
    ///
    /// @param x The squared radius u = r² as a 0.32 fixed-point value, u = x / 2³² in [0, 1).
    /// @return The scale factor; it grows without limit as u → 0.
    ///
    /// Loses precision near the mode (u → 1). The accuracy test covers only u ≥ 15/16, where its maximum error is about 1.7 × 10⁷ ulp.
    static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, FixedRange::Unit, RoundDirection::Nearest>(x);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u) / u));
    }

    /// @brief √(−2 ln u / u), with ln u taken from whichever of u and ū is small.
    ///
    /// ln u for u < ½, and log1p(−ū) for u ≥ ½. The split representation of x holds u in the first
    /// case and −ū in the second, so the small one of the two is always precise in `float`.
    ///
    /// @param x The squared radius u = r² as a 0.32 fixed-point value, u = x / 2³² in [0, 1).
    /// @return The scale factor; it grows without limit as u → 0.
    ///
    /// Measured over every input except x = 0: maximum error under 3 ulp against `reference`. The recommended version.
    static float accurate(uint32_t x)
    {
        const float split = fixed_point_cast<float, FixedRange::Split, RoundDirection::Nearest>(x);
        if (split >= 0.0f)
        {
            const float u = split;
            return static_cast<float>(std::sqrt(-2.0 * std::log(u) / u));
        }
        const float u_bar = -split;
        const float u = static_cast<float>(1.0 - u_bar);
        return static_cast<float>(std::sqrt(-2.0 * std::log1p(-u_bar) / u));
    }

    /// @brief The same formula in `double`, rounded once to `float`.
    ///
    /// The accuracy tests compare every other version with this one. It is slower and is not meant for production use.
    ///
    /// @param x The squared radius u = r² as a 0.32 fixed-point value, u = x / 2³² in [0, 1).
    /// @return The formula evaluated in `double`, rounded to `float`.
    static float reference(uint32_t x)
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
    /// @brief √(−2 ln ū / u) in `double`, from the complement ū = 1 − r² alone: √(−2 ln ū / (1 − ū)).
    ///
    /// @param u_bar The complement ū = 1 − r² of the squared radius, in (0, 1], not r² itself. Form it
    ///        exactly and round it once, so that the tail, ū → 0, keeps its precision.
    /// @return The scale factor, at least √2.
    ///
    /// Near the centre, rounding ū to `double` loses most of u. But ln ū and 1 − ū use the same
    /// rounded ū, and their ratio hardly changes with ū there, so the ratio stays accurate where
    /// ln ū / u would not. No `log1p` or branch is needed.
    ///
    /// At ū = 1 the ratio would be 0/0. So ū is limited to the largest `double` below 1, which gives
    /// the limit, √2.
    static double scale_from_complement(double u_bar)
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
    /// The `double` overload's reasoning holds in `float` too: ln ū and 1 − ū use the same rounded ū,
    /// so u itself is not needed, even near the centre. ū is limited to the largest `float` below 1,
    /// which gives the limit, √2.
    static float scale_from_complement(float u_bar)
    {
        u_bar = std::min(u_bar, 1.0f - 0x1p-24f);
        return std::sqrt(-2.0f * std::log(u_bar) / (1.0f - u_bar));
    }

    /// @brief √(−2 ln ū / u), with u and ū = 1 − u in `float` and the logarithm in `double`.
    ///
    /// @param x The squared radius u = r² as a 0.32 fixed-point value, u = x / 2³² in [0, 1).
    /// @return The scale factor, at least √2.
    ///
    /// Loses precision near the mode (u → 0) and cuts off the tail (u → 1). The accuracy test covers only u < ½, where its maximum error is about 1.2 × 10⁷ ulp.
    static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, FixedRange::Unit, RoundDirection::Nearest>(x);
        return static_cast<float>(std::sqrt(-2.0 * std::log(1.0f - u) / u));
    }

    /// @brief √(−2 ln ū / u), with ln ū taken from whichever of u and ū is small.
    ///
    /// log1p(−u) for u < ½, and ln ū for u ≥ ½. The input is still u, not ū. The split representation
    /// of x holds u in the first case and −ū in the second, so the small one of the two is always
    /// precise in `float`.
    ///
    /// @param x The squared radius u = r² as a 0.32 fixed-point value, u = x / 2³² in [0, 1).
    /// @return The scale factor, at least √2.
    ///
    /// Measured over every input except x = 0: maximum error under 2 ulp against `reference`. The recommended version.
    static float accurate(uint32_t x)
    {
        const float split = fixed_point_cast<float, FixedRange::Split, RoundDirection::Nearest>(x);
        if (split >= 0.0f)
        {
            const float u = split;
            return static_cast<float>(std::sqrt(-2.0 * std::log1p(-u) / u));
        }
        const float u_bar = -split;
        const float u = static_cast<float>(1.0 - u_bar);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u_bar) / u));
    }

    /// @brief The same formula in `double`, rounded once to `float`.
    ///
    /// The accuracy tests compare every other version with this one. It is slower and is not meant for production use.
    ///
    /// @param x The squared radius u = r² as a 0.32 fixed-point value, u = x / 2³² in [0, 1).
    /// @return The formula evaluated in `double`, rounded to `float`.
    static float reference(uint32_t x)
    {
        auto u = fixed_point_cast<double, FixedRange::Unit, RoundDirection::Nearest>(x);
        return static_cast<float>(std::sqrt(-2.0 * std::log(1.0 - u) / u));
    }
};

} // namespace mmj::numerics::distribution
