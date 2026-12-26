// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// distribution/uniform_hemisphere.hpp
/// @file
/// @brief Uniform hemisphere sampling: sin θ = √(1 − u²) for z = u.
#pragma once

#include "../conversion/round_cast.hpp"
#include "../conversion/fixed_point.hpp"

namespace mmj::numerics::distribution {

/// @brief The distance from the axis, sin θ = √(1 − u²), for a uniform direction on the hemisphere.
///
/// With z = cos θ = u uniform, the direction is uniform on the hemisphere; use the sample itself for z.
/// Forming 1 − u² in `float` loses precision near u → 1, the rim of the base. The `accurate`
/// version computes it exactly in 64-bit integers.
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
///
/// @see [Accuracy and timing results](results.html#UniformHemisphere)
class UniformHemisphere
{
public:
    /// @brief √(1 − u²) in `float`.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return sin θ in [0, 1].
    ///
    /// Loses precision near the rim (u → 1). Measured maximum error about 1.7 × 10⁷ ulp.
    static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, FixedRange::Unit, RoundDirection::Nearest>(x);
        return std::sqrt(1.0f - u * u);
    }

    /// @brief v = `~x` as fixed point, √(v (2 − v)).
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return sin θ in [0, 1), one input grid step from √(1 − u²).
    ///
    /// Keeps resolution near u → 1. Measured maximum error about 2.5 × 10⁶ ulp.
    static float improved(uint32_t x)
    {
        uint32_t xc = ~x;
        auto uc = fixed_point_cast<float, FixedRange::Unit, RoundDirection::Nearest>(xc);
        return static_cast<float>(std::sqrt(uc * (2.0 - uc)));
    }

    /// @brief √((2⁶⁴ − 1 − x²) · 2⁻⁶⁴), with the product exact in 64-bit integers.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return sin θ in (0, 1].
    ///
    /// Measured over all 2³² inputs: maximum error under 2 ulp against `reference`. The recommended version.
    static float accurate(uint32_t x)
    {
        auto u = uint64_t(x);
        auto p = UINT64_MAX - u * u;

        auto f = float(p) * 0x1p-64;

        float t = static_cast<float>(std::sqrt(f));
        return t;
    }

    /// @brief sin θ = √(1 − u²), by the recommended version. Call this one by default.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return sin θ in (0, 1].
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
        auto u = fixed_point_cast<double>(x);
        return static_cast<float>(std::sqrt(1.0 - u * u));
    }
};

/// @brief √(1 − u²) for a `float` input u.
///
/// The `accurate` version factors 1 − u² as (1 + u)(1 − u), where 1 − u is exact for u ≥ ½.
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
///
/// @see [Accuracy and timing results](results.html#UniformHemisphereFloat)
class UniformHemisphereFloat
{
public:
    /// @brief √(1 − u²) in `float`.
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return √(1 − u²) in [0, 1].
    ///
    /// Measured over every float in (0, 1]: maximum error 512 ulp, near u → 1.
    static float standard(float u)
    {
        return std::sqrt(1.0f - u * u);
    }

    /// @brief √((1 + u)(1 − u)).
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return √(1 − u²) in [0, 1].
    ///
    /// Measured over every float in (0, 1]: maximum error under 2 ulp against `reference`. The recommended version.
    static float accurate(float u)
    {
        return std::sqrt((1.0f + u) * (1.0f - u));
    }

    /// @brief √(1 − u²), by the recommended version. Call this one by default.
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return √(1 − u²) in [0, 1].
    ///
    /// Forwards to `accurate`. If a better version is added, this function may forward to that instead, so
    /// results can change between releases. To keep one fixed method, call it by name.
    static float transform(float u)
    {
        return accurate(u);
    }

    /// @brief The same formula in `double`, rounded once to `float`.
    ///
    /// The accuracy tests compare every other version with this one. It is slower and is not meant for production use.
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return The formula evaluated in `double`, rounded to `float`.
    static float reference(float u)
    {
        double ud = u;
        return static_cast<float>(std::sqrt(1.0 - ud * ud));
    }
};

/// @brief √(u (2 − u)) = √(1 − (1 − u)²) for a `float` input u, the hemisphere with z = 1 − u.
///
/// The `accurate` version uses the factored form directly and never forms 1 − u.
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
///
/// @see [Accuracy and timing results](results.html#UniformHemisphereReverseFloat)
class UniformHemisphereReverseFloat
{
public:
    /// @brief √(1 − (1 − u)²) in `float`.
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return √(u (2 − u)) in [0, 1].
    ///
    /// Forming 1 − u in `float` loses small u entirely. Measured over every float in (0, 1]: maximum error about 1.7 × 10⁷ ulp, exact for only 2% of inputs.
    static float standard(float u)
    {
        float uc = 1.0f - u;
        return std::sqrt(1.0f - uc * uc);
    }

    /// @brief √(u (2 − u)).
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return √(u (2 − u)) in [0, 1].
    ///
    /// Measured over every float in (0, 1]: maximum error under 2 ulp against `reference`. The recommended version.
    static float accurate(float u)
    {
        return std::sqrt(u * (2.0f - u));
    }

    /// @brief √(u (2 − u)), by the recommended version. Call this one by default.
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return √(u (2 − u)) in [0, 1].
    ///
    /// Forwards to `accurate`. If a better version is added, this function may forward to that instead, so
    /// results can change between releases. To keep one fixed method, call it by name.
    static float transform(float u)
    {
        return accurate(u);
    }

    /// @brief The same formula in `double`, rounded once to `float`.
    ///
    /// The accuracy tests compare every other version with this one. It is slower and is not meant for production use.
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return The formula evaluated in `double`, rounded to `float`.
    static float reference(float u)
    {
        double ud = u;
        return static_cast<float>(std::sqrt(ud * (2.0 - ud)));
    }
};

} // namespace mmj::numerics::distribution
