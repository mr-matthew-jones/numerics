// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// distribution/uniform_hemisphere.hpp
/// @file
/// @brief Uniform hemisphere sampling: sin θ = √(1 − u²) for z = u.
#pragma once

#include "../detail/host_device.hpp"
#include "../conversion/round_cast.hpp"
#include "../conversion/fixed_point.hpp"

namespace mmj::numerics::distribution {

/// @brief The distance from the axis, sin θ = √(1 − u²), for a uniform direction on the hemisphere.
///
/// With z = cos θ = u uniform, the direction is uniform on the hemisphere; use the sample itself for z.
/// Forming 1 − u² in `float` loses precision near u → 1, the pole, where the direction meets the
/// axis. The `accurate` version computes it exactly in 64-bit integers.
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
    /// Loses precision near the pole (u → 1), where sin θ → 0. There 1 − u² is a small difference of
    /// numbers close to 1, so it carries an absolute error of about 2⁻²⁴, and the square root turns
    /// that into about 2⁻¹² in sin θ: half of the 24 bits are lost.
    ///
    /// This leaves a gap around the axis. The last 128 inputs return exactly 0, and the smallest
    /// non-zero result is 2⁻¹¹·⁵ ≈ 3.5 × 10⁻⁴. So a direction is either exactly on the axis or at least
    /// about 2⁻¹¹·⁵ radians from it. The 32-bit input itself allows 2⁻¹⁵·⁵, which `accurate` reaches.
    ///
    /// Measured over all 2³² inputs: maximum absolute error 2⁻¹² ≈ 2.4 × 10⁻⁴, maximum error about
    /// 1.7 × 10⁷ ulp.
    MMJ_NUMERICS_HD static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, FixedRange::Unit, RoundDirection::Nearest>(x);
        return std::sqrt(1.0f - u * u);
    }

    /// @brief v = `~x` as fixed point, √(v (2 − v)).
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return sin θ in [0, 1), one input grid step from √(1 − u²).
    ///
    /// Keeps resolution near u → 1. Measured maximum error about 1.2 × 10⁷ ulp, from the grid offset at the last input.
    MMJ_NUMERICS_HD static float improved(uint32_t x)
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
    MMJ_NUMERICS_HD static float accurate(uint32_t x)
    {
        auto u = uint64_t(x);
        auto p = UINT64_MAX - u * u;

        // Halved to fit a signed integer: converting a uint64_t to float can branch on its top bit,
        // which is unpredictable here. The dropped bit is far below the precision of float.
        auto f = float(int64_t(p >> 1)) * 0x1p-63f;
        return std::sqrt(f);
    }

    /// @brief sin θ = √(1 − u²), by the recommended version. Call this one by default.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return sin θ in (0, 1].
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
        auto u = fixed_point_cast<double>(x);
        return static_cast<float>(std::sqrt(1.0 - u * u));
    }
};

/// @brief √(1 − u²) for a `float` input u. The F is for the input: every class returns `float`.
///
/// The `accurate` version uses the difference of two squares, 1 − u² = (1 + u)(1 − u). The two sides
/// are equal algebraically, and the factored side is used only for its precision in floating point.
/// The identity is elementary, but references often give only the 1 − u² form for this function.
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
///
/// @see [Accuracy and timing results](results.html#UniformHemisphereF)
class UniformHemisphereF
{
public:
    /// @brief √(1 − u²) in `float`.
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return √(1 − u²) in [0, 1].
    ///
    /// Measured over x / 2³², rounded to `float`, for every 32-bit x: maximum error 512 ulp, near u → 1.
    MMJ_NUMERICS_HD static float standard(float u)
    {
        return std::sqrt(1.0f - u * u);
    }

    /// @brief √((1 + u)(1 − u)), equal to √(1 − u²) by the difference of two squares.
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return √(1 − u²) in [0, 1].
    ///
    /// `standard` rounds u² and then subtracts it from 1, so near u → 1 the rounding error of u² is
    /// large compared with the small difference. Here 1 − u is exact for u ≥ ½, so nothing is lost
    /// where the result is small.
    ///
    /// Measured over every float in (0, 1], and over x / 2³², rounded to `float`, for every 32-bit x: maximum error under
    /// 2 ulp against `reference`. The recommended version.
    MMJ_NUMERICS_HD static float accurate(float u)
    {
        return std::sqrt((1.0f + u) * (1.0f - u));
    }

    /// @brief √(1 − u²), by the recommended version. Call this one by default.
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return √(1 − u²) in [0, 1].
    ///
    /// This is always the recommended function in the current release of the library. At present it
    /// forwards to `accurate`.
    MMJ_NUMERICS_HD static float transform(float u)
    {
        return accurate(u);
    }

    /// @brief The same formula in `double`, rounded once to `float`.
    ///
    /// The accuracy tests compare every other version with this one. It is not meant for production use.
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return The formula evaluated in `double`, rounded to `float`.
    MMJ_NUMERICS_HD static float reference(float u)
    {
        double ud = u;
        return static_cast<float>(std::sqrt(1.0 - ud * ud));
    }
};

/// @brief √(1 − ū²) = √(u (2 − u)), where ū = 1 − u, for a `float` input u: the hemisphere with z = ū.
///
/// The `accurate` version uses the factored form √(u (2 − u)) directly and never forms ū.
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
///
/// @see [Accuracy and timing results](results.html#UniformHemisphereComplementF)
class UniformHemisphereComplementF
{
public:
    /// @brief √(1 − ū²) in `float`, with ū = 1 − u.
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return √(u (2 − u)) in [0, 1].
    ///
    /// Forming ū in `float` loses small u entirely. Measured over x / 2³², rounded to `float`, for every 32-bit x: maximum
    /// error about 1.7 × 10⁷ ulp, exact for 70% of inputs.
    MMJ_NUMERICS_HD static float standard(float u)
    {
        float uc = 1.0f - u;
        return std::sqrt(1.0f - uc * uc);
    }

    /// @brief √(u (2 − u)), equal to √(1 − ū²) by the difference of two squares.
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return √(u (2 − u)) in [0, 1].
    ///
    /// Measured over every float in (0, 1], and over x / 2³², rounded to `float`, for every 32-bit x: maximum error under
    /// 2 ulp against `reference`. The recommended version.
    MMJ_NUMERICS_HD static float accurate(float u)
    {
        return std::sqrt(u * (2.0f - u));
    }

    /// @brief √(u (2 − u)), by the recommended version. Call this one by default.
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return √(u (2 − u)) in [0, 1].
    ///
    /// This is always the recommended function in the current release of the library. At present it
    /// forwards to `accurate`.
    MMJ_NUMERICS_HD static float transform(float u)
    {
        return accurate(u);
    }

    /// @brief The same formula in `double`, rounded once to `float`.
    ///
    /// The accuracy tests compare every other version with this one. It is not meant for production use.
    ///
    /// @param u A uniform sample in [0, 1].
    /// @return The formula evaluated in `double`, rounded to `float`.
    MMJ_NUMERICS_HD static float reference(float u)
    {
        double ud = u;
        return static_cast<float>(std::sqrt(ud * (2.0 - ud)));
    }
};

} // namespace mmj::numerics::distribution
