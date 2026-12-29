// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// distribution/cosine_hemisphere.hpp
/// @file
/// @brief Cosine-weighted hemisphere sampling: cos θ = √(1 − u).
#pragma once

#include "../detail/host_device.hpp"
#include "../conversion/round_cast.hpp"
#include "../conversion/fixed_point.hpp"
#include "detail/conversion.hpp"

/// @brief Transforms from one uniform sample to the value a sampler needs.
///
/// Call `transform`, which forwards to the recommended version of each class, currently `accurate`.
/// The versions are also there by name, as static `standard`, sometimes `improved`, `accurate` and
/// `reference` functions. See [the results page](results.html#distributions) for timings and accuracy.
namespace mmj::numerics::distribution {

/// @brief The cosine of the polar angle for a cosine-weighted direction on the hemisphere.
///
/// Malley's method: with u uniform, z = cos θ = √(1 − u) and the distance from the axis is √u.
/// Forming 1 − u in `float` loses precision near u → 1, the rim of the hemisphere, where many
/// inputs collapse onto a few outputs. The `accurate` version takes the complement in integers.
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
///
/// @see [Accuracy and timing results](results.html#CosineHemisphere)
class CosineHemisphere
{
public:
    /// @brief √(1 − u) with u rounded down to `float`: the textbook formula.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return cos θ in (0, 1]: rounding u down keeps 1 − u above 0.
    ///
    /// Directions near the rim (u → 1) collapse onto a few values. Measured maximum error about 1.3 × 10⁸ ulp.
    MMJ_NUMERICS_HD static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float>(x);
        return std::sqrt(1.0f - u);
    }

    /// @brief √u′ where u′ reads the bitwise complement `~x` as fixed point.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return cos θ in [0, 1), one input grid step (2⁻³²) from √(1 − u).
    ///
    /// Keeps resolution at the rim. Measured maximum error about 8.4 × 10⁶ ulp, from the grid offset at the last input, u → 1.
    MMJ_NUMERICS_HD static float improved(uint32_t x)
    {
        uint32_t xc = ~x;
        auto uc = fixed_point_cast<float>(xc);
        return std::sqrt(uc);
    }

    /// @brief √((2³² − x) · 2⁻³²): the complement is exact, then rounded to `float` once.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return cos θ in (0, 1].
    ///
    /// Measured over all 2³² inputs: maximum error under 2 ulp against `reference`. The recommended version.
    MMJ_NUMERICS_HD static float accurate(uint32_t x)
    {
        auto uc = detail::complement_to_float<detail::for_sqrt>(x) * 0x1.0p-32f;
        return std::sqrt(uc);
    }

    /// @brief cos θ = √(1 − u), by the recommended version. Call this one by default.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return cos θ in (0, 1].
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
        return static_cast<float>(std::sqrt(1.0 - u));
    }
};

} // namespace mmj::numerics::distribution
