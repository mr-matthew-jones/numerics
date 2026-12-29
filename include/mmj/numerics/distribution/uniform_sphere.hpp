// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// distribution/uniform_sphere.hpp
/// @file
/// @brief Uniform sphere sampling: sin θ for z = 1 − 2u.
#pragma once

#include "../detail/host_device.hpp"
#include "../conversion/round_cast.hpp"
#include "../conversion/fixed_point.hpp"

namespace mmj::numerics::distribution {

namespace detail {
MMJ_NUMERICS_HD inline float sqr(float x) { return x * x; }
MMJ_NUMERICS_HD inline double sqr(double x) { return x * x; }
} // namespace detail

/// @brief The distance from the axis, sin θ = √(1 − z²), for a uniform point on the sphere with z = 1 − 2u.
///
/// Both poles are sensitive, so the textbook formula does worst here. The `improved` version
/// uses 1 − z² = 4u(1 − u) in the split representation; the `accurate` version computes
/// 1 − z² exactly in 64-bit integers.
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
///
/// @see [Accuracy and timing results](results.html#UniformSphere)
class UniformSphere
{
public:
    /// @brief z = 1 − 2u, √(1 − z²) in `float`.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return sin θ in [0, 1].
    ///
    /// Loses precision at both poles. Measured maximum error about 1.3 × 10⁸ ulp.
    MMJ_NUMERICS_HD static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float>(x);
        auto cos = 1.0f - 2.0f * u;
        auto sin = std::sqrt(1.0f - detail::sqr(cos));
        return sin;
    }

    /// @brief Split s, a = |s|, 2 √(a (1 − a)).
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return sin θ in [0, 1].
    ///
    /// Measured over all 2³² inputs: maximum error under 3 ulp against `reference`. Symmetric about the equator.
    MMJ_NUMERICS_HD static float improved(uint32_t x)
    {
        auto s = fixed_point_cast<float, FixedRange::Split>(x);
        auto a = std::abs(s);
        float sin = 2.0f * std::sqrt(a * (1.0f - a));
        return sin;
    }

    /// @brief √((2⁶² − (x − 2³¹)²) · 2⁻⁶²), with the product exact in 64-bit integers.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return sin θ in [0, 1].
    ///
    /// Measured over all 2³² inputs: maximum error under 2 ulp against `reference`. The recommended version.
    MMJ_NUMERICS_HD static float accurate(uint32_t x)
    {
        auto i = int32_t(x - 0x80000000);
        auto s = int64_t(i);

        auto v = int64_t(1ull << 62) - s * s;
        auto f = float(v) * 0x1p-62f;
        return std::sqrt(f);
    }

    /// @brief sin θ = √(1 − z²), where z = 1 − 2u, by the recommended version. Call this one by default.
    ///
    /// @param x A uniform sample, read as the 0.32 fixed-point value u = x / 2³² in [0, 1).
    /// @return sin θ in [0, 1].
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
        auto cos = 1.0 - 2.0 * u;
        auto sin = std::sqrt(1.0 - detail::sqr(cos));
        return static_cast<float>(sin);
    }
};

} // namespace mmj::numerics::distribution
