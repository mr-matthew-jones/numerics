// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// transform/lognormal.hpp
/// @file
/// @brief One uniform sample to one standard lognormal variate, exp(Φ⁻¹(u)).
///
/// This is the canonical form, with μ = 0 and σ = 1. `sampling::LognormalSampler` takes both parameters.
#pragma once

#include <cmath>
#include <concepts>
#include <cstdint>

#include "../detail/host_device.hpp"
#include "normal.hpp"

namespace mmj::numerics::transform {

/// @brief A standard lognormal variate exp(Φ⁻¹(u)), where Φ is the normal distribution function.
///
/// Its logarithm is a standard normal variate, the one that Normal gives for the same input.
///
/// The exponential turns an absolute error of its argument into a relative error of the result. Near z = 6, neighbouring `float`
/// values are 2⁻²¹ apart, so rounding z to `float` alone can cost 4 ulp of exp(z). So `accurate` keeps
/// z in `double` until the end.
///
/// A 32-bit sample x is read as the middle of its step, u = (x + ½) / 2³², as Normal does. So the result is always finite and above
/// 0, in [0.00177, 566].
///
/// Every version is a fixed function of its one input and draws no extra random bits, so
/// stratified and low-discrepancy sample sets keep their structure.
///
/// @see [Accuracy and timing results](results.html#Lognormal)
class Lognormal
{
public:
    /// @brief exp(z) in `float`, for the z of Normal::standard.
    ///
    /// @param x A uniform sample, read as u = x / 2³² in [0, 1), rounded to nearest.
    /// @return The lognormal variate. It is 0 at x = 0, and +∞ for the last 128 inputs, where u rounds to 1.
    ///
    /// Rounding u loses precision in the upper tail, which holds the largest variates.
    MMJ_NUMERICS_HD static float standard(std::uint32_t x) { return std::exp(Normal::standard(x)); }

    /// @brief exp(Φ⁻¹(u)) in the arithmetic of `Real`, rounded once to `float`.
    ///
    /// @tparam Real `double` or `float`. With `float`, only integers and `float` are used.
    /// @tparam BranchFree As for Normal::quantile().
    /// @param x A uniform sample, read as u = (x + ½) / 2³².
    /// @return The lognormal variate, in [0.00177, 566].
    template <class Real, bool BranchFree = false>
        requires std::same_as<Real, double> || std::same_as<Real, float>
    MMJ_NUMERICS_HD static float quantile(std::uint32_t x)
    {
        const Real z = Normal::unrounded<Real, BranchFree>(x);
        return static_cast<float>(std::exp(z));
    }

    /// @brief exp(Φ⁻¹(u)), by quantile() in `float`, using only integers and `float`.
    ///
    /// @param x A uniform sample, read as u = (x + ½) / 2³².
    /// @return The lognormal variate, in [0.00177, 566].
    ///
    /// Measured over all 2³² inputs, the error is at most 23 ulp, and 0.50 ulp on average. The largest are in the tails, where the
    /// error of z counts for most.
    MMJ_NUMERICS_HD static float improved(std::uint32_t x) { return quantile<float, detail::fast_log>(x); }

    /// @brief exp(Φ⁻¹(u)), by quantile() in `double`.
    ///
    /// @param x A uniform sample, read as u = (x + ½) / 2³².
    /// @return The lognormal variate, in [0.00177, 566].
    ///
    /// Measured over all 2³² inputs, it equals `reference` for 99.31% of them, and is never more than 1 ulp
    /// away. The recommended version.
    MMJ_NUMERICS_HD static float accurate(std::uint32_t x) { return quantile<double, detail::fast_log_double>(x); }

    /// @brief The standard lognormal variate exp(Φ⁻¹(u)), by the recommended version. Call this one by default.
    ///
    /// @param x A uniform sample, read as u = (x + ½) / 2³².
    /// @return The lognormal variate, in [0.00177, 566].
    ///
    /// This is always the recommended function in the current release of the library. At present it
    /// forwards to `accurate`.
    MMJ_NUMERICS_HD static float transform(std::uint32_t x) { return accurate(x); }

    /// @brief exp(Φ⁻¹(u)) to nearly full `double` precision, rounded once to `float`.
    ///
    /// The accuracy tests compare every other version with this one. It is not meant for production use.
    ///
    /// @param x A uniform sample, read as u = (x + ½) / 2³².
    /// @return The exponential of the z that Normal::reference rounds, whose relative error is about 10⁻¹⁶.
    MMJ_NUMERICS_HD static float reference(std::uint32_t x)
    {
        return static_cast<float>(std::exp(Normal::wichura16(x)));
    }
};

} // namespace mmj::numerics::transform
