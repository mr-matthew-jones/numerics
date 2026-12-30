// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/lognormal.hpp
/// @file
/// @brief Lognormal variates from a source of random 32-bit values, with any parameters.
///
/// The formula is in `mmj/numerics/transform/lognormal.hpp`, for μ = 0 and σ = 1.
/// This file draws the samples and applies the parameters.
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>

#include "../detail/host_device.hpp"
#include "../transform/lognormal.hpp"
#include "../transform/normal.hpp"
#include "normal.hpp"
#include "random_source.hpp"

namespace mmj::numerics::sampling {

/// @brief The parameters of a lognormal distribution. The defaults give the standard one.
///
/// They are the mean and the standard deviation of the logarithm of the variates, not of the variates themselves.
/// `std::lognormal_distribution` has the same two, called m and s.
struct LognormalParams
{
    float mean = 0.0f;   ///< The mean of the logarithm, μ. The median of the variates is exp(μ).
    float stddev = 1.0f; ///< The standard deviation of the logarithm, σ. At least 0; with 0, every variate is exp(μ).

    /// @brief Whether both parameters are the same.
    friend constexpr bool operator==(const LognormalParams&, const LognormalParams&) = default;
};

/// @brief Lognormal variates from a source of random 32-bit values, one for each value.
///
/// ```cpp
/// std::mt19937 next;                                // or any other RandomSource
/// LognormalSampler<> lognormal{-1.0f, 0.5f};        // the logarithm has mean −1, standard deviation ½
/// float r = lognormal(next);
/// float q = lognormal(next, {0.0f, 0.25f});         // other parameters, for this call only
/// float z = LognormalSampler<>::canonical(next);    // μ = 0, σ = 1; needs no object
/// auto [a, b, c] = lognormal.sample<3>(next);       // any number, as a std::array<float, 3>
///
/// std::vector<float> many(1000);
/// lognormal.sample(many, next);                     // many at once
/// ```
///
/// Each variate is a fixed function of one value from `next`, and none is rejected. So
/// the structure of a low-discrepancy or blue-noise generator is kept, and nothing is wasted.
///
/// **Parameters.** They work as m and s do in `std::lognormal_distribution<float>`, and default to μ = 0 and σ = 1. Each variate is
/// exp(μ + σ · z), where z is the standard normal variate that NormalSampler makes from the same value. The mean of the variates is
/// exp(μ + σ²/2). To give the variates themselves a mean M and a standard deviation D, use σ² = ln(1 + D²/M²)
/// and μ = ln M − σ²/2.
///
/// The exponent μ + σ · z is worked out in `Real`, without rounding z to `float` first, because an exponential
/// magnifies the error of its argument. With `double`, that error disappears when the result is rounded. With `float`, it grows with
/// the size of μ and σ · z: with the defaults it is 0.5 ulp on average, and at most 23 ulp, in the tails. With the defaults, the
/// result is that of transform::Lognormal. An exponent above about 88.7 gives infinity.
///
/// Unlike the standard class, a sampler keeps nothing but its parameters between calls. So every member that draws is `const`,
/// and one object can be shared between threads that have their own generators.
///
/// @tparam Real The type of the arithmetic, `double` or `float`. The result is `float` either way. With
///         `float`, only integers and `float` are used.
template <class Real = double>
    requires std::same_as<Real, double> || std::same_as<Real, float>
class LognormalSampler
{
public:
    /// @brief A sampler of the standard lognormal distribution, with mean μ = 0 and standard deviation σ = 1 for the logarithm.
    constexpr LognormalSampler() = default;

    /// @brief A sampler with the given parameters.
    ///
    /// @param mean The mean of the logarithm, μ.
    /// @param stddev The standard deviation of the logarithm, σ.
    /// @pre stddev ≥ 0. Debug builds assert this.
    MMJ_NUMERICS_HD explicit constexpr LognormalSampler(float mean, float stddev = 1.0f) noexcept
        : LognormalSampler(LognormalParams{mean, stddev})
    {
    }

    /// @brief A sampler with the given parameters, as a structure.
    ///
    /// @param params The mean and the standard deviation of the logarithm.
    /// @pre params.stddev ≥ 0. Debug builds assert this.
    MMJ_NUMERICS_HD explicit constexpr LognormalSampler(LognormalParams params) noexcept : params_(params)
    {
        assert(params.stddev >= 0.0f);
    }

    /// @brief The mean of the logarithm.
    /// @return The parameter `mean`.
    MMJ_NUMERICS_HD constexpr float mean() const noexcept { return params_.mean; }

    /// @brief The standard deviation of the logarithm.
    /// @return The parameter `stddev`.
    MMJ_NUMERICS_HD constexpr float stddev() const noexcept { return params_.stddev; }

    /// @brief Both parameters.
    /// @return The mean and the standard deviation of the logarithm.
    MMJ_NUMERICS_HD constexpr LognormalParams params() const noexcept { return params_; }

    /// @brief Draws a variate from the standard lognormal distribution, with mean μ = 0 and standard deviation σ = 1 for the logarithm.
    ///
    /// It is static and needs no sampler object. Called on one, it still ignores the parameters. The canonical form is the
    /// one that transform::Lognormal gives.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @return A standard lognormal variate.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD static float canonical(Generator&& next)
    {
        const std::uint32_t x = detail::draw(next);
        return transform::Lognormal::quantile<Real>(x);
    }

    /// @brief Draws a lognormal variate, exp(μ + σ · z) for a standard normal variate z.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @return A lognormal variate with this sampler's parameters.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD float operator()(Generator&& next) const
    {
        const std::uint32_t x = detail::draw(next);
        const Real z = transform::Normal::unrounded<Real>(x);
        return apply(params_, z);
    }

    /// @brief Draws a variate with other parameters, for this call only.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @param params The parameters to use in place of this sampler's own, which do not change.
    /// @return A lognormal variate with the parameters `params`.
    /// @pre params.stddev ≥ 0. Debug builds assert this.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD float operator()(Generator&& next, LognormalParams params) const
    {
        return LognormalSampler(params)(next);
    }

    /// @brief Draws `Size` lognormal variates.
    ///
    /// @tparam Size The number of variates, at least 1. It must be given: `sample<3>(next)`.
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly `Size` times.
    /// @return `Size` lognormal variates with this sampler's parameters, independent if the values from `next` are.
    ///         They are the results of successive single draws, in that order.
    template <std::size_t Size, class Generator>
        requires (Size > 0) && RandomSource<Generator>
    MMJ_NUMERICS_HD std::array<float, Size> sample(Generator&& next) const
    {
        std::array<float, Size> variates;
        for (std::size_t i = 0; i < Size; ++i)
            variates[i] = (*this)(next);

        return variates;
    }

    /// @brief Fills `out` with lognormal variates, in blocks that the compiler can vectorise.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param out Where to write the variates. It can have any size, including 0.
    /// @param next The generator, called once for each variate. Its state must not overlap `out`.
    ///
    /// This does the same as `for (float& v : out) v = lognormal(next);` for a sampler `lognormal`, and gives the
    /// same results, except with `-ffast-math`. Only then can the logarithm and the exponential be vectorised, and the vector ones can
    /// differ in the last few bits.
    template <class Generator>
        requires RandomSource<Generator>
    void sample(std::span<float> out, Generator&& next) const
    {
        constexpr std::size_t block_size = 512;
        const LognormalParams params = params_; // a copy, which writing to `out` cannot change
        while (!out.empty())
        {
            const std::size_t n = std::min(out.size(), block_size);
            std::uint32_t xs[block_size];
            Real zs[block_size];
            for (std::size_t i = 0; i < n; ++i)
                xs[i] = detail::draw(next);

            // The exponential has a loop of its own, so that it can be vectorised where the normal variates are not.
            for (std::size_t i = 0; i < n; ++i)
                zs[i] = transform::Normal::unrounded<Real, detail::branch_free<Real>>(xs[i]);

            if constexpr (std::same_as<Real, float>)
            {
                for (std::size_t i = 0; i < n; ++i)
                    out[i] = apply(params, zs[i]);
            }
            else
            {
                // Clang 18 can call the wrong vector exponential here: see transform::detail::fast_log_double.
#if defined(__clang__) && defined(__x86_64__) && !defined(__AVX2__)
#pragma clang loop vectorize(disable)
#endif
                for (std::size_t i = 0; i < n; ++i)
                    out[i] = apply(params, zs[i]);
            }

            out = out.subspan(n);
        }
    }

private:
    LognormalParams params_;

    /// The variate with the given parameters, from the standard normal one.
    MMJ_NUMERICS_HD static float apply(LognormalParams params, Real z)
    {
        const Real mean = static_cast<Real>(params.mean);
        const Real stddev = static_cast<Real>(params.stddev);
        return static_cast<float>(std::exp(mean + stddev * z));
    }
};

} // namespace mmj::numerics::sampling
