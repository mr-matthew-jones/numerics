// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/lognormal.hpp
/// @file
/// @brief Lognormal variates from a source of random 32-bit values, with any parameters.
///
/// The formula is in `mmj/numerics/transform/lognormal.hpp`, for m = 0 and s = 1. This file draws the samples and
/// applies the parameters.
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
struct LognormalParams
{
    float m = 0.0f; ///< The mean of the logarithm. The median of the variates is exp(m).
    float s = 1.0f; ///< The standard deviation of the logarithm. At least 0; with 0, every variate is exp(m).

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
/// float z = LognormalSampler<>::canonical(next);    // m = 0, s = 1; needs no object
/// auto [a, b, c] = lognormal.sample<3>(next);       // any number, as a std::array<float, 3>
///
/// std::vector<float> many(1000);
/// lognormal.sample(many, next);                     // many at once
/// ```
///
/// Each variate is a fixed function of one value from `next`, and none is rejected. So
/// the structure of a low-discrepancy or blue-noise generator is kept, and nothing is wasted.
///
/// **Parameters.** They work as in `std::lognormal_distribution<float>`, and default to m = 0 and s = 1. Each variate is
/// exp(m + s · z), where z is the standard normal variate that NormalSampler makes from the same value. The mean of the variates is
/// exp(m + s²/2). To get a mean M and a standard deviation D, use s² = ln(1 + D²/M²) and m = ln M − s²/2.
///
/// The exponent m + s · z is worked out in `Real`, without rounding z to `float` first, because an exponential
/// magnifies the error of its argument. With `double`, that error disappears when the result is rounded. With `float`, it grows with
/// the size of m and s · z: with the defaults it is 0.5 ulp on average, and at most 23 ulp, in the tails. With the defaults, the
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
    /// @brief A sampler of the standard lognormal distribution, with m = 0 and s = 1.
    constexpr LognormalSampler() = default;

    /// @brief A sampler with the given parameters.
    ///
    /// @param m The mean of the logarithm.
    /// @param s The standard deviation of the logarithm.
    /// @pre s ≥ 0. Debug builds assert this.
    MMJ_NUMERICS_HD explicit constexpr LognormalSampler(float m, float s = 1.0f) noexcept
        : LognormalSampler(LognormalParams{m, s})
    {
    }

    /// @brief A sampler with the given parameters, as a structure.
    ///
    /// @param params The mean and the standard deviation of the logarithm.
    /// @pre params.s ≥ 0. Debug builds assert this.
    MMJ_NUMERICS_HD explicit constexpr LognormalSampler(LognormalParams params) noexcept : params_(params)
    {
        assert(params.s >= 0.0f);
    }

    /// @brief The mean of the logarithm.
    /// @return The parameter m.
    MMJ_NUMERICS_HD constexpr float m() const noexcept { return params_.m; }

    /// @brief The standard deviation of the logarithm.
    /// @return The parameter s.
    MMJ_NUMERICS_HD constexpr float s() const noexcept { return params_.s; }

    /// @brief Both parameters.
    /// @return The mean and the standard deviation of the logarithm.
    MMJ_NUMERICS_HD constexpr LognormalParams params() const noexcept { return params_; }

    /// @brief Draws a variate from the standard lognormal distribution, with m = 0 and s = 1.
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
        return transform::Lognormal::quantile<Real>(detail::draw(next));
    }

    /// @brief Draws a lognormal variate, exp(m + s · z) for a standard normal variate z.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @return A lognormal variate with this sampler's parameters.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD float operator()(Generator&& next) const
    {
        return apply(params_, transform::Normal::unrounded<Real>(detail::draw(next)));
    }

    /// @brief Draws a variate with other parameters, for this call only.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @param params The parameters to use in place of this sampler's own, which do not change.
    /// @return A lognormal variate with the parameters `params`.
    /// @pre params.s ≥ 0. Debug builds assert this.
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
        return static_cast<float>(std::exp(static_cast<Real>(params.m) + static_cast<Real>(params.s) * z));
    }
};

} // namespace mmj::numerics::sampling
