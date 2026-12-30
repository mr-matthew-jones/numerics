// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/weibull.hpp
/// @file
/// @brief Weibull variates from a source of random 32-bit values, with any shape and scale.
///
/// With a shape and a scale of 1 this is the standard exponential distribution, so the formula is in
/// `mmj/numerics/transform/exponential.hpp`. This file draws the samples and applies the parameters.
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
#include "../transform/exponential.hpp"
#include "random_source.hpp"

namespace mmj::numerics::sampling {

/// @brief The parameters of a Weibull distribution. The defaults give the standard exponential distribution.
struct WeibullParams
{
    float shape = 1.0f; ///< The shape: a in the C++ standard, and often k in textbooks. Above 0. 1 is the exponential distribution and 2 the Rayleigh.
    float scale = 1.0f; ///< The scale: b in the C++ standard, and often λ (lambda) in textbooks. Above 0. A fraction 1 − 1/e, or 63%, of the variates are below it.

    /// @brief Whether both parameters are the same.
    friend constexpr bool operator==(const WeibullParams&, const WeibullParams&) = default;
};

/// @brief Weibull variates from a source of random 32-bit values, one for each value.
///
/// ```cpp
/// std::mt19937 next;                              // or any other RandomSource
/// WeibullSampler<> wind{2.0f, 8.0f};              // shape 2, scale 8
/// float v = wind(next);
/// float w = wind(next, {1.5f, 6.0f});             // other parameters, for this call only
/// float z = WeibullSampler<>::canonical(next);    // shape 1, scale 1; needs no object
/// auto [a, b, c] = wind.sample<3>(next);          // any number, as a std::array<float, 3>
///
/// std::vector<float> many(1000);
/// wind.sample(many, next);                        // many at once
/// ```
///
/// Each variate is a fixed function of one value from `next`, and none is rejected. So
/// the structure of a low-discrepancy or blue-noise generator is kept, and nothing is wasted.
///
/// **Parameters.** They work as a and b do in `std::weibull_distribution<float>`, and default to k = 1 and λ = 1. Each variate is
/// λ · z^(1/k), where z is the standard exponential variate of transform::Exponential, in [0, about 22.18]. The constructor
/// works out 1/k, so a sample costs one power and one multiplication. With the defaults, the result is z itself.
///
/// The power multiplies the relative error of z by 1/k, so the error grows for a shape well below 1. It also depends on how
/// precise 1/k is, most of all for the smallest z, which are down to 2⁻³². With `double`, that part is far less than the rounding of the
/// result. With `float`, rounding 1/k can add up to about 22/k ulp there. Measured with k = 1.5, the error is 0.22 ulp on average and at
/// most 2 with `double`, and 0.30 and at most 4 with `float`. A variate too large for `float` is infinite, which takes a shape
/// below about 0.035 with a scale of 1.
///
/// A sampler keeps nothing but its parameters between calls. So every member that draws is `const`, and one object can be
/// shared between threads that have their own generators.
///
/// @tparam Real The type of the power, `double` or `float`. The result is `float` either way. With
///         `float`, only integers and `float` are used.
template <class Real = double>
    requires std::same_as<Real, double> || std::same_as<Real, float>
class WeibullSampler
{
public:
    /// @brief A sampler with a shape and a scale of 1, which is the standard exponential distribution.
    constexpr WeibullSampler() = default;

    /// @brief A sampler with the given parameters.
    ///
    /// @param shape The shape, a in the C++ standard.
    /// @param scale The scale, b in the C++ standard.
    /// @pre shape > 0 and scale > 0. Debug builds assert this.
    MMJ_NUMERICS_HD explicit constexpr WeibullSampler(float shape, float scale = 1.0f) noexcept
        : WeibullSampler(WeibullParams{shape, scale})
    {
    }

    /// @brief A sampler with the given parameters, as a structure.
    ///
    /// @param params The shape and the scale.
    /// @pre params.shape > 0 and params.scale > 0. Debug builds assert this.
    MMJ_NUMERICS_HD explicit constexpr WeibullSampler(WeibullParams params) noexcept
        : params_(params), exponent_(Real(1) / static_cast<Real>(params.shape))
    {
        assert(params.shape > 0.0f && params.scale > 0.0f);
    }

    /// @brief The shape.
    /// @return The parameter `shape`, as it was given.
    MMJ_NUMERICS_HD constexpr float shape() const noexcept { return params_.shape; }

    /// @brief The scale.
    /// @return The parameter `scale`.
    MMJ_NUMERICS_HD constexpr float scale() const noexcept { return params_.scale; }

    /// @brief Both parameters.
    /// @return The shape and the scale.
    MMJ_NUMERICS_HD constexpr WeibullParams params() const noexcept { return params_; }

    /// @brief Draws a variate with a shape and a scale of 1, which is a standard exponential one.
    ///
    /// It is static and needs no sampler object. Called on one, it still ignores the parameters. The canonical form is the
    /// one that transform::Exponential gives, whatever `Real` is.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @return An exponential variate with rate 1.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD static float canonical(Generator&& next)
    {
        const std::uint32_t x = detail::draw(next);
        return transform::Exponential::transform(x);
    }

    /// @brief Draws a Weibull variate, λ · z^(1/k) for the z of canonical(next).
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @return A Weibull variate with this sampler's parameters.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD float operator()(Generator&& next) const
    {
        const float z = canonical(next);
        return apply(params_.scale, exponent_, z);
    }

    /// @brief Draws a variate with other parameters, for this call only.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @param params The parameters to use in place of this sampler's own, which do not change. This form has to
    ///        divide by the shape, so for many samples with the same one, make a sampler with it.
    /// @return A Weibull variate with the parameters `params`.
    /// @pre params.shape > 0 and params.scale > 0. Debug builds assert this.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD float operator()(Generator&& next, WeibullParams params) const
    {
        return WeibullSampler(params)(next);
    }

    /// @brief Draws `Size` Weibull variates.
    ///
    /// @tparam Size The number of variates, at least 1. It must be given: `sample<3>(next)`.
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly `Size` times.
    /// @return `Size` Weibull variates with this sampler's parameters, independent if the values from `next` are.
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

    /// @brief Fills `out` with Weibull variates, in blocks that the compiler can vectorise.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param out Where to write the variates. It can have any size, including 0.
    /// @param next The generator, called once for each variate. Its state must not overlap `out`.
    ///
    /// This does the same as `for (float& v : out) v = weibull(next);` for a sampler `weibull`, and gives the
    /// same results, except with `-ffast-math`. Only then can the logarithm and the power be vectorised, and the vector ones can
    /// differ in the last few bits.
    template <class Generator>
        requires RandomSource<Generator>
    void sample(std::span<float> out, Generator&& next) const
    {
        constexpr std::size_t block_size = 512;
        const float scale = params_.scale; // copies, which writing to `out` cannot change
        const Real exponent = exponent_;
        while (!out.empty())
        {
            const std::size_t n = std::min(out.size(), block_size);
            std::uint32_t xs[block_size];
            float zs[block_size];
            for (std::size_t i = 0; i < n; ++i)
                xs[i] = detail::draw(next);

            // The power has a loop of its own, because the two need vectors of different widths with `double`.
            for (std::size_t i = 0; i < n; ++i)
                zs[i] = transform::Exponential::transform(xs[i]);

            if constexpr (std::same_as<Real, float>)
            {
                for (std::size_t i = 0; i < n; ++i)
                    out[i] = apply(scale, exponent, zs[i]);
            }
            else
            {
                // Clang 18 can call the wrong vector power here: see transform::detail::fast_log_double.
#if defined(__clang__) && defined(__x86_64__) && !defined(__AVX2__)
#pragma clang loop vectorize(disable)
#endif
                for (std::size_t i = 0; i < n; ++i)
                    out[i] = apply(scale, exponent, zs[i]);
            }

            out = out.subspan(n);
        }
    }

private:
    WeibullParams params_;
    Real exponent_ = 1; // 1/shape

    /// The variate with the given scale and 1/shape, from the exponential one.
    MMJ_NUMERICS_HD static float apply(float scale, Real exponent, float z)
    {
        const Real power = std::pow(static_cast<Real>(z), exponent);
        return static_cast<float>(static_cast<Real>(scale) * power);
    }
};

} // namespace mmj::numerics::sampling
