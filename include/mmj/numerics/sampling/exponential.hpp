// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/exponential.hpp
/// @file
/// @brief Exponential variates from a source of random 32-bit values, with any rate.
///
/// The formula is in `mmj/numerics/transform/exponential.hpp`, for a rate of 1. This file draws the samples and
/// applies the rate.
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>

#include "../detail/host_device.hpp"
#include "../transform/exponential.hpp"
#include "random_source.hpp"

namespace mmj::numerics::sampling {

/// @brief The parameter of an exponential distribution. The default gives the standard one.
struct ExponentialParams
{
    float lambda = 1.0f; ///< The rate, λ, above 0. The mean is 1/λ.

    /// @brief Whether the rates are the same.
    friend constexpr bool operator==(const ExponentialParams&, const ExponentialParams&) = default;
};

/// @brief Exponential variates from a source of random 32-bit values.
///
/// ```cpp
/// std::mt19937 next;                                // or any other RandomSource
/// ExponentialSampler exponential{2.0f};             // rate 2, so mean ½
/// float e = exponential(next);
/// float f = exponential(next, {0.5f});              // another rate, for this call only
/// float z = ExponentialSampler::canonical(next);    // rate 1; needs no object
/// auto [a, b, c] = exponential.sample<3>(next);     // any number, as a std::array<float, 3>
///
/// std::vector<float> many(1000);
/// exponential.sample(many, next);                   // many at once
/// ```
///
/// Each variate is a fixed function of one value from `next`, by transform::Exponential, and none is rejected. So
/// the structure of a low-discrepancy or blue-noise generator is kept.
///
/// **Parameter.** The rate works as in `std::exponential_distribution<float>`, and defaults to 1. Each variate is
/// z · (1/λ), where z is the variate with rate 1, in [0, about 22.18]. The constructor works out 1/λ, so a sample
/// costs one multiplication and no division. Rounding 1/λ and the product adds an error of at most about 1.5 ulp to that of
/// z. It adds none if λ is a power of two.
///
/// A sampler keeps nothing but its parameter between calls. So every member that draws is `const`, and one object can be
/// shared between threads that have their own generators.
class ExponentialSampler
{
public:
    /// @brief A sampler with rate 1.
    constexpr ExponentialSampler() = default;

    /// @brief A sampler with the given rate.
    ///
    /// @param lambda The rate.
    /// @pre lambda > 0. Debug builds assert this. Below about 2.9 × 10⁻³⁹, 1/λ overflows to infinity.
    MMJ_NUMERICS_HD explicit constexpr ExponentialSampler(float lambda) noexcept
        : ExponentialSampler(ExponentialParams{lambda})
    {
    }

    /// @brief A sampler with the given parameter.
    ///
    /// @param params The rate.
    /// @pre As for the constructor from a rate.
    MMJ_NUMERICS_HD explicit constexpr ExponentialSampler(ExponentialParams params) noexcept
        : params_(params), scale_(1.0f / params.lambda)
    {
        assert(params.lambda > 0.0f);
    }

    /// @brief The rate, λ.
    /// @return The rate, as it was given.
    MMJ_NUMERICS_HD constexpr float lambda() const noexcept { return params_.lambda; }

    /// @brief The parameter, as a structure.
    /// @return The rate, in a structure.
    MMJ_NUMERICS_HD constexpr ExponentialParams params() const noexcept { return params_; }

    /// @brief Draws a variate from the standard exponential distribution, with rate 1.
    ///
    /// It is static and needs no sampler object. Called on one, it still ignores the rate. The canonical form is the one that
    /// transform::Exponential gives.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @return An exponential variate with rate 1.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD static float canonical(Generator&& next)
    {
        return transform::Exponential::transform(detail::draw(next));
    }

    /// @brief Draws an exponential variate, z · (1/λ) for the z of canonical(next).
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @return An exponential variate with this sampler's rate.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD float operator()(Generator&& next) const
    {
        return canonical(next) * scale_;
    }

    /// @brief Draws a variate with another rate, for this call only.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @param params The rate to use in place of this sampler's own, which does not change. This form has to
    ///        divide by it, so for many samples with one rate, make a sampler with that rate.
    /// @return An exponential variate with the rate `params.lambda`.
    /// @pre As for the constructor from a rate.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD float operator()(Generator&& next, ExponentialParams params) const
    {
        return ExponentialSampler(params)(next);
    }

    /// @brief Draws `Size` exponential variates.
    ///
    /// @tparam Size The number of variates, at least 1. It must be given: `sample<3>(next)`.
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly `Size` times.
    /// @return `Size` exponential variates with this sampler's rate, independent if the values from `next` are.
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

    /// @brief Fills `out` with exponential variates, in blocks that the compiler can vectorise.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param out Where to write the variates. It can have any size, including 0.
    /// @param next The generator, called once for each variate. Its state must not overlap `out`.
    ///
    /// This does the same as `for (float& e : out) e = exponential(next);` for a sampler `exponential`, and gives the
    /// same results, except with `-ffast-math`. Only then can the logarithm be vectorised, and the vector one can
    /// differ in the last few bits.
    template <class Generator>
        requires RandomSource<Generator>
    void sample(std::span<float> out, Generator&& next) const
    {
        constexpr std::size_t block_size = 512;
        const float scale = scale_; // a copy, which writing to `out` cannot change
        while (!out.empty())
        {
            const std::size_t n = std::min(out.size(), block_size);
            std::uint32_t xs[block_size];
            for (std::size_t i = 0; i < n; ++i)
                xs[i] = detail::draw(next);
            for (std::size_t i = 0; i < n; ++i)
                out[i] = transform::Exponential::transform(xs[i]) * scale;
            out = out.subspan(n);
        }
    }

private:
    ExponentialParams params_;
    float scale_ = 1.0f; // 1/λ
};

} // namespace mmj::numerics::sampling
