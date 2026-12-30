// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/exponential.hpp
/// @file
/// @brief Exponential variates from a generator of 32-bit pairs, with any rate.
///
/// The formula is in `mmj/numerics/transform/exponential.hpp`, for a rate of 1. This file draws the samples and
/// applies the rate.
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>

#include "../detail/host_device.hpp"
#include "../transform/exponential.hpp"

namespace mmj::numerics::sampling {

/// @brief Two independent exponential variates.
struct ExponentialVariates
{
    float x; ///< The first variate.
    float y; ///< The second variate.
};

/// @brief The parameter of an exponential distribution. The default gives the standard one.
struct ExponentialParams
{
    float lambda = 1.0f; ///< The rate, λ, above 0. The mean is 1/λ.

    /// @brief Whether the rates are the same.
    friend constexpr bool operator==(const ExponentialParams&, const ExponentialParams&) = default;
};

/// @brief Exponential variates from a generator of pairs of 32-bit samples.
///
/// ```cpp
/// ExponentialSampler exponential{2.0f};                // rate 2, so mean ½
/// ExponentialVariates e = exponential(next);           // a pair, e.x and e.y
/// ExponentialVariates f = exponential(next, {0.5f});   // another rate, for this call only
/// ExponentialVariates z = ExponentialSampler::canonical(next); // rate 1; needs no object
/// auto [a, b, c]        = exponential.sample<3>(next); // any number, as a std::array<float, 3>
///
/// std::vector<ExponentialVariates> many(1000);
/// exponential.sample(many, next);                      // many pairs at once
/// ```
///
/// It takes the same generators as NormalSampler, and applies transform::Exponential to each
/// sample separately. x depends only on the first sample of the pair and y only on the second, so the structure of a
/// low-discrepancy or blue-noise generator is kept. Each call of `next` gives one pair, and none is rejected.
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

    /// @brief Draws one pair from the standard exponential distribution, with rate 1.
    ///
    /// It is static and needs no sampler object. Called on one, it still ignores the rate. The canonical form is the one that
    /// transform::Exponential gives.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @return Two exponential variates with rate 1, independent if the samples from `next` are.
    template <class Generator>
        requires std::invocable<Generator&>
    MMJ_NUMERICS_HD static ExponentialVariates canonical(Generator&& next)
    {
        using transform::Exponential;
        auto [a, b] = next();
        return {Exponential::transform(static_cast<std::uint32_t>(a)), Exponential::transform(static_cast<std::uint32_t>(b))};
    }

    /// @brief Draws one pair of exponential variates, z · (1/λ) for each z of canonical(next).
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @return Two exponential variates with this sampler's rate, independent if the samples from `next` are.
    template <class Generator>
        requires std::invocable<Generator&>
    MMJ_NUMERICS_HD ExponentialVariates operator()(Generator&& next) const
    {
        const ExponentialVariates z = canonical(next);
        return {z.x * scale_, z.y * scale_};
    }

    /// @brief Draws one pair with another rate, for this call only.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @param params The rate to use in place of this sampler's own, which does not change. This form has to
    ///        divide by it, so for many samples with one rate, make a sampler with that rate.
    /// @return Two exponential variates with the rate `params.lambda`.
    /// @pre As for the constructor from a rate.
    template <class Generator>
        requires std::invocable<Generator&>
    MMJ_NUMERICS_HD ExponentialVariates operator()(Generator&& next, ExponentialParams params) const
    {
        return ExponentialSampler(params)(next);
    }

    /// @brief Draws `Size` exponential variates, so that the caller need not handle them in pairs.
    ///
    /// @tparam Size The number of variates, at least 1. It must be given: `sample<3>(next)`.
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator.
    /// @return `Size` exponential variates with this sampler's rate, independent if the pairs from `next` are.
    ///
    /// The array holds the x and y of successive single draws, in that order. If `Size` is odd,
    /// the last y is dropped, and nothing is kept between calls.
    template <std::size_t Size, class Generator>
        requires (Size > 0) && std::invocable<Generator&>
    MMJ_NUMERICS_HD std::array<float, Size> sample(Generator&& next) const
    {
        std::array<float, Size> variates;
        for (std::size_t i = 0; i < Size; i += 2)
        {
            const ExponentialVariates e = (*this)(next);
            variates[i] = e.x;
            if (i + 1 < Size)
                variates[i + 1] = e.y;
        }
        return variates;
    }

    /// @brief Fills `out` with pairs of exponential variates, in blocks that the compiler can vectorise.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param out Where to write the pairs. It can have any size, including 0.
    /// @param next The generator, called once for each pair. Its state must not overlap `out`.
    ///
    /// This does the same as `for (auto& e : out) e = exponential(next);` for a sampler `exponential`, and gives the same results, except with
    /// `-ffast-math`. Only then can the logarithm be vectorised, and the vector one can differ in the last
    /// few bits.
    template <class Generator>
        requires std::invocable<Generator&>
    void sample(std::span<ExponentialVariates> out, Generator&& next) const
    {
        constexpr std::size_t block_size = 256;
        const float scale = scale_; // a copy, which writing to `out` cannot change
        while (!out.empty())
        {
            const std::size_t n = std::min(out.size(), block_size);
            std::uint32_t as[block_size], bs[block_size];
            for (std::size_t i = 0; i < n; ++i)
            {
                auto [a, b] = next();
                as[i] = static_cast<std::uint32_t>(a);
                bs[i] = static_cast<std::uint32_t>(b);
            }
            using transform::Exponential;
            for (std::size_t i = 0; i < n; ++i)
                out[i] = {Exponential::transform(as[i]) * scale, Exponential::transform(bs[i]) * scale};
            out = out.subspan(n);
        }
    }

private:
    ExponentialParams params_;
    float scale_ = 1.0f; // 1/λ
};

} // namespace mmj::numerics::sampling
