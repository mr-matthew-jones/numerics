// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/gumbel.hpp
/// @file
/// @brief Gumbel variates from a source of random 32-bit values, with any location and scale.
///
/// The formula is in `mmj/numerics/transform/gumbel.hpp`, for a location of 0 and a scale of 1. This file draws the samples and
/// applies the parameters.
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>

#include "../detail/host_device.hpp"
#include "../transform/detail/conversion.hpp"
#include "../transform/gumbel.hpp"
#include "random_source.hpp"

namespace mmj::numerics::sampling {

/// @brief The parameters of a Gumbel distribution. The defaults give the standard one.
struct GumbelParams
{
    float location = 0.0f; ///< The location: a in the C++ standard, and often μ (mu) in textbooks. It is the mode. The mean is μ + 0.5772 β.
    float scale = 1.0f; ///< The scale: b in the C++ standard, and often β (beta) in textbooks. Above 0. The standard deviation is π/√6 · β, about 1.28 β.

    /// @brief Whether both parameters are the same.
    friend constexpr bool operator==(const GumbelParams&, const GumbelParams&) = default;
};

/// @brief Gumbel variates from a source of random 32-bit values. This is the distribution of `std::extreme_value_distribution`.
///
/// ```cpp
/// std::mt19937 next;                                // or any other RandomSource
/// GumbelSampler gumbel{10.0f, 2.0f};                // location 10, scale 2
/// float g = gumbel(next);
/// float h = gumbel(next, {0.0f, 3.0f});             // other parameters, for this call only
/// float z = GumbelSampler::canonical(next);         // location 0, scale 1; needs no object
/// auto [a, b, c] = gumbel.sample<3>(next);          // any number, as a std::array<float, 3>
///
/// std::vector<float> many(1000);
/// gumbel.sample(many, next);                        // many at once
/// ```
///
/// Each variate is a fixed function of one value from `next`, by transform::Gumbel, and none is rejected. So
/// the structure of a low-discrepancy or blue-noise generator is kept. Only integers and `float` are used.
///
/// **Weighted choices.** Add a standard Gumbel variate to the logarithm of each weight, and take the largest sum: item i wins with
/// probability wᵢ / Σw. The weights need not add up to 1, and one pass over them is enough. This is the Gumbel-max trick.
///
/// ```cpp
/// float best = -INFINITY;
/// std::size_t choice = 0;
/// for (std::size_t i = 0; i < n; ++i)
///     if (const float key = log_weight[i] + GumbelSampler::canonical(next); key > best)
///         best = key, choice = i;
/// ```
///
/// **Parameters.** They work as a and b do in `std::extreme_value_distribution<float>`, and default to μ = 0 and β = 1. Each variate is μ + β · z,
/// where z is the standard variate, in [−3.13, 22.87]. So the parameters cost one multiplication and one addition, and with the defaults the
/// result is z itself. The accuracy is stated for z. The multiplication and addition round again, relative to the larger of their two terms.
///
/// The standard class works out −ln(−ln(1 − u)), which falls as the random value rises. This one uses u itself, so its result rises.
///
/// A sampler keeps nothing but its parameters between calls. So every member that draws is `const`, and one object can be
/// shared between threads that have their own generators.
class GumbelSampler
{
public:
    /// @brief A sampler of the standard Gumbel distribution, with location 0 and scale 1.
    constexpr GumbelSampler() = default;

    /// @brief A sampler with the given location and scale.
    ///
    /// @param location The location, a in the C++ standard.
    /// @param scale The scale, b in the C++ standard.
    /// @pre scale > 0. Debug builds assert this.
    MMJ_NUMERICS_HD explicit constexpr GumbelSampler(float location, float scale = 1.0f) noexcept : GumbelSampler(GumbelParams{location, scale}) {}

    /// @brief A sampler with the given parameters.
    ///
    /// @param params The location and the scale.
    /// @pre params.scale > 0. Debug builds assert this.
    MMJ_NUMERICS_HD explicit constexpr GumbelSampler(GumbelParams params) noexcept : params_(params)
    {
        assert(params.scale > 0.0f);
    }

    /// @brief The location.
    /// @return The parameter `location`.
    MMJ_NUMERICS_HD constexpr float location() const noexcept { return params_.location; }

    /// @brief The scale.
    /// @return The parameter `scale`.
    MMJ_NUMERICS_HD constexpr float scale() const noexcept { return params_.scale; }

    /// @brief Both parameters.
    /// @return The location and the scale.
    MMJ_NUMERICS_HD constexpr GumbelParams params() const noexcept { return params_; }

    /// @brief Draws a variate from the standard Gumbel distribution, with location 0 and scale 1.
    ///
    /// It is static and needs no sampler object. Called on one, it still ignores the parameters. The canonical form is the one that
    /// transform::Gumbel gives.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @return A standard Gumbel variate.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD static float canonical(Generator&& next)
    {
        const std::uint32_t x = detail::draw(next);
        return transform::Gumbel::transform(x);
    }

    /// @brief Draws a Gumbel variate, μ + β · z for the z of canonical(next).
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @return A Gumbel variate with this sampler's parameters.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD float operator()(Generator&& next) const
    {
        const float z = canonical(next);
        return apply(params_, z);
    }

    /// @brief Draws a variate with other parameters, for this call only.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @param params The parameters to use in place of this sampler's own, which do not change.
    /// @return A Gumbel variate with the parameters `params`.
    /// @pre params.scale > 0. Debug builds assert this.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD float operator()(Generator&& next, GumbelParams params) const
    {
        return GumbelSampler(params)(next);
    }

    /// @brief Draws `Size` Gumbel variates.
    ///
    /// @tparam Size The number of variates, at least 1. It must be given: `sample<3>(next)`.
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly `Size` times.
    /// @return `Size` Gumbel variates with this sampler's parameters, independent if the values from `next` are.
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

    /// @brief Fills `out` with Gumbel variates, in blocks that the compiler can vectorise.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param out Where to write the variates. It can have any size, including 0.
    /// @param next The generator, called once for each variate. Its state must not overlap `out`.
    ///
    /// This does the same as `for (float& g : out) g = gumbel(next);` for a sampler `gumbel`, and gives the
    /// same results, except with `-ffast-math`. Only then can the logarithm be vectorised, and the vector one can
    /// differ in the last few bits. That evaluates every formula of transform::Gumbel for every sample, and chooses one.
    template <class Generator>
        requires RandomSource<Generator>
    void sample(std::span<float> out, Generator&& next) const
    {
        constexpr std::size_t block_size = 512;
        const GumbelParams params = params_; // a copy, which writing to `out` cannot change
        while (!out.empty())
        {
            const std::size_t n = std::min(out.size(), block_size);
            std::uint32_t xs[block_size];
            for (std::size_t i = 0; i < n; ++i)
                xs[i] = detail::draw(next);

            for (std::size_t i = 0; i < n; ++i)
            {
                const float z = transform::Gumbel::quantile<transform::detail::fast_log>(xs[i]);
                out[i] = apply(params, z);
            }

            out = out.subspan(n);
        }
    }

private:
    GumbelParams params_;

    /// The variate with the given parameters, from the standard one.
    MMJ_NUMERICS_HD static float apply(GumbelParams params, float z) noexcept { return params.location + params.scale * z; }
};

} // namespace mmj::numerics::sampling
