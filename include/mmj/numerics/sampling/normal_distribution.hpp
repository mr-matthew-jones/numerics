// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/normal_distribution.hpp
/// @file
/// @brief Pairs of normal variates from a generator of 32-bit pairs, by the polar method.
///
/// Takes a point of the unit disc from `disc.hpp` and scales it. The scale factor is a function of
/// the squared radius and comes from `mmj/numerics/distribution/normal_polar.hpp`. This file handles the
/// disc: the squared radius or its complement from exact integers, and the centre.
#pragma once

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../distribution/normal_polar.hpp"
#include "disc.hpp"

namespace mmj::numerics::sampling {

/// @brief Two independent standard normal variates.
///
/// Each variate has mean 0 and standard deviation σ = 1, so the radius √(x² + y²) is already in units
/// of σ: a pair at radius 3 is 3σ from the mode. The probability of a radius above r is e^(−r²/2).
/// So the 1σ circle, the unit circle of the output, holds 1 − e^(−1/2) ≈ 39% of the pairs. The familiar
/// 68% is for one variate within ±1σ. This circle is not the unit disc that the input point comes from.
struct NormalVariates
{
    float x; ///< The first variate.
    float y; ///< The second variate.
};

/// @brief How the polar method maps a point of the unit disc to a pair of normal variates.
///
/// Both give exactly the same distribution. They differ in where the structure of the input goes.
enum class PolarMapping
{
    /// The Marsaglia–Bray mapping: the rim of the disc maps to the mode and the centre to infinity.
    /// Uses `distribution::NormalPolarClassical`.
    Classical,
    /// The complementary mapping: the centre maps to the mode and the rim to infinity. It preserves
    /// the local structure of a low-discrepancy or blue-noise input around the origin much better.
    /// The recommended one. See https://observablehq.com/@workspace-zero/marsaglia-modified.
    /// Uses `distribution::NormalPolarModified`.
    Modified,
};

/// @brief A pair of independent standard normal variates by the polar method.
///
/// ```cpp
/// NormalVariates n = NormalDistributionSampler<PolarMapping::Modified>::sample(next);
/// // Without double:
/// NormalVariates f = NormalDistributionSampler<PolarMapping::Modified, float>::sample(next);
/// // Any number of variates, as a std::array<float, 3>:
/// auto [a, b, c] = NormalDistributionSampler<PolarMapping::Modified>::sample<3>(next);
/// // For a low-discrepancy or blue-noise generator: one pair in, one pair out, and no rejection.
/// using Structured = NormalDistributionSampler<PolarMapping::Modified, float, DiscMethod::Concentric>;
/// NormalVariates s = Structured::sample(next);
/// ```
///
/// @tparam Mapping The mapping from the disc. There is no default, so that each use shows which
///         one it relies on. With independent random input both are equally good. With a structured
///         generator, use `PolarMapping::Modified` together with `DiscMethod::Concentric`.
/// @tparam Real The type the scale factor is computed in, `double` or `float`. The result is
///         `float` either way. With `float`, only integers and `float` are used.
/// @tparam Method How sample() gets from the square to the disc. It does not affect transform().
///
/// **Structured generators.** The modified mapping keeps the structure around the mode, but rejection adds
/// an error at the rim of the disc, and the modified mapping sends the rim to the tail. So with rejection
/// the classical mapping can converge faster for a function that is large in the tail. The concentric
/// method has no such error. See `docs/distributions.md` for measurements.
///
/// **The tail.** With `DiscMethod::Concentric`, the largest radius of the modified mapping is
/// √(−2 ln 2⁻³¹) ≈ 6.56σ, because the radius comes from one 32-bit sample. A pair is beyond that
/// about once in 2³¹. With rejection it is ≈ 9.15σ, as described at transform().
template <PolarMapping Mapping, class Real = double, DiscMethod Method = DiscMethod::Rejection>
    requires std::same_as<Real, double> || std::same_as<Real, float>
class NormalDistributionSampler
{
public:
    /// @brief Scales a disc point to a pair of normal variates.
    ///
    /// @param p A point inside the unit disc. Debug builds assert p.valid().
    /// @pre For the classical mapping, p is not the exact centre (p.r2 ≠ 0). Debug builds assert
    ///      this.
    /// @return Two independent standard normal variates: p times a scale factor k, which depends
    ///         only on the squared radius u = r². Below, ū = 1 − u (`u_bar` in code).
    ///
    /// Accuracy is stated here for `Real = double`; `float` is described at the end.
    ///
    /// **Classical**, k = √(−2 ln u / u), from `distribution::NormalPolarClassical::scale(u)`.
    /// This is Marsaglia's method as published. The 1/√u in k cancels the length of p, which leaves a
    /// radius of √(−2 ln u) in the direction of p.
    ///
    /// - The centre is excluded because ln 0 is infinite. The next point out, u = 2⁻⁶², has the
    ///   largest radius, √(−2 ln 2⁻⁶²) ≈ 9.27σ.
    /// - The results are correctly rounded or very close to it, except within about 2⁻³⁰ of the
    ///   rim. There, rounding u to `double` matters, but the result is near 0 and its absolute error
    ///   is below 2 × 10⁻⁸.
    ///
    /// **Modified**, k = √(−2 ln ū / u), from
    /// `distribution::NormalPolarModified::scale_from_complement(u_bar)`. It leaves a radius of √(−2 ln ū).
    ///
    /// - ū is formed exactly in integers and rounded once, so the tail keeps its precision.
    /// - The centre maps to the origin, because k is finite there, √2.
    /// - The largest radius is √(−2 ln(3 · 2⁻⁶²)) ≈ 9.15σ, at the largest accepted u, 1 − 3 · 2⁻⁶².
    /// - The results are correctly rounded or very close to it over the whole disc.
    ///
    /// **In `float`**, both mappings start from the exact integer r² as before. u and ū are each
    /// formed exactly and rounded once to `float`, so neither tail loses precision. The classical
    /// mapping uses both, and the modified one needs only ū. The range and the treatment of the
    /// centre are the same as in `double`. Measured over 240 million random points, the error of each
    /// variate is about 0.5 ulp on average, and at most 3.8 ulp (classical) or 3.1 ulp (modified). It
    /// is no larger near the centre or the rim. This is with a `std::log(float)` accurate to 1 ulp.
    static NormalVariates transform(DiscSampler::Point p)
    {
        using namespace detail;
        assert(p.valid());
        if constexpr (Mapping == PolarMapping::Classical)
            assert(p.r2 != 0);

        Real k;
        if constexpr (std::is_same_v<Real, float>)
        {
            const float u_bar = fixed62::to_float(fixed62::one - p.r2);
            if constexpr (Mapping == PolarMapping::Classical)
                k = distribution::NormalPolarClassical::scale(fixed62::to_float(p.r2), u_bar) * fixed31::scale;
            else
                k = distribution::NormalPolarModified::scale_from_complement(u_bar) * fixed31::scale;
        }
        else if constexpr (Mapping == PolarMapping::Classical)
        {
            const double u = static_cast<double>(p.r2) * fixed62::scale;
            k = distribution::NormalPolarClassical::scale(u) * fixed31::scale;
        }
        else
        {
            const double u_bar = static_cast<double>(fixed62::one - p.r2) * fixed62::scale;
            k = distribution::NormalPolarModified::scale_from_complement(u_bar) * fixed31::scale;
        }
        return {static_cast<float>(static_cast<Real>(p.x) * k), static_cast<float>(static_cast<Real>(p.y) * k)};
    }

    /// @brief transform() of a disc point drawn from `next` by `Method`.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator.
    /// @return Two independent standard normal variates.
    ///
    /// With `DiscMethod::Concentric`, `next` is called exactly once. The rest describes rejection.
    ///
    /// The output is a fixed function of the accepted pair. Rejection skips candidates but draws no
    /// extra random bits, so a structured generator keeps its structure among the accepted points.
    ///
    /// The classical mapping skips the exact centre, which it would map to infinity.
    ///
    /// @warning As for DiscSampler::sample(), with rejection `next` must give a new pair on each call, or
    ///          this may never return.
    template <class Generator>
        requires std::invocable<Generator&>
    static NormalVariates sample(Generator&& next)
    {
        for (;;)
        {
            const DiscSampler::Point p = DiscSampler::sample<Method, Real>(next);
            if (Mapping == PolarMapping::Classical && p.r2 == 0)
                continue;
            return transform(p);
        }
    }

    /// @brief Draws `Size` normal variates, so that the caller need not handle them in pairs.
    ///
    /// @tparam Size The number of variates, at least 1. It must be given: `sample<3>(next)`.
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator.
    /// @return `Size` standard normal variates, independent if the pairs from `next` are.
    ///
    /// The array holds the x and y of successive sample(next) results, in that order. If `Size` is odd,
    /// the last y is dropped. Nothing is kept between calls, so `sample<1>` costs as much as
    /// `sample<2>`.
    ///
    /// Each two variates use one accepted pair. With a structured generator, a `Size` above 2 therefore
    /// uses several of its points, and the structure is kept within each pair, not across the array.
    ///
    /// @warning As for DiscSampler::sample(), with rejection `next` must give a new pair on each call, or
    ///          this may never return.
    template <std::size_t Size, class Generator>
        requires (Size > 0) && std::invocable<Generator&>
    static std::array<float, Size> sample(Generator&& next)
    {
        std::array<float, Size> variates;
        for (std::size_t i = 0; i < Size; i += 2)
        {
            const NormalVariates n = sample(next);
            variates[i] = n.x;
            if (i + 1 < Size)
                variates[i + 1] = n.y;
        }
        return variates;
    }
};

} // namespace mmj::numerics::sampling
