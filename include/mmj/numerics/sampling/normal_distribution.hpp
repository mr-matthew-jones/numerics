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

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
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
/// // Many pairs at once, which can be several times faster:
/// std::vector<NormalVariates> many(1000);
/// NormalDistributionSampler<PolarMapping::Modified, float>::sample(many, next);
/// ```
///
/// @tparam Mapping The mapping from the disc. There is no default, so that each use shows which
///         one it relies on. Use `PolarMapping::Modified` unless you need the classical one.
/// @tparam Real The type the scale factor is computed in, `double` or `float`. The result is
///         `float` either way. With `float`, only integers and `float` are used.
template <PolarMapping Mapping, class Real = double>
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
    static NormalVariates transform(DiscSampler::Point p) { return map<false>(p); }

    /// @brief transform() of the first usable candidate from `next` inside the unit disc.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator.
    /// @return Two independent standard normal variates.
    ///
    /// The output is a fixed function of the accepted pair. Rejection skips candidates but draws no
    /// extra random bits, so a structured generator keeps its structure among the accepted points.
    ///
    /// The classical mapping skips the exact centre, which it would map to infinity.
    ///
    /// @warning As for DiscSampler::sample(), `next` must give a new pair on each call, or this may
    ///          never return.
    template <class Generator>
        requires std::invocable<Generator&>
    static NormalVariates sample(Generator&& next)
    {
        for (;;)
        {
            const DiscSampler::Point p = DiscSampler::sample(next);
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
    /// @warning As for DiscSampler::sample(), `next` must give a new pair on each call, or this may
    ///          never return.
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

    /// @brief Fills `out` with pairs of normal variates, in blocks that the compiler can vectorise.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param out Where to write the pairs. It can have any size, including 0.
    /// @param next The generator. Its state must not overlap `out`.
    ///
    /// This does the same as `for (auto& n : out) n = sample(next);`. The pairs come from the same candidates
    /// in the same order, and `next` is called exactly as many times, so the two can be mixed freely. The
    /// results are identical too, except with `-ffast-math`, where the vector logarithm can differ
    /// from the scalar one in the last few bits. Measured there with GCC 13 and glibc 2.39 over 40 million
    /// variates, the largest error in `float` was 7.6 ulp (classical) and 6.5 ulp (modified), and in
    /// `double` the results were still correctly rounded or very close to it.
    ///
    /// Each block draws its candidates, then drops the rejected ones without a branch, then maps the rest.
    /// A block never has more candidates than there are pairs still to fill, so none is drawn and wasted.
    /// The last few pairs, fewer than 8, are drawn one at a time, because a short block is slower than that.
    ///
    /// How much faster it is depends on the build and on `next`:
    ///
    /// - The mapping is vectorised only with `-ffast-math`, because of the logarithm. `Real = float` gains most.
    /// - The drawing is vectorised only if the compiler can inline `next` and each result comes from a counter,
    ///   as with SplitMix64. A generator where each state depends on the one before, such as
    ///   `std::mt19937`, still works but is called one pair at a time.
    ///
    /// @warning As for DiscSampler::sample(), `next` must give a new pair on each call, or this may
    ///          never return.
    template <class Generator>
        requires std::invocable<Generator&>
    static void sample(std::span<NormalVariates> out, Generator&& next)
    {
        DiscSampler::Point points[detail::block_size];
        while (out.size() >= detail::min_block_size)
        {
            const std::size_t n = std::min(out.size(), detail::block_size);
            const std::size_t kept = detail::draw_block<Mapping == PolarMapping::Classical>(next, points, n);
            for (std::size_t i = 0; i < kept; ++i)
                out[i] = map<distribution::detail::vector_log>(points[i]);
            out = out.subspan(kept);
        }
        for (NormalVariates& n : out)
            n = sample(next);
    }

private:
    /// transform(), with the integer conversions in the form that `Vector` selects: see fixed62::to_real().
    /// Only the batch uses the vector form, because it is slower for a single point.
    template <bool Vector>
    static NormalVariates map(DiscSampler::Point p)
    {
        using namespace detail;
        assert(p.valid());
        if constexpr (Mapping == PolarMapping::Classical)
            assert(p.r2 != 0);

        Real k;
        if constexpr (std::is_same_v<Real, float>)
        {
            const float u_bar = fixed62::to_real<float, Vector>(fixed62::one - p.r2);
            if constexpr (Mapping == PolarMapping::Classical)
                k = distribution::NormalPolarClassical::scale(fixed62::to_real<float, Vector>(p.r2), u_bar) * fixed31::scale;
            else
                k = distribution::NormalPolarModified::scale_from_complement(u_bar) * fixed31::scale;
        }
        else if constexpr (Mapping == PolarMapping::Classical)
        {
            const double u = fixed62::to_real<double, Vector>(p.r2);
            k = distribution::NormalPolarClassical::scale(u) * fixed31::scale;
        }
        else
        {
            const double u_bar = fixed62::to_real<double, Vector>(fixed62::one - p.r2);
            k = distribution::NormalPolarModified::scale_from_complement(u_bar) * fixed31::scale;
        }
        return {static_cast<float>(static_cast<Real>(p.x) * k), static_cast<float>(static_cast<Real>(p.y) * k)};
    }
};

} // namespace mmj::numerics::sampling
