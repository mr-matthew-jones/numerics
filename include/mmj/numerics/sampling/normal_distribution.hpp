// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/normal_distribution.hpp
/// @file
/// @brief Standard normal variates from a generator of 32-bit pairs, by a choice of methods.
///
/// Include this for normal variates. The formulas are in `mmj/numerics/distribution/normal.hpp`
/// and `normal_polar_scale.hpp`. The polar methods work on a point of the unit disc, from `disc.hpp`, and this
/// file handles that step.
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "../detail/host_device.hpp"
#include "../distribution/detail/conversion.hpp"
#include "../distribution/normal.hpp"
#include "../distribution/normal_polar_scale.hpp"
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

/// @brief How NormalDistributionSampler turns uniform samples into normal variates.
///
/// Every method gives the same distribution, takes the same generator and returns the same type, so
/// changing it is a one-word change. They differ in speed, in how far the tail reaches, and in how well they
/// keep the structure of a generator whose points are not independent, such as a low-discrepancy (Sobol)
/// or blue-noise sequence.
///
/// | Method | Use it for | Pairs drawn | Tail reaches |
/// |---|---|---|---|
/// | `InverseCdf`, the default | Any generator. The best choice for a structured one | 1 | 6.34σ per variate |
/// | `PolarModified` | Independent random samples, or a longer tail | 1.27 on average | radius 9.15σ |
/// | `PolarClassical` | The same. This is the textbook polar method | 1.27 on average | radius 9.27σ |
/// | `ConcentricModified` | Structured points through the disc | 1 | radius 6.56σ |
/// | `ConcentricClassical` | Comparison with `ConcentricModified` | 1 | radius 9.27σ |
enum class NormalMethod
{
    /// The inverse of the distribution function, applied to each uniform sample separately. x depends only on
    /// the first sample of the pair and y only on the second, so each keeps its own stratification, and
    /// neighbouring points stay neighbours. Uses `distribution::Normal`.
    InverseCdf,
    /// The polar method with rejection, where the centre of the disc maps to the mode. With independent
    /// samples it is as good as any. With structured points, rejection adds an error in the tail.
    /// See https://observablehq.com/@workspace-zero/marsaglia-modified.
    /// Uses `distribution::NormalPolarScaleModified`.
    PolarModified,
    /// The Marsaglia–Bray polar method with rejection. The rim of the disc maps to the mode, which destroys
    /// the spacing of structured points there. Uses `distribution::NormalPolarScaleClassical`.
    PolarClassical,
    /// PolarModified with Shirley and Chiu's concentric map from the square to the disc, instead of
    /// rejection. See DiscMethod::Concentric. The best of the disc methods for structured points.
    ConcentricModified,
    /// PolarClassical with the concentric map instead of rejection. It has no error from rejection, but still
    /// destroys the spacing of structured points around the mode.
    ConcentricClassical,
};

/// @brief Standard normal variates from a generator of pairs of 32-bit samples.
///
/// ```cpp
/// using Sampler = NormalDistributionSampler<>;         // the default method, for any generator
/// NormalVariates n = Sampler::sample(next);            // a pair, n.x and n.y
/// auto [a, b, c]   = Sampler::sample<3>(next);         // any number, as a std::array<float, 3>
///
/// std::vector<NormalVariates> many(1000);
/// Sampler::sample(many, next);                         // many pairs at once, which can be much faster
///
/// // Another method, and without double:
/// using Polar = NormalDistributionSampler<NormalMethod::PolarModified, float>;
/// NormalVariates p = Polar::sample(next);
/// ```
///
/// @tparam Method How the variates are made. The default suits every generator.
/// @tparam Real The type of the arithmetic, `double` or `float`. The result is `float` either way. With
///         `float`, only integers and `float` are used.
///
/// **Structured points.** Each call of `next` is one 2D point, and gives one pair of variates. The structure is
/// kept within each pair. For a point with more dimensions, apply `distribution::Normal` to
/// each coordinate instead.
template <NormalMethod Method = NormalMethod::InverseCdf, class Real = double>
    requires std::same_as<Real, double> || std::same_as<Real, float>
class NormalDistributionSampler
{
    static constexpr bool classical = Method == NormalMethod::PolarClassical || Method == NormalMethod::ConcentricClassical;
    static constexpr bool concentric = Method == NormalMethod::ConcentricModified || Method == NormalMethod::ConcentricClassical;

public:
    /// @brief The mapping step of the polar methods: scales a disc point to a pair of normal variates.
    ///
    /// Most code needs only sample(). This is for mapping one disc point in several ways, and does not exist for
    /// `NormalMethod::InverseCdf`, which has no disc. Only the mapping matters here: the
    /// `Concentric` methods give the same results as the `Polar` ones.
    ///
    /// @param p A point inside the unit disc. Debug builds assert p.valid().
    /// @pre For the classical mapping, p is not the exact centre (p.r2 ≠ 0). Debug builds assert
    ///      this.
    /// @return Two independent standard normal variates: p times a scale factor k, which depends
    ///         only on the squared radius u = r². Below, ū = 1 − u (`u_bar` in code).
    ///
    /// Accuracy is stated here for `Real = double`; `float` is described at the end.
    ///
    /// **Classical**, k = √(−2 ln u / u), from `distribution::NormalPolarScaleClassical::scale(u)`.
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
    /// `distribution::NormalPolarScaleModified::scale_from_complement(u_bar)`. It leaves a radius of √(−2 ln ū).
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
    MMJ_NUMERICS_HD static NormalVariates transform(DiscSampler::Point p)
        requires(Method != NormalMethod::InverseCdf)
    {
        return map<false>(p);
    }

    /// @brief Draws one pair of normal variates.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator.
    /// @return Two standard normal variates, independent if the samples from `next` are.
    ///
    /// The output is a fixed function of one pair from `next`, with no extra random bits.
    ///
    /// - `InverseCdf` and the `Concentric` methods call `next` exactly once.
    /// - The `Polar` methods call it until a pair is accepted. `PolarClassical` also skips the exact centre of
    ///   the disc, which it would map to infinity.
    ///
    /// @warning For the `Polar` methods, `next` must give a new pair on each call, or this may never return.
    ///          See DiscSampler::sample().
    template <class Generator>
        requires std::invocable<Generator&>
    MMJ_NUMERICS_HD static NormalVariates sample(Generator&& next)
    {
        if constexpr (Method == NormalMethod::InverseCdf)
        {
            auto [a, b] = next();
            using distribution::Normal;
            return {Normal::quantile<Real>(static_cast<std::uint32_t>(a)),
                    Normal::quantile<Real>(static_cast<std::uint32_t>(b))};
        }
        else if constexpr (concentric)
        {
            return transform(DiscSampler::sample<DiscMethod::Concentric, Real>(next));
        }
        else
        {
            for (;;)
            {
                const DiscSampler::Point p = DiscSampler::sample(next);
                if constexpr (classical)
                    if (p.r2 == 0)
                        continue;
                return transform(p);
            }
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
    /// Each two variates use one point. With a structured generator, a `Size` above 2 therefore
    /// uses several of its points, and the structure is kept within each pair, not across the array.
    ///
    /// @warning For the polar methods, `next` must give a new pair on each call, or this may never return.
    template <std::size_t Size, class Generator>
        requires (Size > 0) && std::invocable<Generator&>
    MMJ_NUMERICS_HD static std::array<float, Size> sample(Generator&& next)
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
    /// variates, the largest error of the `Polar` methods in `float` was 7.6 ulp (classical) and 6.5 ulp (modified),
    /// and in `double` the results were still correctly rounded or very close to it.
    ///
    /// Each block draws its points, then maps them. The `Polar` methods drop the rejected candidates in between,
    /// without a branch. A block never has more candidates than there are pairs still to fill, so none is drawn and wasted.
    /// The last few pairs, fewer than 8, are drawn one at a time, because a short block is slower than that.
    ///
    /// How much faster it is depends on the build and on `next`:
    ///
    /// - The mapping is vectorised only with `-ffast-math`, because of the logarithm. `Real = float` gains most. For
    ///   `InverseCdf`, that evaluates both of its formulas for every sample and chooses one: see
    ///   distribution::Normal::quantile().
    /// - The drawing is vectorised only if the compiler can inline `next` and each result comes from a counter,
    ///   as with SplitMix64. A generator where each state depends on the one before, such as
    ///   `std::mt19937`, still works but is called one pair at a time.
    ///
    /// @warning For the `Polar` methods, `next` must give a new pair on each call, or this may never return.
    template <class Generator>
        requires std::invocable<Generator&>
    static void sample(std::span<NormalVariates> out, Generator&& next)
    {
        while (out.size() >= detail::min_block_size)
        {
            const std::size_t n = std::min(out.size(), detail::block_size);
            std::size_t kept = n;
            if constexpr (Method == NormalMethod::InverseCdf || concentric)
            {
                std::uint32_t as[detail::block_size], bs[detail::block_size];
                for (std::size_t i = 0; i < n; ++i)
                {
                    auto [a, b] = next();
                    as[i] = static_cast<std::uint32_t>(a);
                    bs[i] = static_cast<std::uint32_t>(b);
                }
                map_pairs(as, bs, out.data(), n);
            }
            else
            {
                DiscSampler::Point points[detail::block_size];
                kept = detail::draw_block<classical>(next, points, n);
                for (std::size_t i = 0; i < kept; ++i)
                    out[i] = map<distribution::detail::vector_log>(points[i]);
            }
            out = out.subspan(kept);
        }
        for (NormalVariates& n : out)
            n = sample(next);
    }

private:
    /// The methods that give a pair of variates for every pair of samples, for a block of them.
    static void map_pairs(const std::uint32_t* as, const std::uint32_t* bs, NormalVariates* out, std::size_t n)
    {
        if constexpr (Method == NormalMethod::InverseCdf)
        {
            constexpr bool branch_free =
                std::is_same_v<Real, float> ? distribution::detail::fast_log : distribution::detail::fast_log_double;
            using distribution::Normal;
            for (std::size_t i = 0; i < n; ++i)
                out[i] = {Normal::quantile<Real, branch_free>(as[i]),
                          Normal::quantile<Real, branch_free>(bs[i])};
        }
        else
        {
            DiscSampler::Point points[detail::block_size];
            if constexpr (std::is_same_v<Real, float>)
            {
                for (std::size_t i = 0; i < n; ++i)
                    points[i] = DiscSampler::concentric<float>(as[i], bs[i]);
            }
            else
            {
                // Clang 18 can call the wrong vector sine and cosine here: see distribution::detail::fast_log_double.
#if defined(__clang__) && defined(__x86_64__) && !defined(__AVX2__)
#pragma clang loop vectorize(disable)
#endif
                for (std::size_t i = 0; i < n; ++i)
                    points[i] = DiscSampler::concentric<double>(as[i], bs[i]);
            }
            for (std::size_t i = 0; i < n; ++i)
                out[i] = map<distribution::detail::vector_log>(points[i]);
        }
    }

    /// transform(), with the integer conversions in the form that `Vector` selects: see fixed62::to_real().
    /// Only the batch uses the vector form, because it is slower for a single point.
    template <bool Vector>
    MMJ_NUMERICS_HD static NormalVariates map(DiscSampler::Point p)
    {
        using namespace detail;
        assert(p.valid());
        if constexpr (classical)
            assert(p.r2 != 0);

        Real k;
        if constexpr (std::is_same_v<Real, float>)
        {
            const float u_bar = fixed62::to_real<float, Vector>(fixed62::one - p.r2);
            if constexpr (classical)
                k = distribution::NormalPolarScaleClassical::scale(fixed62::to_real<float, Vector>(p.r2), u_bar) * fixed31::scale;
            else
                k = distribution::NormalPolarScaleModified::scale_from_complement(u_bar) * fixed31::scale;
        }
        else if constexpr (classical)
        {
            const double u = fixed62::to_real<double, Vector>(p.r2);
            k = distribution::NormalPolarScaleClassical::scale(u) * fixed31::scale;
        }
        else
        {
            const double u_bar = fixed62::to_real<double, Vector>(fixed62::one - p.r2);
            k = distribution::NormalPolarScaleModified::scale_from_complement(u_bar) * fixed31::scale;
        }
        return {static_cast<float>(static_cast<Real>(p.x) * k), static_cast<float>(static_cast<Real>(p.y) * k)};
    }
};

} // namespace mmj::numerics::sampling
