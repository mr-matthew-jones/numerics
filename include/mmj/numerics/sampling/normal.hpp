// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/normal.hpp
/// @file
/// @brief Normal variates from a source of random 32-bit values, with any mean and standard deviation.
///
/// NormalSampler gives one variate at a time, NormalSampler2D gives a 2D point, by a choice of methods, and NormalSampler3D gives a 3D point. The formulas are in `mmj/numerics/transform/normal.hpp`
/// and `normal_polar_scale.hpp`. The polar methods work on a point of the unit disc, from `disc.hpp`, and this
/// file handles that step.
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "../detail/host_device.hpp"
#include "../transform/detail/conversion.hpp"
#include "../transform/normal.hpp"
#include "../transform/normal_polar_scale.hpp"
#include "disc.hpp"
#include "random_source.hpp"

namespace mmj::numerics::sampling {

/// @brief The parameters of a normal distribution. The defaults give the standard one.
struct NormalParams
{
    float mean = 0.0f;   ///< The mean, μ.
    float stddev = 1.0f; ///< The standard deviation, σ. At least 0; with 0, every variate is the mean.

    /// @brief Whether both parameters are the same.
    friend constexpr bool operator==(const NormalParams&, const NormalParams&) = default;
};

namespace detail {

/// The variate with the given parameters, from the standard one.
MMJ_NUMERICS_HD inline float scale_and_shift(NormalParams params, float z) noexcept
{
    return params.mean + params.stddev * z;
}

/// The square root, or 0 for a value that rounding made negative.
template <class Real>
MMJ_NUMERICS_HD inline Real root_or_zero(Real v) noexcept
{
    return v > 0 ? std::sqrt(v) : Real(0);
}

/// An element below the diagonal of a Cholesky factor, from what is left of the covariance after the earlier columns. The exact
/// one is covariance / pivot. It is limited to ±spread, the square root of the variance left in its row, because rounding can
/// make it larger when the pivot is near 0. It is 0 if the pivot is. That leaves no negative variance for the next pivot.
///
/// @param scale The product of the two standard deviations, which the error that is allowed is relative to. Rounding a singular matrix to
///        `float`, by 2⁻²⁴, can change what is left for a later element by about the square root of that.
template <class Real>
MMJ_NUMERICS_HD inline Real below_pivot(Real covariance, Real pivot, Real spread, [[maybe_unused]] Real scale) noexcept
{
    const Real most = pivot * spread;
    const Real element = !(pivot > 0) ? Real(0) : covariance >= most ? spread : covariance <= -most ? -spread : covariance / pivot;
    assert(std::abs(covariance - pivot * element) <= Real(1e-3) * scale && "the covariance must be positive semidefinite");
    return element;
}

/// A row of a matrix, for working out its triangular form.
template <class Real>
struct Row
{
    Real x, y, z;
};

template <class Real>
MMJ_NUMERICS_HD inline Real dot(Row<Real> a, Row<Real> b) noexcept
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

/// a − k·b.
template <class Real>
MMJ_NUMERICS_HD inline Row<Real> subtract(Row<Real> a, Real k, Row<Real> b) noexcept
{
    return {a.x - k * b.x, a.y - k * b.y, a.z - k * b.z};
}

/// Scales a row to length 1, and returns the length it had. A row of zeros stays as it is. Dividing by the largest element first keeps the squares in range.
template <class Real>
MMJ_NUMERICS_HD inline Real normalise(Row<Real>& r) noexcept
{
    const Real ax = std::abs(r.x), ay = std::abs(r.y), az = std::abs(r.z);
    const Real xy = ax > ay ? ax : ay, largest = xy > az ? xy : az;
    if (!(largest > 0))
        return 0;
    r = {r.x / largest, r.y / largest, r.z / largest};
    const Real length = std::sqrt(dot(r, r));
    r = {r.x / length, r.y / length, r.z / length};
    return largest * length;
}

/// Which form of transform::Normal::quantile() suits a loop over many inputs.
template <class Real>
inline constexpr bool branch_free = std::is_same_v<Real, float> ? transform::detail::fast_log : transform::detail::fast_log_double;

} // namespace detail

/// @brief Normal variates from a source of random 32-bit values, one for each value.
///
/// ```cpp
/// std::mt19937 next;                                // or any other RandomSource
/// NormalSampler<> normal{5.0f, 2.0f};               // mean 5, standard deviation 2
/// float n = normal(next);
/// float m = normal(next, {0.0f, 3.0f});             // other parameters, for this call only
/// float z = NormalSampler<>::canonical(next);       // mean 0, standard deviation 1; needs no object
/// auto [a, b, c] = normal.sample<3>(next);          // any number, as a std::array<float, 3>
///
/// std::vector<float> many(1000);
/// normal.sample(many, next);                        // many at once
/// ```
///
/// Each variate is a fixed function of one value from `next`, by transform::Normal, and none is rejected. So
/// the structure of a low-discrepancy or blue-noise generator is kept, and nothing is wasted. The polar methods, which make two
/// variates at once, are in NormalSampler2D.
///
/// **Parameters.** They work as in `std::normal_distribution<float>`, and default to mean 0 and standard deviation 1.
/// Each variate is mean + stddev · z, where z is the standard variate rounded to `float`. So the parameters cost one
/// multiplication and one addition, and with the defaults the result is z itself. The accuracy and the reach
/// of the tail, 6.34σ, are stated for z. The multiplication and addition round again, relative to the larger of their two terms.
///
/// Unlike the standard class, a sampler keeps nothing but its parameters between calls. So every member that draws is `const`,
/// and one object can be shared between threads that have their own generators.
///
/// @tparam Real The type of the arithmetic, `double` or `float`. The result is `float` either way. With
///         `float`, only integers and `float` are used.
template <class Real = double>
    requires std::same_as<Real, double> || std::same_as<Real, float>
class NormalSampler
{
public:
    /// @brief A sampler of the standard normal distribution, with mean 0 and standard deviation 1.
    constexpr NormalSampler() = default;

    /// @brief A sampler with the given mean and standard deviation.
    ///
    /// @param mean The mean.
    /// @param stddev The standard deviation.
    /// @pre stddev ≥ 0. Debug builds assert this.
    MMJ_NUMERICS_HD explicit constexpr NormalSampler(float mean, float stddev = 1.0f) noexcept
        : NormalSampler(NormalParams{mean, stddev})
    {
    }

    /// @brief A sampler with the given parameters.
    ///
    /// @param params The mean and the standard deviation.
    /// @pre params.stddev ≥ 0. Debug builds assert this.
    MMJ_NUMERICS_HD explicit constexpr NormalSampler(NormalParams params) noexcept : params_(params)
    {
        assert(params.stddev >= 0.0f);
    }

    /// @brief The mean.
    /// @return The mean, μ.
    MMJ_NUMERICS_HD constexpr float mean() const noexcept { return params_.mean; }

    /// @brief The standard deviation.
    /// @return The standard deviation, σ.
    MMJ_NUMERICS_HD constexpr float stddev() const noexcept { return params_.stddev; }

    /// @brief Both parameters.
    /// @return The mean and the standard deviation.
    MMJ_NUMERICS_HD constexpr NormalParams params() const noexcept { return params_; }

    /// @brief Draws a variate from the standard normal distribution, with mean 0 and standard deviation 1.
    ///
    /// It is static and needs no sampler object. Called on one, it still ignores the parameters. The canonical form is the
    /// one that transform::Normal gives.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @return A standard normal variate.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD static float canonical(Generator&& next)
    {
        return transform::Normal::quantile<Real>(detail::draw(next));
    }

    /// @brief Draws a normal variate, mean + stddev · z for the z of canonical(next).
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @return A normal variate with this sampler's parameters.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD float operator()(Generator&& next) const
    {
        return detail::scale_and_shift(params_, canonical(next));
    }

    /// @brief Draws a variate with other parameters, for this call only.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly once.
    /// @param params The parameters to use in place of this sampler's own, which do not change.
    /// @return A normal variate with the parameters `params`.
    /// @pre params.stddev ≥ 0. Debug builds assert this.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD float operator()(Generator&& next, NormalParams params) const
    {
        return NormalSampler(params)(next);
    }

    /// @brief Draws `Size` normal variates.
    ///
    /// @tparam Size The number of variates, at least 1. It must be given: `sample<3>(next)`.
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly `Size` times.
    /// @return `Size` normal variates with this sampler's parameters, independent if the values from `next` are.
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

    /// @brief Fills `out` with normal variates, in blocks that the compiler can vectorise.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param out Where to write the variates. It can have any size, including 0.
    /// @param next The generator, called once for each variate. Its state must not overlap `out`.
    ///
    /// This does the same as `for (float& n : out) n = normal(next);` for a sampler `normal`, and gives the
    /// same results, except with `-ffast-math`. Only then can the logarithm be vectorised, and the vector one can
    /// differ in the last few bits. See NormalSampler2D for when the drawing is vectorised.
    template <class Generator>
        requires RandomSource<Generator>
    void sample(std::span<float> out, Generator&& next) const
    {
        constexpr std::size_t block_size = 512;
        const NormalParams params = params_; // a copy, which writing to `out` cannot change
        while (!out.empty())
        {
            const std::size_t n = std::min(out.size(), block_size);
            std::uint32_t xs[block_size];
            for (std::size_t i = 0; i < n; ++i)
                xs[i] = detail::draw(next);
            for (std::size_t i = 0; i < n; ++i)
                out[i] = detail::scale_and_shift(params, transform::Normal::quantile<Real, detail::branch_free<Real>>(xs[i]));
            out = out.subspan(n);
        }
    }

private:
    NormalParams params_;
};

/// @brief Two normal variates, which are a point of the 2D normal distribution. Also the mean of one.
///
/// With the default parameters, the variates are independent, each with mean 0 and standard deviation σ = 1, so the radius √(x² + y²) is
/// already in units of σ: a pair at radius 3 is 3σ from the mode. The probability of a radius above r is e^(−r²/2).
/// So the 1σ circle, the unit circle of the output, holds 1 − e^(−1/2) ≈ 39% of the pairs. The familiar
/// 68% is for one variate within ±1σ. This circle is not the unit disc that the input point comes from.
struct NormalVariates
{
    float x; ///< The first variate.
    float y; ///< The second variate.
};

/// @brief The covariance matrix of a 2D normal distribution. It is symmetric, so only the upper triangle is stored, row by row.
///
/// The diagonal holds the variances, σ² of each coordinate, not the standard deviations. xy is the covariance, ρ σx σy for a
/// correlation ρ between x and y. The defaults give the identity.
struct Covariance2D
{
    float xx = 1.0f; ///< The variance of x.
    float xy = 0.0f; ///< The covariance of x and y.
    float yy = 1.0f; ///< The variance of y.
};

/// @brief A lower-triangular matrix L, stored row by row, that gives the covariance L·Lᵀ. The defaults give the identity.
///
/// This is the Cholesky factor of the covariance. Use it with NormalSampler2D if you have it already, or to stretch and shear the standard
/// distribution directly. Any values are allowed.
struct CholeskyFactor2D
{
    float xx = 1.0f; ///< Row 1.
    float yx = 0.0f; ///< Row 2, column 1.
    float yy = 1.0f; ///< Row 2, column 2.

    /// @brief Whether all the elements are the same.
    friend constexpr bool operator==(const CholeskyFactor2D&, const CholeskyFactor2D&) = default;
};

/// @brief Any 2×2 matrix A, stored row by row, that carries the standard normal distribution to the one wanted. The defaults give the identity.
///
/// It is an active transform: it moves the points, and the axes stay as they are. The moved points have the covariance A·Aᵀ. The columns are where the
/// standard axes go, so (1, 0) moves to (xx, yx): see from_columns().
///
/// Any finite values are allowed. The columns can have any lengths and need not be perpendicular. The matrix can be singular, which puts all the points on a
/// line, and it can reflect.
///
/// @note NormalSampler2D gives the same distribution, but not the same points. It uses the triangular matrix L with L·Lᵀ = A·Aᵀ, so a standard point
///       goes to a different place than A would send it.
struct LinearTransform2D
{
    float xx = 1.0f; ///< Row 1, column 1.
    float xy = 0.0f; ///< Row 1, column 2.
    float yx = 0.0f; ///< Row 2, column 1.
    float yy = 1.0f; ///< Row 2, column 2.

    /// @brief The matrix with the given columns.
    ///
    /// @param x_axis Where the matrix moves (1, 0).
    /// @param y_axis Where it moves (0, 1).
    /// @return The matrix.
    MMJ_NUMERICS_HD static constexpr LinearTransform2D from_columns(NormalVariates x_axis, NormalVariates y_axis) noexcept
    {
        return {x_axis.x, y_axis.x, x_axis.y, y_axis.y};
    }

    /// @brief Whether all the elements are the same.
    friend constexpr bool operator==(const LinearTransform2D&, const LinearTransform2D&) = default;
};

/// @brief How NormalSampler2D turns uniform samples into normal variates.
///
/// Every method gives the same distribution, takes the same generator and returns the same type, so
/// changing it is a one-word change. They differ in speed, in how far the tail reaches, and in how well they
/// keep the structure of a generator whose points are not independent, such as a low-discrepancy (Sobol)
/// or blue-noise sequence.
///
/// | Method | Use it for | Points drawn | Tail reaches |
/// |---|---|---|---|
/// | `InverseCDF`, the default | Any generator. The best choice for a structured one | 1 | 6.34σ per variate |
/// | `PolarModified` | Independent random samples, or a longer tail | 1.27 on average | radius 9.15σ |
/// | `PolarClassical` | The same. This is the textbook polar method | 1.27 on average | radius 9.27σ |
/// | `ConcentricModified` | Structured points through the disc | 1 | radius 6.56σ |
/// | `ConcentricClassical` | Comparison with `ConcentricModified` | 1 | radius 9.27σ |
enum class NormalMethod
{
    /// The inverse of the distribution function, applied to each uniform sample separately. x depends only on
    /// the first sample and y only on the second, so each keeps its own stratification, and
    /// neighbouring points stay neighbours. Uses `transform::Normal`.
    InverseCDF,
    /// The polar method with rejection, where the centre of the disc maps to the mode. With independent
    /// samples it is as good as any. With structured points, rejection adds an error in the tail.
    /// See https://observablehq.com/@workspace-zero/marsaglia-modified.
    /// Uses `transform::NormalPolarScaleModified`.
    PolarModified,
    /// The Marsaglia polar method with rejection. The rim of the disc maps to the mode, which destroys
    /// the spacing of structured points there. Uses `transform::NormalPolarScaleClassical`.
    PolarClassical,
    /// PolarModified with Shirley and Chiu's concentric map from the square to the disc, instead of
    /// rejection. See DiscMethod::Concentric. The best of the disc methods for structured points.
    ConcentricModified,
    /// PolarClassical with the concentric map instead of rejection. It has no error from rejection, but still
    /// destroys the spacing of structured points around the mode.
    ConcentricClassical,
};

/// @brief Normal variates from a source of random 32-bit values, as 2D points, by a choice of methods, with an optional covariance.
///
/// Each result is a point of the 2D normal distribution. By default, x and y are independent and have the same standard deviation. With a
/// covariance, they can have different spreads and depend on each other, as for anisotropic pixel filters and 2D splats.
/// Every method can have one. Every count is of points.
/// The polar methods make two variates at once from a point of the disc, so they are here. For one variate at a time, use
/// NormalSampler, which wastes nothing.
///
/// ```cpp
/// std::mt19937 next;                                   // or any other RandomSource
/// NormalSampler2D<> normal{5.0f, 2.0f};                // mean 5, standard deviation 2; the default method
/// NormalVariates n = normal(next);                     // a point, n.x and n.y
/// NormalVariates m = normal(next, {0.0f, 3.0f});       // other parameters, for this call only
/// NormalVariates z = NormalSampler2D<>::canonical(next); // mean 0, standard deviation 1; no object needed
/// auto [a, b, c]   = normal.sample<3>(next);           // three points, as a std::array<NormalVariates, 3>
///
/// std::vector<NormalVariates> many(1000);
/// normal.sample(many, next);                           // 1000 points at once, which can be much faster
///
/// // Another method, and without double:
/// NormalSampler2D<NormalMethod::PolarModified, float> polar{5.0f, 2.0f};
/// NormalVariates p = polar(next);
///
/// NormalSampler2D<> around{{1.0f, 2.0f}, 0.5f};        // a mean for each coordinate, standard deviation 0.5
/// NormalSampler2D<> splat{{1.0f, 2.0f}, Covariance2D{.xx = 4.0f, .xy = 1.0f, .yy = 2.0f}};
/// NormalSampler2D<> moved{{1.0f, 2.0f}, LinearTransform2D::from_columns({2.0f, 1.0f}, {-0.5f, 1.0f})}; // the distribution that any matrix gives
/// NormalSampler2D<> same{splat.mean(), splat.cholesky_factor()}; // from the Cholesky factor, if you have it already
/// ```
///
/// **Parameters.** Without a covariance, they work as in `std::normal_distribution<float>`, and default to mean 0 and standard deviation 1.
/// Each variate is mean + stddev · z, where z is the standard variate rounded to `float`. So the parameters cost one
/// multiplication and one addition per variate, and with the defaults the result is z itself. The accuracy
/// and the reach of the tail are stated for z. The multiplication and addition round again, relative to the
/// larger of their two terms.
///
/// With a covariance, the point is mean + L·z, where z is the standard point and L the lower-triangular Cholesky factor of
/// the covariance, L·Lᵀ. The constructor works out L once, from the covariance
/// or from any matrix A that gives it as A·Aᵀ. Each point then costs three multiplications and three additions.
/// That is more than the two of each for a single standard deviation, but fewer than the four of each for applying A itself.
///
/// A sampler remembers whether it has a covariance, and a branch skips the matrix when it has
/// none. The branch goes the same way every time, so it is predicted, and the batch form takes it only once.
///
/// Unlike the standard class, a sampler keeps nothing but its parameters between calls. So every member that draws is `const`,
/// and one object can be shared between threads that have their own generators.
///
/// @tparam Method How the variates are made. The default suits every generator.
/// @tparam Real The type of the arithmetic, `double` or `float`. The result is `float` either way. With
///         `float`, only integers and `float` are used.
///
/// **Structured points.** Two calls of `next` are one input point, x and then y, and give one result. The structure
/// is kept within each result. A covariance is applied afterwards, so y then depends on both. For 3D points, use NormalSampler3D, and for more dimensions, NormalSampler for each coordinate.
template <NormalMethod Method = NormalMethod::InverseCDF, class Real = double>
    requires std::same_as<Real, double> || std::same_as<Real, float>
class NormalSampler2D
{
    static constexpr bool classical = Method == NormalMethod::PolarClassical || Method == NormalMethod::ConcentricClassical;
    static constexpr bool concentric = Method == NormalMethod::ConcentricModified || Method == NormalMethod::ConcentricClassical;

public:
    /// @brief A sampler of the standard normal distribution, with mean 0 and standard deviation 1.
    constexpr NormalSampler2D() = default;

    /// @brief A sampler with the given mean and standard deviation, the same for each coordinate.
    ///
    /// @param mean The mean of each coordinate.
    /// @param stddev The standard deviation of each coordinate.
    /// @pre stddev ≥ 0. Debug builds assert this.
    MMJ_NUMERICS_HD explicit constexpr NormalSampler2D(float mean, float stddev = 1.0f) noexcept
        : NormalSampler2D(NormalVariates{mean, mean}, stddev)
    {
    }

    /// @brief A sampler with the given parameters, the same for each coordinate.
    ///
    /// @param params The mean and the standard deviation.
    /// @pre params.stddev ≥ 0. Debug builds assert this.
    MMJ_NUMERICS_HD explicit constexpr NormalSampler2D(NormalParams params) noexcept : NormalSampler2D(params.mean, params.stddev) {}

    /// @brief A sampler with a mean for each coordinate, and the same standard deviation for both.
    ///
    /// @param mean The mean.
    /// @param stddev The standard deviation of each coordinate.
    /// @pre stddev ≥ 0. Debug builds assert this.
    MMJ_NUMERICS_HD constexpr NormalSampler2D(NormalVariates mean, float stddev) noexcept
        : mean_(mean), factor_{.xx = stddev, .yy = stddev}
    {
        assert(stddev >= 0.0f);
    }

    /// @brief A sampler with the given mean and covariance.
    ///
    /// This works out the Cholesky factor of the covariance, with square roots, so keep the sampler instead of making one for each point.
    ///
    /// @param mean The mean.
    /// @param covariance The covariance.
    /// @pre The covariance is positive semidefinite, allowing for rounding: xx ≥ 0, yy ≥ 0 and xy² ≤ xx · yy. Debug builds assert this.
    ///
    /// The covariance can be singular, with all the points on a line. Rounding its elements to `float` can then
    /// put the correlation just outside ±1, at any scale: with variances of 1 and 0.01f, a covariance of 0.1f makes it about 1.00000003.
    /// It is then reduced to ±1. The variances of x and y are always kept.
    MMJ_NUMERICS_HD NormalSampler2D(NormalVariates mean, Covariance2D covariance) noexcept
        : NormalSampler2D(mean, factorise(covariance))
    {
    }

    /// @brief A sampler with the given mean, and the covariance L·Lᵀ.
    ///
    /// @param mean The mean.
    /// @param factor The lower-triangular matrix L.
    MMJ_NUMERICS_HD constexpr NormalSampler2D(NormalVariates mean, CholeskyFactor2D factor) noexcept
        : mean_(mean), factor_(factor), has_covariance_(true)
    {
    }

    /// @brief A sampler with the distribution of mean + A·z, for any matrix A and the standard point z. The covariance is A·Aᵀ.
    ///
    /// This works out the lower-triangular matrix L with L·Lᵀ = A·Aᵀ, so keep the sampler instead of making one for each point. It works on the rows
    /// of A, without squaring it, so it is more precise than passing the covariance.
    ///
    /// @param mean The mean.
    /// @param transform The matrix A. Any finite values are allowed.
    ///
    /// The distribution is that of A, but the points are mean + L·z, not mean + A·z. With independent random numbers there is no difference. With
    /// structured points, the coordinates of the input do not follow the columns of A.
    MMJ_NUMERICS_HD NormalSampler2D(NormalVariates mean, LinearTransform2D transform) noexcept
        : NormalSampler2D(mean, triangular(transform))
    {
    }

    /// @brief The mean.
    /// @return The mean of each coordinate.
    MMJ_NUMERICS_HD constexpr NormalVariates mean() const noexcept { return mean_; }

    /// @brief The lower-triangular matrix L that is applied to the standard point.
    /// @return The Cholesky factor of the covariance. Without a covariance, it is the standard deviation times the identity.
    MMJ_NUMERICS_HD constexpr CholeskyFactor2D cholesky_factor() const noexcept { return factor_; }

    /// @brief Whether the sampler was made with a covariance, its factor or another matrix, so that it multiplies by the whole matrix.
    /// @return False if it was made with a standard deviation, or by default.
    MMJ_NUMERICS_HD constexpr bool has_covariance() const noexcept { return has_covariance_; }

    /// @brief The mapping step of the polar methods: scales a disc point to a pair of normal variates.
    ///
    /// This is always the standard distribution, whatever the parameters of a sampler: it is static, and does not
    /// see them.
    ///
    /// Most code needs only the call operator or canonical(). This is for mapping one disc point in several ways, and does not exist for
    /// `NormalMethod::InverseCDF`, which has no disc. Only the mapping matters here: the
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
    /// **Classical**, k = √(−2 ln u / u), from `transform::NormalPolarScaleClassical::scale(u)`.
    /// This is the radius scale factor of the Marsaglia polar method, as published. The 1/√u in k cancels the length of p, which leaves a
    /// radius of √(−2 ln u) in the direction of p.
    ///
    /// - The centre is excluded because ln 0 is infinite. The next point out, u = 2⁻⁶², has the
    ///   largest radius, √(−2 ln 2⁻⁶²) ≈ 9.27σ.
    /// - The results are correctly rounded or very close to it, except within about 2⁻³⁰ of the
    ///   rim. There, rounding u to `double` matters, but the result is near 0 and its absolute error
    ///   is below 2 × 10⁻⁸.
    ///
    /// **Modified**, k = √(−2 ln ū / u), from
    /// `transform::NormalPolarScaleModified::scale_from_complement(u_bar)`. It leaves a radius of √(−2 ln ū).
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
        requires(Method != NormalMethod::InverseCDF)
    {
        return map<false>(p);
    }

    /// @brief Draws one point from the standard normal distribution, with mean 0 and standard deviation 1.
    ///
    /// ```cpp
    /// NormalVariates z = NormalSampler2D<>::canonical(next);
    /// ```
    ///
    /// It is static and needs no sampler object. Called on one, it still ignores the parameters. The canonical form is the
    /// one that the classes in `mmj/numerics/transform/` give.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator.
    /// @return Two standard normal variates, independent if the samples from `next` are.
    ///
    /// The output is a fixed function of one point, two values from `next`, with no extra random bits.
    ///
    /// - `InverseCDF` and the `Concentric` methods call `next` exactly twice.
    /// - The `Polar` methods draw points until one is accepted. `PolarClassical` also skips the exact centre of
    ///   the disc, which it would map to infinity.
    ///
    /// @warning For the `Polar` methods, `next` must give new values on each call, or this may never return.
    ///          See DiscSampler::sample().
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD static NormalVariates canonical(Generator&& next)
    {
        if constexpr (Method == NormalMethod::InverseCDF)
        {
            using transform::Normal;
            const float x = Normal::quantile<Real>(detail::draw(next));
            const float y = Normal::quantile<Real>(detail::draw(next));
            return {x, y};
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

    /// @brief Draws one point, mean + L·z for the z of canonical(next).
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called as many times as canonical() calls it.
    /// @return A point with this sampler's parameters. Without a covariance, its variates are independent if the samples from `next` are.
    ///
    /// @warning For the `Polar` methods, `next` must give new values on each call, or this may never return.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD NormalVariates operator()(Generator&& next) const
    {
        const NormalVariates z = canonical(next);
        NormalVariates point;
        if (has_covariance_)
            apply_to<true>(point, z);
        else
            apply_to<false>(point, z);
        return point;
    }

    /// @brief Draws one point with another mean and standard deviation, the same for each coordinate, for this call only.
    ///
    /// For another covariance, make another sampler, so that the matrix is factored only once.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator.
    /// @param params The parameters to use in place of this sampler's own, and of its covariance, which do not change.
    /// @return Two normal variates with the parameters `params`, independent if the samples from `next` are.
    /// @pre params.stddev ≥ 0. Debug builds assert this.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD NormalVariates operator()(Generator&& next, NormalParams params) const
    {
        return NormalSampler2D(params)(next);
    }

    /// @brief Draws `Size` points.
    ///
    /// @tparam Size The number of points, at least 1. It must be given: `sample<3>(next)`.
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator.
    /// @return `Size` points with this sampler's parameters. They are the results of successive single draws, in that order.
    ///
    /// @warning For the `Polar` methods, `next` must give new values on each call, or this may never return.
    template <std::size_t Size, class Generator>
        requires (Size > 0) && RandomSource<Generator>
    MMJ_NUMERICS_HD std::array<NormalVariates, Size> sample(Generator&& next) const
    {
        std::array<NormalVariates, Size> points;
        for (std::size_t i = 0; i < Size; ++i)
            points[i] = (*this)(next);
        return points;
    }

    /// @brief Fills `out` with 2D points, in blocks that the compiler can vectorise.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param out Where to write the points. It can have any size, including 0.
    /// @param next The generator. Its state must not overlap `out`.
    ///
    /// This does the same as `for (auto& n : out) n = normal(next);` for a sampler `normal`. The pairs come from the same candidates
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
    ///   `InverseCDF`, that evaluates both of its formulas for every sample and chooses one: see
    ///   transform::Normal::quantile().
    /// - The drawing is vectorised only if the compiler can inline `next` and each result comes from a counter,
    ///   as with SplitMix64. A generator where each state depends on the one before, such as
    ///   `std::mt19937`, still works but is called one value at a time.
    ///
    /// @warning For the `Polar` methods, `next` must give new values on each call, or this may never return.
    template <class Generator>
        requires RandomSource<Generator>
    void sample(std::span<NormalVariates> out, Generator&& next) const
    {
        if (has_covariance_)
            fill<true>(*this, out, next);
        else
            fill<false>(*this, out, next);
    }

private:
    NormalVariates mean_{0.0f, 0.0f};
    CholeskyFactor2D factor_{};   // the standard deviation times the identity, without a covariance
    bool has_covariance_ = false; // whether to use more than one element of factor_

    /// The batch, with or without a covariance. The sampler is a copy, which writing to `out` cannot change.
    template <bool Covariance, class Generator>
    static void fill(const NormalSampler2D self, std::span<NormalVariates> out, Generator& next)
    {
        while (out.size() >= detail::min_block_size)
        {
            const std::size_t n = std::min(out.size(), detail::block_size);
            std::size_t kept = n;
            if constexpr (Method == NormalMethod::InverseCDF || concentric)
            {
                std::uint32_t as[detail::block_size], bs[detail::block_size];
                for (std::size_t i = 0; i < n; ++i)
                {
                    as[i] = detail::draw(next);
                    bs[i] = detail::draw(next);
                }
                map_pairs<Covariance>(self, as, bs, out.data(), n);
            }
            else
            {
                DiscSampler::Point points[detail::block_size];
                kept = detail::draw_block<classical>(next, points, n);
                map_points<Covariance>(self, points, out.data(), kept);
            }
            out = out.subspan(kept);
        }
        // As for the concentric points in map_pairs().
#if defined(__clang__) && defined(__x86_64__) && !defined(__AVX2__)
#pragma clang loop vectorize(disable)
#endif
        for (NormalVariates& n : out)
            self.template apply_to<Covariance>(n, canonical(next));
    }

    /// The point for the standard one z. Clang 18 vectorises the loops of the batch only if each field is written on its own.
    template <bool Covariance>
    MMJ_NUMERICS_HD void apply_to(NormalVariates& out, const NormalVariates& z) const noexcept
    {
        if constexpr (Covariance)
        {
            out.x = mean_.x + factor_.xx * z.x;
            out.y = mean_.y + factor_.yx * z.x + factor_.yy * z.y;
        }
        else
        {
            const float stddev = factor_.xx;
            out.x = detail::scale_and_shift({mean_.x, stddev}, z.x);
            out.y = detail::scale_and_shift({mean_.y, stddev}, z.y);
        }
    }

    /// The Cholesky factor of the covariance.
    MMJ_NUMERICS_HD static CholeskyFactor2D factorise(Covariance2D c) noexcept
    {
        assert(c.xx >= 0.0f && c.yy >= 0.0f);
        using detail::below_pivot, detail::root_or_zero;
        const Real sx = root_or_zero(Real(c.xx)), sy = root_or_zero(Real(c.yy));
        const Real yx = below_pivot(Real(c.xy), sx, sy, sx * sy);
        const Real yy = root_or_zero((sy - yx) * (sy + yx));
        return {static_cast<float>(sx), static_cast<float>(yx), static_cast<float>(yy)};
    }

    /// The lower-triangular matrix L with L·Lᵀ = A·Aᵀ. See NormalSampler3D::triangular().
    MMJ_NUMERICS_HD static CholeskyFactor2D triangular(LinearTransform2D a) noexcept
    {
        detail::Row<Real> x{a.xx, a.xy, 0}, y{a.yx, a.yy, 0};
        const Real xx = detail::normalise(x);
        const Real yx = detail::dot(y, x);
        y = detail::subtract(y, yx, x);
        const Real yy = detail::normalise(y);
        return {static_cast<float>(xx), static_cast<float>(yx), static_cast<float>(yy)};
    }

    /// The mapping of a block of disc points.
    template <bool Covariance>
    static void map_points(const NormalSampler2D self, const DiscSampler::Point* points, NormalVariates* out, std::size_t n)
    {
        if constexpr (std::is_same_v<Real, float>)
        {
            for (std::size_t i = 0; i < n; ++i)
                self.template apply_to<Covariance>(out[i], map<transform::detail::vector_log>(points[i]));
        }
        else
        {
            // In two loops. In one, the arithmetic in float can make Clang 18 take four values at a time, and then it calls the wrong vector
            // logarithm: see transform::detail::fast_log_double.
            NormalVariates zs[detail::block_size];
            for (std::size_t i = 0; i < n; ++i)
            {
                const NormalVariates z = map<transform::detail::vector_log>(points[i]);
                zs[i].x = z.x;
                zs[i].y = z.y;
            }
            for (std::size_t i = 0; i < n; ++i)
                self.template apply_to<Covariance>(out[i], zs[i]);
        }
    }

    /// Copies a point, for the loops of the batch. GCC 13 vectorises the concentric map here only if each field is written on its own.
    /// Clang 18 vectorises both forms, but with AVX-512 the plain copy was about 10% faster.
    static void store(DiscSampler::Point& out, const DiscSampler::Point& p) noexcept
    {
#ifdef __clang__
        out = p;
#else
        out.x = p.x;
        out.y = p.y;
        out.r2 = p.r2;
#endif
    }

    /// The methods that give a pair of variates for every point, for a block of them.
    template <bool Covariance>
    static void map_pairs(const NormalSampler2D self, const std::uint32_t* as, const std::uint32_t* bs, NormalVariates* out, std::size_t n)
    {
        if constexpr (Method == NormalMethod::InverseCDF)
        {
            constexpr bool branch_free = detail::branch_free<Real>;
            using transform::Normal;
            // One coordinate at a time, which every compiler vectorises well.
            float xs[detail::block_size], ys[detail::block_size];
            for (std::size_t i = 0; i < n; ++i)
                xs[i] = Normal::quantile<Real, branch_free>(as[i]);
            for (std::size_t i = 0; i < n; ++i)
                ys[i] = Normal::quantile<Real, branch_free>(bs[i]);
            for (std::size_t i = 0; i < n; ++i)
                self.template apply_to<Covariance>(out[i], {xs[i], ys[i]});
        }
        else
        {
            DiscSampler::Point points[detail::block_size];
            if constexpr (std::is_same_v<Real, float>)
            {
                for (std::size_t i = 0; i < n; ++i)
                    store(points[i], DiscSampler::concentric<float>(as[i], bs[i]));
            }
            else
            {
                // Clang 18 can call the wrong vector sine and cosine here: see transform::detail::fast_log_double.
#if defined(__clang__) && defined(__x86_64__) && !defined(__AVX2__)
#pragma clang loop vectorize(disable)
#endif
                for (std::size_t i = 0; i < n; ++i)
                    store(points[i], DiscSampler::concentric<double>(as[i], bs[i]));
            }
            map_points<Covariance>(self, points, out, n);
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
                k = transform::NormalPolarScaleClassical::scale(fixed62::to_real<float, Vector>(p.r2), u_bar) * fixed31::scale;
            else
                k = transform::NormalPolarScaleModified::scale_from_complement(u_bar) * fixed31::scale;
        }
        else if constexpr (classical)
        {
            const double u = fixed62::to_real<double, Vector>(p.r2);
            k = transform::NormalPolarScaleClassical::scale(u) * fixed31::scale;
        }
        else
        {
            const double u_bar = fixed62::to_real<double, Vector>(fixed62::one - p.r2);
            k = transform::NormalPolarScaleModified::scale_from_complement(u_bar) * fixed31::scale;
        }
        return {static_cast<float>(static_cast<Real>(p.x) * k), static_cast<float>(static_cast<Real>(p.y) * k)};
    }
};

/// @brief Three normal variates, which are a point of the 3D normal distribution. Also the mean of one.
///
/// With the default parameters, the variates are independent, each with mean 0 and standard deviation σ = 1, so the radius √(x² + y² + z²) is
/// already in units of σ. The sphere of radius 1σ holds about 20% of the points, that of 2σ 74% and that of 3σ 97%. The familiar
/// 68% is for one variate within ±1σ.
struct NormalVariates3D
{
    float x; ///< The first variate.
    float y; ///< The second variate.
    float z; ///< The third variate.
};

/// @brief The covariance matrix of a 3D normal distribution. It is symmetric, so only the upper triangle is stored, row by row.
///
/// The diagonal holds the variances, σ² of each coordinate, not the standard deviations. The others are the covariances: xy is
/// ρ σx σy, for a correlation ρ between x and y. The defaults give the identity.
///
/// @warning The order is xx, xy, xz, yy, yz, zz. CholeskyFactor3D has yy third instead, so do not copy the numbers of one into the other.
struct Covariance3D
{
    float xx = 1.0f; ///< The variance of x.
    float xy = 0.0f; ///< The covariance of x and y.
    float xz = 0.0f; ///< The covariance of x and z.
    float yy = 1.0f; ///< The variance of y.
    float yz = 0.0f; ///< The covariance of y and z.
    float zz = 1.0f; ///< The variance of z.
};

/// @brief A lower-triangular matrix L, stored row by row, that gives the covariance L·Lᵀ. The defaults give the identity.
///
/// This is the Cholesky factor of the covariance. Use it with NormalSampler3D if you have it already, or to stretch and shear the standard
/// distribution directly. Any values are allowed.
///
/// @warning The order is xx, yx, yy, zx, zy, zz. Covariance3D has yy fourth instead, so do not copy the numbers of one into the other.
struct CholeskyFactor3D
{
    float xx = 1.0f; ///< Row 1.
    float yx = 0.0f; ///< Row 2, column 1.
    float yy = 1.0f; ///< Row 2, column 2.
    float zx = 0.0f; ///< Row 3, column 1.
    float zy = 0.0f; ///< Row 3, column 2.
    float zz = 1.0f; ///< Row 3, column 3.

    /// @brief Whether all the elements are the same.
    friend constexpr bool operator==(const CholeskyFactor3D&, const CholeskyFactor3D&) = default;
};

/// @brief Any 3×3 matrix A, stored row by row, that carries the standard normal distribution to the one wanted. The defaults give the identity.
///
/// It is an active transform: it moves the points, and the axes stay as they are. The moved points have the covariance A·Aᵀ. The columns are where the
/// standard axes go, so (1, 0, 0) moves to (xx, yx, zx): see from_columns().
///
/// Any finite values are allowed. The columns can have any lengths and need not be perpendicular. The matrix can be singular, which puts all the points on a
/// plane or a line, and it can reflect.
///
/// @note NormalSampler3D gives the same distribution, but not the same points. It uses the triangular matrix L with L·Lᵀ = A·Aᵀ, so a standard point
///       goes to a different place than A would send it.
struct LinearTransform3D
{
    float xx = 1.0f; ///< Row 1, column 1.
    float xy = 0.0f; ///< Row 1, column 2.
    float xz = 0.0f; ///< Row 1, column 3.
    float yx = 0.0f; ///< Row 2, column 1.
    float yy = 1.0f; ///< Row 2, column 2.
    float yz = 0.0f; ///< Row 2, column 3.
    float zx = 0.0f; ///< Row 3, column 1.
    float zy = 0.0f; ///< Row 3, column 2.
    float zz = 1.0f; ///< Row 3, column 3.

    /// @brief The matrix with the given columns.
    ///
    /// For a splat with a rotation and a scale for each of its axes, these are the columns of the rotation, each multiplied by its scale.
    ///
    /// @param x_axis Where the matrix moves (1, 0, 0).
    /// @param y_axis Where it moves (0, 1, 0).
    /// @param z_axis Where it moves (0, 0, 1).
    /// @return The matrix.
    MMJ_NUMERICS_HD static constexpr LinearTransform3D from_columns(NormalVariates3D x_axis, NormalVariates3D y_axis, NormalVariates3D z_axis) noexcept
    {
        return {x_axis.x, y_axis.x, z_axis.x, x_axis.y, y_axis.y, z_axis.y, x_axis.z, y_axis.z, z_axis.z};
    }

    /// @brief Whether all the elements are the same.
    friend constexpr bool operator==(const LinearTransform3D&, const LinearTransform3D&) = default;
};

/// @brief Normal variates from a source of random 32-bit values, as 3D points, with an optional covariance.
///
/// Each result is a point of the 3D normal distribution. By default its coordinates are independent and have the same standard deviation, so
/// its direction from the mean is uniform on the sphere. That suits the steps of a Brownian motion, thermal velocities and
/// random offsets. With a covariance, the coordinates can have different spreads and depend on each other, as for anisotropic
/// jitter, correlated noise and Gaussian splats. Every count is of points.
///
/// ```cpp
/// std::mt19937 next;                                       // or any other RandomSource
/// NormalSampler3D<> normal{5.0f, 2.0f};                    // mean 5, standard deviation 2, for each coordinate
/// NormalVariates3D n = normal(next);                       // a point, n.x, n.y and n.z
/// NormalVariates3D m = normal(next, {0.0f, 3.0f});         // other parameters, for this call only
/// NormalVariates3D s = NormalSampler3D<>::canonical(next); // mean 0, standard deviation 1; no object needed
/// auto [a, b, c]     = normal.sample<3>(next);             // three points, as a std::array<NormalVariates3D, 3>
///
/// std::vector<NormalVariates3D> many(1000);
/// normal.sample(many, next);                               // 1000 points at once, which can be much faster
///
/// NormalSampler3D<> around{{1.0f, 2.0f, 3.0f}, 0.5f};      // a mean for each coordinate, standard deviation 0.5
/// NormalSampler3D<> splat{{1.0f, 2.0f, 3.0f}, Covariance3D{.xx = 4.0f, .xy = 1.0f, .yy = 2.0f, .zz = 0.25f}};
/// NormalSampler3D<> moved{{1.0f, 2.0f, 3.0f},              // the distribution that any matrix gives
///                         LinearTransform3D::from_columns({2.0f, 1.0f, 0.0f}, {-0.5f, 1.0f, 0.0f}, {0.0f, 0.0f, 0.1f})};
/// NormalSampler3D<> same{splat.mean(), splat.cholesky_factor()}; // from the Cholesky factor, if you have it already
/// ```
///
/// Each coordinate starts from one value from `next`, by transform::Normal, and none is rejected. Without a covariance, the variates are those of
/// three calls of NormalSampler, with the same accuracy. There is no choice of method, as in NormalSampler2D, because
/// the polar methods make variates in pairs.
///
/// **Parameters.** Without a covariance, each variate is mean + stddev · v, where v is the standard variate rounded
/// to `float`, as in NormalSampler. With one, the point is mean + L·v, where v is the standard point and L the lower-triangular
/// Cholesky factor of the covariance, L·Lᵀ. The constructor works out L once, from the covariance
/// or from any matrix A that gives it as A·Aᵀ. Each point then costs six
/// multiplications and six additions. That is more than the three of each for a single standard deviation, but fewer than the nine of
/// each for applying A itself.
///
/// A sampler remembers whether it has a covariance, and
/// a branch skips the matrix when it has none. The branch goes the same way every time, so it is predicted, and the batch form takes it only once.
///
/// A sampler keeps nothing but its parameters between calls. So every member that draws is `const`, and one object can be shared
/// between threads that have their own generators.
///
/// **Structured points.** Three calls of `next` are one input point, x, y and then z, and give one result. Without a covariance, x depends only on the first
/// value, y only on the second and z only on the third, so each keeps its own stratification. With one, y depends on the first two
/// and z on all three.
///
/// @tparam Real The type of the arithmetic, `double` or `float`. The result is `float` either way. With
///         `float`, only integers and `float` are used.
template <class Real = double>
    requires std::same_as<Real, double> || std::same_as<Real, float>
class NormalSampler3D
{
public:
    /// @brief A sampler of the standard normal distribution, with mean 0 and standard deviation 1.
    constexpr NormalSampler3D() = default;

    /// @brief A sampler with the given mean and standard deviation, the same for each coordinate.
    ///
    /// @param mean The mean of each coordinate.
    /// @param stddev The standard deviation of each coordinate.
    /// @pre stddev ≥ 0. Debug builds assert this.
    MMJ_NUMERICS_HD explicit constexpr NormalSampler3D(float mean, float stddev = 1.0f) noexcept
        : NormalSampler3D(NormalVariates3D{mean, mean, mean}, stddev)
    {
    }

    /// @brief A sampler with the given parameters, the same for each coordinate.
    ///
    /// @param params The mean and the standard deviation.
    /// @pre params.stddev ≥ 0. Debug builds assert this.
    MMJ_NUMERICS_HD explicit constexpr NormalSampler3D(NormalParams params) noexcept : NormalSampler3D(params.mean, params.stddev) {}

    /// @brief A sampler with a mean for each coordinate, and the same standard deviation for all.
    ///
    /// @param mean The mean.
    /// @param stddev The standard deviation of each coordinate.
    /// @pre stddev ≥ 0. Debug builds assert this.
    MMJ_NUMERICS_HD constexpr NormalSampler3D(NormalVariates3D mean, float stddev) noexcept
        : mean_(mean), factor_{.xx = stddev, .yy = stddev, .zz = stddev}
    {
        assert(stddev >= 0.0f);
    }

    /// @brief A sampler with the given mean and covariance.
    ///
    /// This works out the Cholesky factor of the covariance, with three square roots, so keep the sampler instead of making one for each point.
    ///
    /// @param mean The mean.
    /// @param covariance The covariance.
    /// @pre The covariance is positive semidefinite, allowing for rounding: no variance is negative, in any direction. Debug builds assert this.
    ///
    /// The covariance can be singular, with no spread in some direction, as for a flat splat. Rounding its elements to `float` can then
    /// put a correlation just outside the possible range, at any scale. That range is -1 to 1 for x with y and for x with z. For y with z it can be
    /// narrower, and depends on the other two. Such a correlation is moved to the nearest possible one. The variances of x, y and z are always kept. In a
    /// nearly singular covariance, the correlation of y and z can change by up to about 0.0006, because `float` does not hold it more precisely.
    MMJ_NUMERICS_HD NormalSampler3D(NormalVariates3D mean, Covariance3D covariance) noexcept
        : NormalSampler3D(mean, factorise(covariance))
    {
    }

    /// @brief A sampler with the given mean, and the covariance L·Lᵀ.
    ///
    /// @param mean The mean.
    /// @param factor The lower-triangular matrix L.
    MMJ_NUMERICS_HD constexpr NormalSampler3D(NormalVariates3D mean, CholeskyFactor3D factor) noexcept
        : mean_(mean), factor_(factor), has_covariance_(true)
    {
    }

    /// @brief A sampler with the distribution of mean + A·z, for any matrix A and the standard point z. The covariance is A·Aᵀ.
    ///
    /// This works out the lower-triangular matrix L with L·Lᵀ = A·Aᵀ, so keep the sampler instead of making one for each point. It works on the rows
    /// of A, without squaring it, so it is more precise than passing the covariance.
    ///
    /// @param mean The mean.
    /// @param transform The matrix A. Any finite values are allowed.
    ///
    /// The distribution is that of A, but the points are mean + L·z, not mean + A·z. With independent random numbers there is no difference. With
    /// structured points, the coordinates of the input do not follow the columns of A.
    MMJ_NUMERICS_HD NormalSampler3D(NormalVariates3D mean, LinearTransform3D transform) noexcept
        : NormalSampler3D(mean, triangular(transform))
    {
    }

    /// @brief The mean.
    /// @return The mean of each coordinate.
    MMJ_NUMERICS_HD constexpr NormalVariates3D mean() const noexcept { return mean_; }

    /// @brief The lower-triangular matrix L that is applied to the standard point.
    /// @return The Cholesky factor of the covariance. Without a covariance, it is the standard deviation times the identity.
    MMJ_NUMERICS_HD constexpr CholeskyFactor3D cholesky_factor() const noexcept { return factor_; }

    /// @brief Whether the sampler was made with a covariance, its factor or another matrix, so that it multiplies by the whole matrix.
    /// @return False if it was made with a standard deviation, or by default.
    MMJ_NUMERICS_HD constexpr bool has_covariance() const noexcept { return has_covariance_; }

    /// @brief Draws one point from the standard normal distribution, with mean 0 and standard deviation 1.
    ///
    /// It is static and needs no sampler object. Called on one, it still ignores the parameters. The canonical form is the
    /// one that transform::Normal gives.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly three times.
    /// @return Three standard normal variates, independent if the values from `next` are.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD static NormalVariates3D canonical(Generator&& next)
    {
        using transform::Normal;
        const float x = Normal::quantile<Real>(detail::draw(next));
        const float y = Normal::quantile<Real>(detail::draw(next));
        const float z = Normal::quantile<Real>(detail::draw(next));
        return {x, y, z};
    }

    /// @brief Draws one point, mean + L·v for the v of canonical(next).
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly three times.
    /// @return A point with this sampler's parameters. Without a covariance, its variates are independent if the values from `next` are.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD NormalVariates3D operator()(Generator&& next) const
    {
        const NormalVariates3D v = canonical(next);
        NormalVariates3D point;
        if (has_covariance_)
            apply_to<true>(point, v);
        else
            apply_to<false>(point, v);
        return point;
    }

    /// @brief Draws one point with another mean and standard deviation, the same for each coordinate, for this call only.
    ///
    /// For another covariance, make another sampler, so that the matrix is factored only once.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly three times.
    /// @param params The parameters to use in place of this sampler's own, and of its covariance, which do not change.
    /// @return Three normal variates with the parameters `params`, independent if the values from `next` are.
    /// @pre params.stddev ≥ 0. Debug builds assert this.
    template <class Generator>
        requires RandomSource<Generator>
    MMJ_NUMERICS_HD NormalVariates3D operator()(Generator&& next, NormalParams params) const
    {
        return NormalSampler3D(params)(next);
    }

    /// @brief Draws `Size` points.
    ///
    /// @tparam Size The number of points, at least 1. It must be given: `sample<3>(next)`.
    /// @tparam Generator As for DiscSampler::sample().
    /// @param next The generator, called exactly 3 · `Size` times.
    /// @return `Size` points with this sampler's parameters. They are the results of successive single draws, in that order.
    template <std::size_t Size, class Generator>
        requires (Size > 0) && RandomSource<Generator>
    MMJ_NUMERICS_HD std::array<NormalVariates3D, Size> sample(Generator&& next) const
    {
        std::array<NormalVariates3D, Size> points;
        for (std::size_t i = 0; i < Size; ++i)
            points[i] = (*this)(next);
        return points;
    }

    /// @brief Fills `out` with 3D points, in blocks that the compiler can vectorise.
    ///
    /// @tparam Generator As for DiscSampler::sample().
    /// @param out Where to write the points. It can have any size, including 0.
    /// @param next The generator, called three times for each point. Its state must not overlap `out`.
    ///
    /// This does the same as `for (auto& n : out) n = normal(next);` for a sampler `normal`, and gives the
    /// same results, except with `-ffast-math`. Only then can the logarithm be vectorised, and the vector one can
    /// differ in the last few bits. See NormalSampler2D for when the drawing is vectorised.
    template <class Generator>
        requires RandomSource<Generator>
    void sample(std::span<NormalVariates3D> out, Generator&& next) const
    {
        if (has_covariance_)
            fill<true>(*this, out, next);
        else
            fill<false>(*this, out, next);
    }

private:
    NormalVariates3D mean_{0.0f, 0.0f, 0.0f};
    CholeskyFactor3D factor_{};   // the standard deviation times the identity, without a covariance
    bool has_covariance_ = false; // whether to use more than one element of factor_

    /// The batch, with or without a covariance. The sampler is a copy, which writing to `out` cannot change.
    template <bool Covariance, class Generator>
    static void fill(const NormalSampler3D self, std::span<NormalVariates3D> out, Generator& next)
    {
        constexpr std::size_t block_size = detail::block_size;
        while (!out.empty())
        {
            const std::size_t n = std::min(out.size(), block_size);
            std::uint32_t as[block_size], bs[block_size], cs[block_size];
            for (std::size_t i = 0; i < n; ++i)
            {
                as[i] = detail::draw(next);
                bs[i] = detail::draw(next);
                cs[i] = detail::draw(next);
            }
            // One coordinate at a time, as in NormalSampler2D.
            float xs[block_size], ys[block_size], zs[block_size];
            quantiles(as, xs, n);
            quantiles(bs, ys, n);
            quantiles(cs, zs, n);
            for (std::size_t i = 0; i < n; ++i)
                self.template apply_to<Covariance>(out[i], {xs[i], ys[i], zs[i]});
            out = out.subspan(n);
        }
    }

    /// The point for the standard one v. Each field is written on its own, for the reason given at NormalSampler2D::apply_to().
    template <bool Covariance>
    MMJ_NUMERICS_HD void apply_to(NormalVariates3D& out, const NormalVariates3D& v) const noexcept
    {
        if constexpr (Covariance)
        {
            out.x = mean_.x + factor_.xx * v.x;
            out.y = mean_.y + factor_.yx * v.x + factor_.yy * v.y;
            out.z = mean_.z + factor_.zx * v.x + factor_.zy * v.y + factor_.zz * v.z;
        }
        else
        {
            const float stddev = factor_.xx;
            out.x = detail::scale_and_shift({mean_.x, stddev}, v.x);
            out.y = detail::scale_and_shift({mean_.y, stddev}, v.y);
            out.z = detail::scale_and_shift({mean_.z, stddev}, v.z);
        }
    }

    /// The Cholesky factor of the covariance.
    MMJ_NUMERICS_HD static CholeskyFactor3D factorise(Covariance3D c) noexcept
    {
        assert(c.xx >= 0.0f && c.yy >= 0.0f && c.zz >= 0.0f);
        using detail::below_pivot, detail::root_or_zero;
        const Real sx = root_or_zero(Real(c.xx)), sy = root_or_zero(Real(c.yy)), sz = root_or_zero(Real(c.zz));
        const Real yx = below_pivot(Real(c.xy), sx, sy, sx * sy);
        const Real zx = below_pivot(Real(c.xz), sx, sz, sx * sz);
        const Real yy = root_or_zero((sy - yx) * (sy + yx));
        const Real z_left = root_or_zero((sz - zx) * (sz + zx));
        const Real zy = below_pivot(Real(c.yz) - yx * zx, yy, z_left, sy * sz);
        const Real zz = root_or_zero((z_left - zy) * (z_left + zy));
        return {static_cast<float>(sx), static_cast<float>(yx), static_cast<float>(yy),
                static_cast<float>(zx), static_cast<float>(zy), static_cast<float>(zz)};
    }

    /// The lower-triangular matrix L with L·Lᵀ = A·Aᵀ, by the Gram–Schmidt process on the rows of A. Turning all the rows together does not change A·Aᵀ, so
    /// L holds the same rows, measured along new perpendicular axes: the first along row x, the second along what is left of row y.
    ///
    /// If almost nothing is left of a row, rounding decides the direction of its axis. L·Lᵀ is still right then, because the element of that row
    /// along that axis is as small.
    MMJ_NUMERICS_HD static CholeskyFactor3D triangular(LinearTransform3D a) noexcept
    {
        using detail::dot, detail::normalise, detail::subtract;
        detail::Row<Real> x{a.xx, a.xy, a.xz}, y{a.yx, a.yy, a.yz}, z{a.zx, a.zy, a.zz};
        const Real xx = normalise(x);
        const Real yx = dot(y, x);
        y = subtract(y, yx, x);
        const Real yy = normalise(y);
        const Real zx = dot(z, x);
        z = subtract(z, zx, x);
        const Real zy = dot(z, y);
        z = subtract(z, zy, y);
        const Real zz = normalise(z);
        return {static_cast<float>(xx), static_cast<float>(yx), static_cast<float>(yy),
                static_cast<float>(zx), static_cast<float>(zy), static_cast<float>(zz)};
    }

    /// The standard variates for one coordinate of a block.
    static void quantiles(const std::uint32_t* in, float* out, std::size_t n)
    {
        for (std::size_t i = 0; i < n; ++i)
            out[i] = transform::Normal::quantile<Real, detail::branch_free<Real>>(in[i]);
    }
};

} // namespace mmj::numerics::sampling
