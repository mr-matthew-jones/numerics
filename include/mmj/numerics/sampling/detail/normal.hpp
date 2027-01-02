// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/detail/normal.hpp
/// @file
/// @brief Helpers of the normal samplers: scaling a variate, the triangular form of a matrix, and the scale of a concentric point.
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <type_traits>

#include "../../detail/host_device.hpp"
#include "../../transform/detail/conversion.hpp"
#include "../../transform/normal_polar_scale.hpp"
#include "disc.hpp"

namespace mmj::numerics::sampling::detail {

/// The normal variate with the given mean and standard deviation, from the standard one.
MMJ_NUMERICS_HD inline float scale_and_shift(float mean, float stddev, float z) noexcept
{
    return mean + stddev * z;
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

/// What the x and y of a ConcentricPoint are multiplied by to give normal variates, by the classical or the modified mapping.
///
/// - **Classical**, for a point with `Unit`: √(−2 ln r²) = √(−4 ln r), the radius of the result. The textbook form divides by the
///   length of the point, which is 1 here.
/// - **Modified**, for one without: transform::NormalPolarScaleModified, from 1 − r² = (1 − r)(1 + r).
///
/// @param r, r_bar The radius and 1 − r, each rounded from the exact value.
template <class Real, bool Classical>
MMJ_NUMERICS_HD inline Real concentric_scale([[maybe_unused]] Real r, Real r_bar) noexcept
{
    if constexpr (!Classical)
        return transform::NormalPolarScaleModified::scale_from_complement(r_bar * (Real(2) - r_bar)) * static_cast<Real>(fixed31::scale);
    else if constexpr (std::is_same_v<Real, float>)
    {
        // The correction for the rounding of r, as in transform::NormalPolarScaleClassical::scale().
        const float t = std::min(r, 1.0f - 0x1p-24f); // r, kept below 1
        return std::sqrt(-4.0f * (std::log(t) * (r_bar / (1.0f - t))));
    }
    else
        return std::sqrt(-4.0 * std::log(r)); // r is exact
}

} // namespace mmj::numerics::sampling::detail
