// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// detail/math.hpp
/// @file
/// @brief Small mathematical functions that any header of the library can use.
///
/// `transform` and `sampling` have a `detail` namespace of their own, which hides this one. Inside them, write
/// `numerics::detail::sqr(x)`.
#pragma once

#include <cmath>

#include "host_device.hpp"

namespace mmj::numerics::detail {

/// The square of `x`. For a long expression, this avoids writing it twice or naming it.
template <class T>
MMJ_NUMERICS_HD constexpr T sqr(T x) noexcept
{
    return x * x;
}

/// The square root, or 0 for a value that rounding made negative.
template <class Real>
MMJ_NUMERICS_HD inline Real root_or_zero(Real v) noexcept
{
    return v > 0 ? std::sqrt(v) : Real(0);
}

} // namespace mmj::numerics::detail
