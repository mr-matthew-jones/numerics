// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// conversion/detail/fixed_point.hpp
/// @file
/// @brief The scale of a fixed-point integer, as a floating-point constant.
#pragma once

#include "round_cast.hpp"

namespace mmj::numerics::detail {

template <typename Float, typename UnsignedInteger>
constexpr Float inverse_power_of_two()
{
    Float result = Float(1);

    for (int i = 0; i < detail::digits<UnsignedInteger>; ++i)
        result *= Float(0.5);

    return result;
}

template<typename Float, typename UnsignedInteger>
struct ScaleFixed
{
static constexpr Float Value =
    inverse_power_of_two<Float, UnsignedInteger>();

    // static constexpr Float Value = Float(std::exp2(-detail::digits<UnsignedInteger>));
};

} // namespace mmj::numerics::detail
