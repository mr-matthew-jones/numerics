// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// transform/detail/accuracy.hpp
/// @file
/// @brief Finds the input type of a transform class.
#pragma once

namespace mmj::numerics::transform::detail {

template <class F>
struct InputOf;

template <class T>
struct InputOf<float (*)(T)>
{
    using type = T;
};

} // namespace mmj::numerics::transform::detail
