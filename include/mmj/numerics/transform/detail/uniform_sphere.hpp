// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// transform/detail/uniform_sphere.hpp
/// @file
/// @brief The square of a number, for the uniform sphere transform.
#pragma once

#include "../../detail/host_device.hpp"

namespace mmj::numerics::transform::detail {

MMJ_NUMERICS_HD inline float sqr(float x) { return x * x; }
MMJ_NUMERICS_HD inline double sqr(double x) { return x * x; }

} // namespace mmj::numerics::transform::detail
