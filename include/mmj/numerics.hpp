// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// numerics.hpp
/// @file
/// @brief The whole library: every public header.
///
/// This is for convenience. To compile less, include only the headers you use, such as `mmj/numerics/sampling/normal.hpp`.
/// Each one includes what it needs, so they work alone and in any order.
#pragma once

#include "numerics/conversion/fixed_point.hpp"
#include "numerics/conversion/round_cast.hpp"
#include "numerics/sampling/disc.hpp"
#include "numerics/sampling/exponential.hpp"
#include "numerics/sampling/gumbel.hpp"
#include "numerics/sampling/lognormal.hpp"
#include "numerics/sampling/normal.hpp"
#include "numerics/sampling/random_source.hpp"
#include "numerics/sampling/sphere.hpp"
#include "numerics/sampling/weibull.hpp"
#include "numerics/transform/accuracy.hpp"
#include "numerics/transform/cosine_hemisphere.hpp"
#include "numerics/transform/exponential.hpp"
#include "numerics/transform/gumbel.hpp"
#include "numerics/transform/lognormal.hpp"
#include "numerics/transform/normal.hpp"
#include "numerics/transform/normal_polar_scale.hpp"
#include "numerics/transform/uniform_hemisphere.hpp"
#include "numerics/transform/uniform_sphere.hpp"
