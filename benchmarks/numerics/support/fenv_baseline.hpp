// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2025-2026 Matthew Jones
// The baseline that round_cast replaces: change the floating-point rounding mode with fesetround,
// convert with a plain static_cast, and restore the mode.
//
// These live in their own translation unit (fenv_baseline.cpp), compiled with -frounding-math
// (GCC, Clang) or /fp:strict (MSVC), so that the compiler honours the changed rounding mode there
// without those flags slowing down the round_cast code being compared with it.
#pragma once

#include <cstddef>

namespace mmj_bench::fenv {

enum class Mode { Down, Up };

/// Sets the rounding mode once, converts all n inputs, then restores the mode: the best case
/// for fesetround, when many conversions can share one mode change.
template <class Float, class Int>
void cast_batch(const Int* in, Float* out, std::size_t n, Mode m);

/// Sets and restores the rounding mode around every conversion: the cost for code that converts
/// one value at a time among other floating-point work.
template <class Float, class Int>
void cast_each(const Int* in, Float* out, std::size_t n, Mode m);

}  // namespace mmj_bench::fenv
