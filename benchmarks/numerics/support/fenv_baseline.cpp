// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2025-2026 Matthew Jones
// See fenv_baseline.hpp. Built with -frounding-math or /fp:strict (benchmarks/CMakeLists.txt).
#include "fenv_baseline.hpp"

#include <cfenv>
#include <cstdint>

#if defined(_MSC_VER) && !defined(__clang__)
#pragma fenv_access(on)
#elif defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif

namespace mmj_bench::fenv {

namespace {
int to_fe(mode m) { return m == mode::down ? FE_DOWNWARD : FE_UPWARD; }
}  // namespace

template <class Float, class Int>
void cast_batch(const Int* in, Float* out, std::size_t n, mode m) {
    const int saved = std::fegetround();
    std::fesetround(to_fe(m));
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<Float>(in[i]);
    }
    std::fesetround(saved);
}

template <class Float, class Int>
void cast_each(const Int* in, Float* out, std::size_t n, mode m) {
    const int saved = std::fegetround();
    const int wanted = to_fe(m);
    for (std::size_t i = 0; i < n; ++i) {
        std::fesetround(wanted);
        out[i] = static_cast<Float>(in[i]);
        std::fesetround(saved);
    }
}

#define MMJ_FENV_INSTANTIATE(Float, Int)                                         \
    template void cast_batch<Float, Int>(const Int*, Float*, std::size_t, mode); \
    template void cast_each<Float, Int>(const Int*, Float*, std::size_t, mode);

MMJ_FENV_INSTANTIATE(float, std::uint32_t)
MMJ_FENV_INSTANTIATE(float, std::int32_t)
MMJ_FENV_INSTANTIATE(float, std::uint64_t)
MMJ_FENV_INSTANTIATE(float, std::int64_t)
MMJ_FENV_INSTANTIATE(double, std::uint64_t)
MMJ_FENV_INSTANTIATE(double, std::int64_t)

#undef MMJ_FENV_INSTANTIATE

}  // namespace mmj_bench::fenv
