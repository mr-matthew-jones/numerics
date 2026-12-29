// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// A candidate for a GPU version of Normal: the inverse normal in float, from the integer input. It is only here to be
// timed against CUDA's functions and Normal::improved, and is not part of the library.
//
// Both sides of the split take one polynomial in w = -log2(4p(1 - p)), where p is the distance from the nearer end, so
// there is no division, and the logarithm is the one that a GPU has an instruction for.
#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

#include <mmj/numerics/detail/host_device.hpp>

MMJ_NUMERICS_HD inline float integer_normal(std::uint32_t x)
{
    const auto polynomial = [](float z, const auto& c) {
        float r = c[0];
        for (int i = 1; i < 10; ++i)
            r = std::fma(r, z, c[i]);
        return r;
    };
    constexpr float centre[] = {-6.440028011e-10f, 2.431075721e-08f, -3.072234338e-07f, 3.549737151e-07f, 2.394888672e-05f,
                                -9.253949071e-05f, -2.186026271e-03f, 1.568516610e-02f, 4.548690669e-01f, 2.506628171e+00f};
    constexpr float tail[] = {1.185613007e-05f, -4.192444159e-06f, -2.129531749e-04f, 7.600587608e-04f, -1.492547618e-03f,
                              2.562833514e-03f, -4.961371999e-03f, 8.936002162e-03f, 2.369072020e+00f, 8.950723383e+00f};
    // q = |u - 1/2| and p, each from an integer that fits in 31 bits.
    const auto s = static_cast<std::int32_t>(x ^ 0x8000'0000u);
    const std::int32_t h = s ^ (s >> 31), m = 0x7fff'ffff - h;
    const float q = (static_cast<float>(h) + 0.5f) * 0x1p-32f, p = (static_cast<float>(m) + 0.5f) * 0x1p-32f;
#ifdef __CUDA_ARCH__
    const float w = -__log2f(4.0f * p * (1.0f - p));
#else
    const float w = -std::log2(4.0f * p * (1.0f - p));
#endif
    const float f = w < 8.5f ? polynomial(w, centre) : polynomial(std::sqrt(w) - 4.0f, tail);
    return f * std::bit_cast<float>(std::bit_cast<std::uint32_t>(q) | (static_cast<std::uint32_t>(s) & 0x8000'0000u));
}
