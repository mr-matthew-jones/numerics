// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// CUDA's own inverse normal functions, called on the CPU, against Normal::reference.
//
// Many CUDA math functions also exist for the CPU, on x86-64 and Arm, in the toolkit's headers. For the inverse
// error functions, the `float` ones there round the result of the `double` ones. A GPU has separate `float` code, so this
// checks Normal::reference against an independent implementation, but not the accuracy of the built-ins on a GPU.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>

#include <mmj/numerics/distribution/normal.hpp>

namespace {

/// The largest difference from Normal::reference, in ulp. The inputs have both signs, but no result is 0.
template <class F>
std::int64_t max_ulp(F f)
{
    const auto position = [](float v) {
        const auto bits = std::bit_cast<std::int32_t>(v);
        return bits < 0 ? -std::int64_t{bits & 0x7fff'ffff} : bits;
    };
    std::int64_t worst = 0;
    for (std::uint64_t x = 0; x < std::uint64_t{1} << 32; x += 4093)
    {
        const auto i = static_cast<std::uint32_t>(x);
        const float want = mmj::numerics::distribution::Normal::reference(i);
        worst = std::max<std::int64_t>(worst, std::abs(position(f(i)) - position(want)));
    }
    return worst;
}

} // namespace

TEST(CudaBuiltinsOnCpu, NormcdfinvMatchesReference)
{
    EXPECT_LE(max_ulp([](std::uint32_t x) { return static_cast<float>(normcdfinv((x + 0.5) * 0x1p-32)); }), 1);
}

TEST(CudaBuiltinsOnCpu, ErfinvMatchesReference)
{
    EXPECT_LE(max_ulp([](std::uint32_t x) {
        const double centred = (static_cast<std::int32_t>(x ^ 0x8000'0000u) + 0.5) * 0x1p-31;   // 2u − 1
        return static_cast<float>(1.4142135623730951 * erfinv(centred));
    }), 1);
}
