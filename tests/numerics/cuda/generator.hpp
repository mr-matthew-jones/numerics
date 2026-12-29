// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// A small generator of 32-bit pairs for the CUDA tests, the same on CPU and GPU: SplitMix64.
#pragma once

#include <array>
#include <cstdint>

#include <mmj/numerics/detail/host_device.hpp>

struct Generator
{
    std::uint64_t state;

    MMJ_NUMERICS_HD std::array<std::uint32_t, 2> operator()()
    {
        std::uint64_t z = (state += 0x9e37'79b9'7f4a'7c15u);
        z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9u;
        z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebu;
        z ^= z >> 31;
        return {static_cast<std::uint32_t>(z), static_cast<std::uint32_t>(z >> 32)};
    }
};
