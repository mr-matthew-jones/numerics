// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/detail/draw_block.hpp
/// @file
/// @brief Draws many points of the unit disc at once, for the samplers that fill an array.
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "../disc.hpp"
#include "random_source.hpp"

namespace mmj::numerics::sampling::detail {

/// The most candidates draw_block() takes. Its arrays and the points then fit in the L1 cache with room to
/// spare, and the loops are long enough for vectors to pay off.
inline constexpr std::size_t block_size = 256;

/// The fewest candidates worth a block. Below this, drawing one point at a time is faster.
inline constexpr std::size_t min_block_size = 8;

/// @brief Draws `n` candidates from `next` and keeps the accepted ones, in order, at the front of `out`.
///
/// @tparam SkipCentre Whether to reject the exact centre too, r2 = 0.
/// @param next The generator, called exactly `2n` times.
/// @param out Room for `n` points. Those past the returned count are left with unspecified values.
/// @param n The number of candidates, at most `block_size`.
/// @return The number of points kept.
///
/// The same candidates pass as in DiscSampler::sample(). The work is split into two loops:
///
/// 1. **Draw.** Nothing depends on the accept test, so the compiler can vectorise this loop if it can
///    vectorise `next`, as it can for a generator that hashes a counter.
/// 2. **Compact.** Every candidate is written, and the write position moves on only if it is accepted.
///    That takes the place of a branch that would be mispredicted for about one candidate in five.
template <bool SkipCentre, class Generator>
std::size_t draw_block(Generator& next, DiscSampler::Point* out, std::size_t n)
{
    assert(n <= block_size);
    std::int32_t xs[block_size], ys[block_size];
    for (std::size_t i = 0; i < n; ++i)
    {
        xs[i] = static_cast<std::int32_t>(draw(next) ^ 0x8000'0000u);
        ys[i] = static_cast<std::int32_t>(draw(next) ^ 0x8000'0000u);
    }
    std::size_t kept = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        const std::int64_t x = xs[i], y = ys[i];
        const DiscSampler::Point p{xs[i], ys[i], static_cast<std::uint64_t>(x * x) + static_cast<std::uint64_t>(y * y)};
        out[kept] = p; // kept <= i, so this is always in range
        kept += static_cast<std::size_t>(p.valid() & (!SkipCentre | (p.r2 != 0)));
    }
    return kept;
}

} // namespace mmj::numerics::sampling::detail
