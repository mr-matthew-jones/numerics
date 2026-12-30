// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/random_source.hpp
/// @file
/// @brief What the samplers draw their random numbers from: anything that returns one 32-bit value per call.
#pragma once

#include <concepts>
#include <cstdint>
#include <type_traits>

#include "../detail/host_device.hpp"

namespace mmj::numerics::sampling {

namespace detail {

/// Whether each call of a `Generator` gives at least 32 uniform random bits, as far as its type tells.
template <class Generator>
consteval bool gives_32_bits()
{
    using G = std::remove_cvref_t<Generator>;
    using Result = std::remove_cvref_t<std::invoke_result_t<Generator&>>;
    if constexpr (!std::unsigned_integral<Result> || sizeof(Result) < sizeof(std::uint32_t))
        return false;
    else if constexpr (requires { G::min(); G::max(); })
        // The low 32 bits are uniform if the range starts at 0 and its size is a multiple of 2³².
        return G::min() == 0 && static_cast<std::uint32_t>(G::max()) == 0xffff'ffffu;
    else
        return true;
}

} // namespace detail

/// @brief A source of uniform random 32-bit values, one for each call with no arguments.
///
/// This can be an engine of the C++ standard library, a function, a function pointer, a lambda or any object with a
/// call operator:
///
/// ```cpp
/// std::mt19937 rng;                                     // an engine, as it is
/// float a = normal(rng);
///
/// auto next = [&] { return sequence.next(); };          // a lambda that returns std::uint32_t
/// float b = normal(next);
/// ```
///
/// The result has to be an unsigned integer of at least 32 bits. If it is wider, the low 32 bits are used, so they all have to be random.
///
/// A source with too few random bits would give a wrong distribution, so the concept rejects the ones that it can recognise:
///
/// - `std::rand`, because it returns `int`. It has 31 random bits at most.
/// - an engine whose `min()` and `max()` do not cover 32 bits, such as `std::minstd_rand`. Wrap it in
///   `std::independent_bits_engine<std::minstd_rand, 32, std::uint32_t>`.
///
/// A lambda or a function has no `min()` and `max()`, so its values are taken on trust.
///
/// **Structured points.** A sampler that needs a 2D point calls the source twice, first for x and then for y. For a
/// low-discrepancy or blue-noise sequence, return the two coordinates of a point one after the other.
template <class Generator>
concept RandomSource = std::invocable<Generator&> && detail::gives_32_bits<Generator>();

namespace detail {

/// The next 32 random bits.
template <class Generator>
MMJ_NUMERICS_HD inline std::uint32_t draw(Generator& next)
{
    return static_cast<std::uint32_t>(next());
}

} // namespace detail

} // namespace mmj::numerics::sampling
