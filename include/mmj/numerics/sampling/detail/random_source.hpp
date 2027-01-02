// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sampling/detail/random_source.hpp
/// @file
/// @brief Checks a source of random numbers, and draws from it.
#pragma once

#include <concepts>
#include <cstdint>
#include <type_traits>

#include "../../detail/host_device.hpp"

namespace mmj::numerics::sampling::detail {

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

/// The next 32 random bits.
template <class Generator>
MMJ_NUMERICS_HD inline std::uint32_t draw(Generator& next)
{
    return static_cast<std::uint32_t>(next());
}

} // namespace mmj::numerics::sampling::detail
