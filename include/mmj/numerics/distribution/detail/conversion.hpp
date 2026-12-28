// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// distribution/detail/conversion.hpp
/// @file
/// @brief The integer-to-float conversions of the `accurate` functions, in a form that suits the target.
///
/// The `accurate` functions round 2³² − x to `float` once. That value needs 33 bits, so the plain way is
/// to convert a 64-bit integer. In scalar code that is one instruction. AVX-512 has a vector form of it
/// (AVX512DQ), but SSE and AVX2 have none, so there the conversion alone keeps a whole loop scalar.
///
/// The vector form here splits the value into 16-bit halves instead. Each half converts exactly from a
/// 32-bit integer, and so does the upper half times 2¹⁶. Only their sum rounds, so it is the same
/// correctly rounded `float`, for every input. It costs a few more scalar instructions, so it is used only
/// where a loop can be vectorised and has no 64-bit conversion: see vector_sqrt and vector_log.
///
/// The choice depends on compiler flags, but the results do not.
#pragma once

#include <cstdint>

namespace mmj::numerics::distribution::detail {

/// Whether the target is x86-64 without AVX512DQ: it has vectors, but no vector conversion of 64-bit integers.
#if (defined(__SSE2__) || defined(_M_X64)) && !defined(__AVX512DQ__)
inline constexpr bool no_vector_int64 = true;
#else
inline constexpr bool no_vector_int64 = false;
#endif

/// Whether loops over a square root should use the vector form. GCC and Clang vectorise `std::sqrt`
/// only if it need not set `errno`, with `-fno-math-errno` or `-ffast-math`. MSVC always can.
#if defined(__FAST_MATH__) || defined(__NO_MATH_ERRNO__) || (defined(_MSC_VER) && !defined(__clang__))
inline constexpr bool vector_sqrt = no_vector_int64;
#else
inline constexpr bool vector_sqrt = false;
#endif

/// Whether the compiler can vectorise a loop over a logarithm. Vector logarithms are less accurate than
/// scalar ones, so compilers use them only with `-ffast-math` or `/fp:fast`.
#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
inline constexpr bool fast_log = true;
#else
inline constexpr bool fast_log = false;
#endif

/// Whether that is also worth it for a loop that takes the logarithm of a `double` made from a 32-bit
/// integer. Not with SSE, where only two values fit in a register.
///
/// Clang 18 with `-fveclib=libmvec` also gets such a loop wrong there. It works on four values at a time, because of
/// the integers, and calls glibc's AVX2 function, _ZGVdN4v_log, with its argument in two SSE registers. Half of the
/// results are then garbage. The same goes for a sine or cosine.
#if defined(__x86_64__) && !defined(__AVX2__)
inline constexpr bool fast_log_double = false;
#else
inline constexpr bool fast_log_double = fast_log;
#endif

/// Whether loops over a logarithm should use the vector form.
inline constexpr bool vector_log = fast_log && no_vector_int64;

/// x, rounded once to `float`.
template <bool Vector>
inline float to_float(std::uint32_t x) noexcept
{
    if constexpr (Vector)
        return static_cast<float>(static_cast<std::int32_t>(x >> 16)) * 0x1p16f +
               static_cast<float>(static_cast<std::int32_t>(x & 0xffffu));
    else
        return static_cast<float>(static_cast<std::int64_t>(x));
}

/// 2³² − x, rounded once to `float`.
template <bool Vector>
inline float complement_to_float(std::uint32_t x) noexcept
{
    if constexpr (Vector)
    {
        // 2³² − x = ~x + 1. The 1 goes into the lower half, which can then be 2¹⁶, so nothing overflows.
        const std::uint32_t c = ~x;
        return static_cast<float>(static_cast<std::int32_t>(c >> 16)) * 0x1p16f +
               static_cast<float>(static_cast<std::int32_t>(c & 0xffffu) + 1);
    }
    else
        return static_cast<float>((std::int64_t{1} << 32) - x);
}

/// t − (2³² − x), exactly, for t = complement_to_float(x): what the rounding added. At most 128 in size.
///
/// The subtraction is in integers, so `-ffast-math` cannot simplify it away.
template <bool Vector>
inline float complement_rounding(std::uint32_t x, float t) noexcept
{
    if constexpr (Vector)
    {
        // t is a whole number up to 2³², which does not fit in 32 bits, so split it in the same way.
        const std::uint32_t c = ~x;
        const auto t_hi = static_cast<std::int32_t>(t * 0x1p-16f);
        const auto t_lo = static_cast<std::int32_t>(t - static_cast<float>(t_hi) * 0x1p16f);
        const std::int32_t hi = t_hi - static_cast<std::int32_t>(c >> 16);   // −1, 0 or 1
        const std::int32_t lo = t_lo - (static_cast<std::int32_t>(c & 0xffffu) + 1);
        return static_cast<float>(hi * 0x10000 + lo);
    }
    else
        return static_cast<float>(static_cast<std::int64_t>(t) - ((std::int64_t{1} << 32) - x));
}

} // namespace mmj::numerics::distribution::detail
