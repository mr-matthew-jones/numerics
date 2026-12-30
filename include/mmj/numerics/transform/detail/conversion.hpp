// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// transform/detail/conversion.hpp
/// @file
/// @brief The integer-to-float conversions of the `accurate` functions, in a form that suits the target, and
/// keep_branch().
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

#include <concepts>
#include <cstdint>

#include "../../detail/host_device.hpp"

namespace mmj::numerics::transform::detail {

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

/// Whether it is worth it for a loop that evaluates two logarithms in `float` to avoid a branch around them, as
/// Gumbel does. Not with SSE, where evaluating everything for four values takes longer than branching.
#if defined(__x86_64__) && !defined(__AVX2__)
inline constexpr bool fast_two_logs = false;
#else
inline constexpr bool fast_two_logs = fast_log;
#endif

/// Whether loops over a logarithm should use the vector form.
inline constexpr bool vector_log = fast_log && no_vector_int64;

/// Whether a loop that evaluates both formulas of an inverse normal in `double` is slower than one that branches, so
/// that the branch is worth keeping. Only GCC with AVX-512 gains from evaluating both.
#if defined(__AVX512F__) && !defined(__clang__)
inline constexpr bool branch_double = false;
#else
inline constexpr bool branch_double = true;
#endif

/// The same for the textbook formula in `float`, where vectors are already faster with AVX2.
#if defined(__AVX2__)
inline constexpr bool branch_float = false;
#else
inline constexpr bool branch_float = true;
#endif

/// Marks a rarely used, slow path, such as one with a logarithm. If `When`, a loop over it is not vectorised, so the
/// path runs only for the inputs that need it.
///
/// With `-ffast-math`, GCC and Clang can turn a branch into a choice between two results, to vectorise the loop. Then
/// every input pays for the slow path. An empty `asm` statement prevents that, because compilers do not run one
/// speculatively, and it adds no instructions. It is used only on x86-64, where it was measured, and
/// does nothing with MSVC.
template <bool When>
MMJ_NUMERICS_HD inline void keep_branch() noexcept
{
#if defined(__GNUC__) && defined(__x86_64__) && defined(__FAST_MATH__)
    if constexpr (When)
        __asm__("");
#endif
}

/// v, rounded once to `Real`, for code that will not be vectorised. The result is that of a plain cast.
///
/// The x86-64 conversion instruction writes only the lower part of its register, so it waits for whatever wrote
/// that register last. Compilers are meant to clear the register first. Clang (18 and 23) does not always do so,
/// and then a function called repeatedly waits for its own previous result, which can more than double its time.
/// So with Clang the two instructions are written out here. A loop over them cannot be vectorised.
template <class Real>
    requires std::same_as<Real, float> || std::same_as<Real, double>
MMJ_NUMERICS_HD inline Real scalar_cast(std::int64_t v) noexcept
{
#if defined(__clang__) && defined(__x86_64__) && !defined(__CUDA_ARCH__)
    Real y;
    if constexpr (std::same_as<Real, float>)
#if defined(__AVX__)
        __asm__("vxorps {%0, %0, %0|%0, %0, %0}\n\tvcvtsi2ss{q %1, %0, %0| %0, %0, %1}" : "=&x"(y) : "r"(v));
    else
        __asm__("vxorps {%0, %0, %0|%0, %0, %0}\n\tvcvtsi2sd{q %1, %0, %0| %0, %0, %1}" : "=&x"(y) : "r"(v));
#else
        __asm__("xorps {%0, %0|%0, %0}\n\tcvtsi2ss{q %1, %0| %0, %1}" : "=&x"(y) : "r"(v));
    else
        __asm__("xorps {%0, %0|%0, %0}\n\tcvtsi2sd{q %1, %0| %0, %1}" : "=&x"(y) : "r"(v));
#endif
    return y;
#else
    return static_cast<Real>(v);
#endif
}

/// The ways to convert an integer. All give the same result.
enum class Conversion
{
    Plain,   ///< A cast, which the compiler vectorises if the target can.
    Vector,  ///< In 16-bit halves, for a loop on a target with no vector conversion of 64-bit integers.
    Scalar   ///< scalar_cast(), for code that is never vectorised.
};

/// The way that suits a function of a square root.
inline constexpr Conversion for_sqrt = vector_sqrt ? Conversion::Vector : Conversion::Plain;

/// The way that suits a function of a logarithm.
inline constexpr Conversion for_log = vector_log ? Conversion::Vector : fast_log ? Conversion::Plain : Conversion::Scalar;

/// v, rounded once to `float`, by a cast or by scalar_cast().
template <Conversion How>
MMJ_NUMERICS_HD inline float cast_to_float(std::int64_t v) noexcept
{
    if constexpr (How == Conversion::Scalar)
        return scalar_cast<float>(v);
    else
        return static_cast<float>(v);
}

/// x, rounded once to `float`.
template <Conversion How>
MMJ_NUMERICS_HD inline float to_float(std::uint32_t x) noexcept
{
    if constexpr (How == Conversion::Vector)
        return static_cast<float>(static_cast<std::int32_t>(x >> 16)) * 0x1p16f +
               static_cast<float>(static_cast<std::int32_t>(x & 0xffffu));
    else
        return cast_to_float<How>(static_cast<std::int64_t>(x));
}

/// 2³² − x, rounded once to `float`.
template <Conversion How>
MMJ_NUMERICS_HD inline float complement_to_float(std::uint32_t x) noexcept
{
    if constexpr (How == Conversion::Vector)
    {
        // 2³² − x = ~x + 1. The 1 goes into the lower half, which can then be 2¹⁶, so nothing overflows.
        const std::uint32_t c = ~x;
        return static_cast<float>(static_cast<std::int32_t>(c >> 16)) * 0x1p16f +
               static_cast<float>(static_cast<std::int32_t>(c & 0xffffu) + 1);
    }
    else
        return cast_to_float<How>((std::int64_t{1} << 32) - x);
}

/// t − (2³² − x), exactly, for t = complement_to_float(x): what the rounding added. At most 128 in size.
///
/// The subtraction is in integers, so `-ffast-math` cannot simplify it away.
template <Conversion How>
MMJ_NUMERICS_HD inline float complement_rounding(std::uint32_t x, float t) noexcept
{
    if constexpr (How == Conversion::Vector)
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
        return cast_to_float<How>(static_cast<std::int64_t>(t) - ((std::int64_t{1} << 32) - x));
}

} // namespace mmj::numerics::transform::detail
