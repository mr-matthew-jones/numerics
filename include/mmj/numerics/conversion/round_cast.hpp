// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// conversion/round_cast.hpp
//
// ═════════════════════════════════════════════════════════════════════════════
// round_cast.hpp — synopsis
// ═════════════════════════════════════════════════════════════════════════════
//
// Converts integers to floating-point with explicit rounding direction,
// bypassing the default round-to-nearest behavior of native casts.
//
// round_down — toward negative infinity
//    Round Down | Int -> Float | Exact
//    template<SupportedFloat Float, SupportedInt Int>
//       requires ExactConversion<Int, Float>
//    Float round_down(Int input);
//
//    Round Down | Unsigned -> Float | Inexact
//    template<SupportedFloat Float, SupportedUnsignedInt Int>
//       requires NarrowingConversion<Int, Float>
//    Float round_down(Int input);
//
//    Round Down | Signed -> Float | Inexact
//    template<SupportedFloat Float, SupportedSignedInt Int>
//       requires NarrowingConversion<Int, Float>
//    Float round_down(Int input);
//
// round_down_limited — toward negative infinity, for 0 <= input < 2^Bits
//    Round Down | Unsigned -> Float | Caller promises the range
//    template<SupportedFloat Float, int Bits, SupportedUnsignedInt Int>
//       requires (Bits >= 1 && Bits <= digits<Int>)
//    Float round_down_limited(Int input);
//
// round_up — toward positive infinity
//    Round Up | Int -> Float | Exact
//    template<SupportedFloat Float, SupportedInt Int>
//       requires ExactConversion<Int, Float>
//    Float round_up(Int input);
//
//    Round Up | Unsigned -> Float | Inexact | Has wider type
//    template<SupportedFloat Float, SupportedUnsignedInt Int>
//       requires NarrowingConversion<Int, Float> && HasWiderType<Int>
//    Float round_up(Int input);
//
//    Round Up | Unsigned -> Float | Inexact | No wider type (adjusts the bits in place)
//    template<SupportedFloat Float, SupportedUnsignedInt Int>
//       requires NarrowingConversion<Int, Float> && (!HasWiderType<Int>)
//    Float round_up(Int input);
//
//    Round Up | Signed -> Float | Inexact | Has wider type
//    template<SupportedFloat Float, SupportedSignedInt Int>
//       requires NarrowingConversion<Int, Float> && HasWiderType<Int>
//    Float round_up(Int input);
//
//    Round Up | Signed -> Float | Inexact | No wider type (INT64_MIN special-cased)
//    template<SupportedFloat Float, SupportedSignedInt Int>
//       requires NarrowingConversion<Int, Float> && (!HasWiderType<Int>)
//    Float round_up(Int input);
//
// round_truncate — toward zero (truncation)
//    Round Truncate | Unsigned -> Float
//    template<SupportedFloat Float, SupportedUnsignedInt Int>
//    Float round_truncate(Int input);
//
//    Round Truncate | Signed -> Float
//    template<SupportedFloat Float, SupportedSignedInt Int>
//    Float round_truncate(Int input);
//
// round_nearest — nearest, ties undefined
//    Round Nearest | Int -> Float
//    template<SupportedFloat Float, SupportedInt Int>
//    Float round_nearest(Int input);
//
// round_cast — single entry point
//    Round Cast | Int -> Float | Down, Up, Nearest, or Truncate
//    template<SupportedFloat Float, RoundDirection Direction, SupportedInt Int>
//    Float round_cast(Int input);
//
// ═════════════════════════════════════════════════════════════════════════════
/// @file
/// @brief `round_cast`: integer to floating point with a chosen rounding direction.
#pragma once

#include <cassert>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "../detail/host_device.hpp"

/// @brief Directed-rounding casts, fixed-point casts and accurate distribution sampling.
namespace mmj::numerics {

// Implementation details: type traits and concepts used to select overloads.
namespace detail {

// ─────────────────────────────────────────────────────────────────────────────
// Wider type traits
// ─────────────────────────────────────────────────────────────────────────────

/// Maps an integer type to the next-larger integer type of the same
/// signedness, chosen by size so that every standard integer type is covered
/// (including `long` vs `long long` and the character types). `type` is
/// `void` for 64-bit and wider types, which have no portable wider
/// counterpart.
template<typename T>
struct Wider {
private:
   using SignedType =
      std::conditional_t<(sizeof(T) == 1), int16_t,
      std::conditional_t<(sizeof(T) == 2), int32_t,
      std::conditional_t<(sizeof(T) == 4), int64_t, void>>>;
   template<typename S> struct WithSign {
      using type = std::conditional_t<std::is_signed_v<T>, S, std::make_unsigned_t<S>>;
   };
public:
   using type = typename std::conditional_t<std::is_void_v<SignedType>,
      std::type_identity<void>, WithSign<SignedType>>::type;
};

// ─────────────────────────────────────────────────────────────────────────────
// Helper aliases
// ─────────────────────────────────────────────────────────────────────────────

/// Number of base-radix digits `T` can represent, per `std::numeric_limits`.
template<typename T>
inline constexpr int digits = std::numeric_limits<T>::digits;

/// The next-larger integer type of the same signedness as `T`, or `void`
/// if none exists (see `Wider`).
template<typename T>
using Widen = typename Wider<T>::type;

/// The signed version of `Widen<T>`. Only valid when `HasWiderType<T>`;
/// use `Widen<T>` to test for a wider type, since `make_signed<void>` is a
/// hard error rather than a substitution failure.
template<typename T>
using WidenSigned = std::make_signed_t<Widen<T>>;

// ─────────────────────────────────────────────────────────────────────────────
// Concepts
// ─────────────────────────────────────────────────────────────────────────────

/// Verify two's complement representation — valid for exotic integer types
/// since C++20 guarantees this only for built-in signed integer types.
///
/// Both comparisons are cast back to `T`, because types narrower than `int`
/// are promoted first: without the casts `~T(0)` is `int(-1)`, which never
/// equals `uint8_t(-1)`, and every 8 and 16-bit type would be rejected.
/// `bool` is excluded explicitly, since it otherwise satisfies both checks.
template<typename T>
concept TwosComplement =
   std::integral<T> &&
   !std::same_as<std::remove_cv_t<T>, bool> &&
   (T(-1) == static_cast<T>(~T(0))) &&
   (static_cast<T>(std::numeric_limits<T>::min() + std::numeric_limits<T>::max()) == T(-1));

/// An integer type supported by this library.
template<typename T>
concept SupportedInt =
   TwosComplement<T>;

/// A supported signed integer type.
template<typename T>
concept SupportedSignedInt =
   SupportedInt<T> &&
   std::signed_integral<T>;

/// A supported unsigned integer type.
template<typename T>
concept SupportedUnsignedInt =
   SupportedInt<T> &&
   std::unsigned_integral<T>;

/// Binary floating point — excludes decimal float types where digits is base-10.
template<typename T>
concept SupportedFloat =
   std::floating_point<T> &&
   (std::numeric_limits<T>::radix == 2);

/// Conversion is always exact — int precision fits within float significand.
template<typename Int, typename Float>
concept ExactConversion =
   SupportedInt<Int> &&
   SupportedFloat<Float> &&
   (digits<Int> <= digits<Float>);

/// Conversion requires rounding — int has more precision bits than float significand.
template<typename Int, typename Float>
concept NarrowingConversion =
   SupportedInt<Int> &&
   SupportedFloat<Float> &&
   (digits<Int> > digits<Float>);

/// Whether `Int` has a portable wider integer type available (i.e. not `(u)int64_t`).
template<typename Int>
concept HasWiderType =
   SupportedInt<Int> &&
   !std::is_void_v<Widen<Int>>;

} // namespace detail

// ─────────────────────────────────────────────────────────────────────────────
// round_down — toward negative infinity
// ─────────────────────────────────────────────────────────────────────────────
//
// The masking trick below is easy to misread as broken, so it's worth
// spelling out why it works.
//
// A native int-to-float cast rounds to nearest by default. Getting a
// directed rounding mode without touching the runtime float environment
// (fesetround is expensive, often disabled, and leaks into unrelated code)
// means instead manipulating the integer so that the *default* round-to-
// nearest cast happens to produce the desired result.
//
// When an integer converts to float, the hardware finds the leading one
// bit; the mantissa captures the following `digits<Float>` bits, and the
// bit immediately after that — the guard bit — decides whether the result
// rounds up or down (together with the round/sticky bits below it, which
// only matter for breaking a guard-bit tie). To force the conversion to
// round down unconditionally, it is both necessary and sufficient to clear
// the guard bit: this places the adjusted value strictly below the
// halfway point, so the round and sticky bits become irrelevant.
//
// The guard bit sits exactly `digits<Float>` positions below the leading
// one, but its absolute position moves with the input, since it depends on
// where that leading one is. Rather than locating the leading bit
// explicitly (clz + variable shift), shifting the *original* input right
// by `digits<Float>` produces a mask whose bits cover everything from the
// guard bit downward — because every bit below the leading one shifts by
// the same amount the guard bit would. ANDing the input with the complement
// of that mask clears exactly the guard/round/sticky region and leaves the
// mantissa bits untouched:
//
//   input : 0001 mmmm mmmm mmmm mmmm mmmm mmmg rsss   (3 leading zeros, 32-bit)
//   mask  : 0000 0000 0000 0000 0000 0000 0001 mmmm   mask = input >> digits<Float>
//   lower : 0001 mmmm mmmm mmmm mmmm mmmm mmm0 ????   lower = input & ~mask
//                                            ^
//                                   guard bit cleared
//
// (mask stores the uninverted shifted value; `~mask` is applied at each use
// site, which compiles to a single ANDC/BIC-style instruction on most ISAs.)
//
// For inputs that already fit exactly in the significand (digits<Int> <=
// digits<Float>, handled by the Exact overload below), `mask` would be zero
// and the operation is a no-op — which is why that case is split out rather
// than folded into this one.
//
// The signed overload below reduces to the same trick by first computing a
// two's-complement magnitude (see its comment for why `~input` is used in
// place of `-input`), masking that magnitude to find where the guard bit
// falls, and applying the resulting mask to the original (signed) input.
// `round_up` mirrors this by negating, masking as if rounding the negation
// down, then negating back. Unsigned 64-bit inputs have no wider signed type to
// negate in, so that overload gets the same result with unsigned arithmetic.
//
// Credit: this is the same technique used in OpenQMC's `uintToFloat`
// (Keller/Wächter/Binder-equivalent result via integer adjustment instead
// of manual exponent/mantissa bit manipulation), generalized here from a
// fixed 24-bit shift to the shift implied by `digits<Float>` for any
// supported integer/float pairing.

/// Round Down | Int -> Float | Exact
/// Converts `input` to `Float` exactly (no rounding needed).
///
/// @tparam Float The result type, a binary floating-point type.
/// @tparam Int The integer type.
/// @param input The value to convert.
/// @return `input` rounded towards negative infinity, as `Float`.
template<detail::SupportedFloat Float, detail::SupportedInt Int>
   requires detail::ExactConversion<Int, Float>
MMJ_NUMERICS_HD Float round_down(Int input) {
   return Float(input);
}

/// Round Down | Unsigned -> Float | Inexact
/// Converts `input` to `Float`, rounding toward negative infinity.
template<detail::SupportedFloat Float, detail::SupportedUnsignedInt Int>
   requires detail::NarrowingConversion<Int, Float>
MMJ_NUMERICS_HD Float round_down(Int input) {
   Int mask  = input >> detail::digits<Float>;
   Int lower = input & ~mask;
   return Float(lower);
}

/// Round Down | Signed -> Float | Inexact
/// Converts `input` to `Float`, rounding toward negative infinity.
///
/// @tparam Float The result type, a binary floating-point type.
/// @tparam Int The integer type.
/// @param input The value to convert.
/// @return `input` rounded towards negative infinity, as `Float`.
template<detail::SupportedFloat Float, detail::SupportedSignedInt Int>
   requires detail::NarrowingConversion<Int, Float>
MMJ_NUMERICS_HD Float round_down(Int input) {
   // magnitude is |input| for positive, |input|-1 for negative.
   // ~input avoids overflow at INT_MIN; the approximation is sufficient
   // since any difference only affects bits below the guard bit.
   Int magnitude = input >= 0 ? input : ~input;
   Int mask      = magnitude >> detail::digits<Float>;
   Int lower     = input & ~mask;
   return Float(lower);
}

// ─────────────────────────────────────────────────────────────────────────────
// round_down_limited — toward negative infinity, for inputs of known range
// ─────────────────────────────────────────────────────────────────────────────
//
// Knowing that 0 <= input < 2^Bits allows two savings over round_down:
//   - no mask, if every such value fits in the significand;
//   - the conversion from int32_t, whatever the input type, if Bits < 32. Before AVX-512, x86 has
//     no vector instruction for converting any other integer type.

/// @brief Rounds down an unsigned integer that the caller knows is in [0, 2^Bits).
///
/// Gives the same result as `round_down<Float>(input)`, usually faster in a vectorised loop. The
/// largest gain is for 64-bit inputs with `Bits` ≤ 32.
///
/// @tparam Float The result type, a binary floating-point type.
/// @tparam Bits The number of value bits, from 1 to the number that `Int` can hold.
/// @tparam Int The unsigned integer type.
/// @param input The value to convert.
/// @pre 0 ≤ `input` < 2^Bits. This is checked by `assert`; without it, the result for any other
///      input is unspecified.
/// @return `input` rounded towards negative infinity, as `Float`.
///
/// @code
/// std::uint64_t n = bits >> 33;               // below 2^31
/// float lo = round_down_limited<float, 31>(n);  // the same as round_down<float>(n)
/// @endcode
template<detail::SupportedFloat Float, int Bits, detail::SupportedUnsignedInt Int>
   requires (Bits >= 1 && Bits <= detail::digits<Int>)
MMJ_NUMERICS_HD Float round_down_limited(Int input) {
   [[maybe_unused]] constexpr Int max = std::numeric_limits<Int>::max() >> (detail::digits<Int> - Bits);
   assert(input <= max && "round_down_limited: input is outside [0, 2^Bits)");

   if constexpr (Bits < 32) {
      const auto narrow = static_cast<std::uint32_t>(input);
      if constexpr (Bits <= detail::digits<Float>)
         return Float(static_cast<std::int32_t>(narrow));
      else
         return Float(static_cast<std::int32_t>(narrow & ~(narrow >> detail::digits<Float>)));
   } else if constexpr (Bits == 32) {
      return round_down<Float>(static_cast<std::uint32_t>(input));
   } else if constexpr (Bits < 64 && Bits <= detail::digits<Float>) {
      return Float(static_cast<std::int64_t>(input));
   } else {
      return round_down<Float>(input);
   }
}

// ─────────────────────────────────────────────────────────────────────────────
// round_up — toward positive infinity
// ─────────────────────────────────────────────────────────────────────────────

/// Round Up | Int -> Float | Exact
/// Converts `input` to `Float` exactly (no rounding needed).
///
/// @tparam Float The result type, a binary floating-point type.
/// @tparam Int The integer type.
/// @param input The value to convert.
/// @return `input` rounded towards positive infinity, as `Float`.
template<detail::SupportedFloat Float, detail::SupportedInt Int>
   requires detail::ExactConversion<Int, Float>
MMJ_NUMERICS_HD Float round_up(Int input) {
   return Float(input);
}

/// Round Up | Unsigned -> Float | Inexact | Has wider type
/// Converts `input` to `Float`, rounding toward positive infinity.
template<detail::SupportedFloat Float, detail::SupportedUnsignedInt Int>
   requires detail::NarrowingConversion<Int, Float> && detail::HasWiderType<Int>
MMJ_NUMERICS_HD Float round_up(Int input) {
   using Wide = detail::WidenSigned<Int>;

   Wide negative = -Wide(input);
   Wide mask     = Wide(input) >> detail::digits<Float>;
   Wide upper    = negative & ~mask;

   return -Float(upper);
}

/// Round Up | Unsigned -> Float | Inexact | No wider type
/// Converts `input` to `Float`, rounding toward positive infinity.
template<detail::SupportedFloat Float, detail::SupportedUnsignedInt Int>
   requires detail::NarrowingConversion<Int, Float> && (!detail::HasWiderType<Int>)
MMJ_NUMERICS_HD Float round_up(Int input) {
   // There is no wider signed type to negate in, but in two's complement
   //    -(-input & ~mask) == ((input - 1) | mask) + 1,
   // which needs only unsigned arithmetic. Setting the guard bit of input - 1 makes the cast round
   // up, to the first float at or above input. For input = 0 the subtraction wraps and the final
   // + 1 wraps back to 0.
   //
   // The final + 1 would overflow for the largest inputs, so when the top bit is set, the lowest
   // bit is set instead. Either one puts the value strictly above the halfway point. Setting the
   // bit is enough there because the guard bit is then above the lowest bit, which the
   // static_assert checks.
   static_assert(detail::digits<Int> - detail::digits<Float> >= 2);

   Int top   = input >> (detail::digits<Int> - 1);
   Int mask  = input >> detail::digits<Float>;
   Int upper = ((input - 1) | mask | top) + (top ^ 1);

   return Float(upper);
}

/// Round Up | Signed -> Float | Inexact | Has wider type
/// Converts `input` to `Float`, rounding toward positive infinity.
///
/// @tparam Float The result type, a binary floating-point type.
/// @tparam Int The integer type.
/// @param input The value to convert.
/// @return `input` rounded towards positive infinity, as `Float`.
template<detail::SupportedFloat Float, detail::SupportedSignedInt Int>
   requires detail::NarrowingConversion<Int, Float> && detail::HasWiderType<Int>
MMJ_NUMERICS_HD Float round_up(Int input) {
   using Wide = detail::WidenSigned<Int>;

   Wide negative  = -Wide(input);
   Wide magnitude = input >= 0 ? Wide(input) : Wide(~input);
   Wide mask      = magnitude >> detail::digits<Float>;
   Wide upper     = negative & ~mask;

   return -Float(upper);
}

/// Round Up | Signed -> Float | Inexact | No wider type (INT64_MIN special-cased)
/// Converts `input` to `Float`, rounding toward positive infinity.
/// `int64_t` has no portable wider type; `INT64_MIN` is handled as a
/// special case since it is an exact power of 2, representable in any
/// binary float.
///
/// @tparam Float The result type, a binary floating-point type.
/// @tparam Int The integer type.
/// @param input The value to convert.
/// @return `input` rounded towards positive infinity, as `Float`.
template<detail::SupportedFloat Float, detail::SupportedSignedInt Int>
   requires detail::NarrowingConversion<Int, Float> && (!detail::HasWiderType<Int>)
MMJ_NUMERICS_HD Float round_up(Int input) {
   constexpr auto min = std::numeric_limits<Int>::min();
   if (input == min)
       return Float(min);

   Int negative  = -input;
   Int magnitude = input >= 0 ? input : ~input;
   Int mask      = magnitude >> detail::digits<Float>;
   Int upper     = negative & ~mask;

   return -Float(upper);
}

// ─────────────────────────────────────────────────────────────────────────────
// round_truncate — toward zero (truncation)
// ─────────────────────────────────────────────────────────────────────────────

/// Round Truncate | Unsigned -> Float
/// Converts `input` to `Float`, truncating toward zero. For unsigned types
/// this is identical to rounding toward negative infinity.
///
/// @tparam Float The result type, a binary floating-point type.
/// @tparam Int The integer type.
/// @param input The value to convert.
/// @return `input` rounded towards zero, as `Float`.
template<detail::SupportedFloat Float, detail::SupportedUnsignedInt Int>
MMJ_NUMERICS_HD Float round_truncate(Int input) {
   return round_down<Float>(input);
}

/// Round Truncate | Signed -> Float
/// Converts `input` to `Float`, truncating toward zero: toward negative
/// infinity for non-negative `input`, toward positive infinity for
/// negative `input`.
template<detail::SupportedFloat Float, detail::SupportedSignedInt Int>
MMJ_NUMERICS_HD Float round_truncate(Int input) {
   return input >= 0 ? round_down<Float>(input) : round_up<Float>(input);
}

// ─────────────────────────────────────────────────────────────────────────────
// round_nearest — nearest, ties undefined
// ─────────────────────────────────────────────────────────────────────────────

/// Round Nearest | Int -> Float
/// Converts `input` to `Float` using the platform's native conversion.
///
/// The C++ standard leaves the tie-breaking rule for integer-to-floating-point
/// conversion implementation-defined — unlike `round_down`/`round_up`/
/// `round_truncate`, which are exact and portable by construction. The
/// `static_assert` below only confirms the platform's floating-point
/// *arithmetic* rounds to nearest; it is a best-effort sanity check, not a
/// guarantee about conversion tie-breaking.
///
/// @tparam Float The result type, a binary floating-point type.
/// @tparam Int The integer type.
/// @param input The value to convert.
/// @return `input` rounded to nearest, as `Float`.
template<detail::SupportedFloat Float, detail::SupportedInt Int>
MMJ_NUMERICS_HD Float round_nearest(Int input) {
   static_assert(std::numeric_limits<Float>::round_style == std::round_to_nearest,
                  "round_nearest assumes a round-to-nearest floating point type");
   return static_cast<Float>(input);
}

// ─────────────────────────────────────────────────────────────────────────────
// round_cast — single entry point
// ─────────────────────────────────────────────────────────────────────────────

/// @brief Rounding direction for `round_cast`.
enum class RoundDirection {
    /// Towards negative infinity: the largest float not above the input.
    Down,
    /// Towards positive infinity: the smallest float not below the input.
    Up,
    /// To nearest, using the platform's conversion (ties are implementation-defined).
    Nearest,
    /// Towards zero.
    Truncate
};

/// @brief Converts an integer to `Float`, rounding in the direction `Direction`.
///
/// Works on the integer bits, so it neither reads nor changes the floating-point environment
/// and is safe among code that relies on round to nearest. Forwards to `round_down`,
/// `round_up`, `round_nearest` or `round_truncate`.
///
/// @tparam Float The result type, a binary floating-point type.
/// @tparam Direction The rounding direction.
/// @tparam Int Any standard integer type, signed or unsigned.
/// @param input The value to convert.
/// @return `input` rounded to `Float` in the direction `Direction`.
///
/// @code
/// std::uint64_t n = 0x1234'5678'9abc'def1;
/// float lo = round_cast<float, RoundDirection::Down>(n);   // largest float <= n
/// float hi = round_cast<float, RoundDirection::Up>(n);     // smallest float >= n
/// @endcode
///
/// @see [Timings](results.html#round-cast)
template<detail::SupportedFloat Float, RoundDirection Direction, detail::SupportedInt Int>
MMJ_NUMERICS_HD Float round_cast(Int input) {
   if constexpr (Direction == RoundDirection::Down) {
       return round_down<Float>(input);
   }

   if constexpr (Direction == RoundDirection::Up) {
       return round_up<Float>(input);
   }

   if constexpr (Direction == RoundDirection::Nearest) {
       return round_nearest<Float>(input);
   }

   if constexpr (Direction == RoundDirection::Truncate) {
       return round_truncate<Float>(input);
   }
}

} // namespace mmj::numerics
