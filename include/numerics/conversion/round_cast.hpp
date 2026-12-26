// ═════════════════════════════════════════════════════════════════════════════
// round_cast.hpp — synopsis
// ═════════════════════════════════════════════════════════════════════════════
//
// Converts integers to floating-point with explicit rounding direction,
// bypassing the default round-to-nearest behavior of native casts.
//
// round_down — toward negative infinity
//    Round Down | Int -> Float | Exact
//    template<supported_float Float, supported_int Int>
//       requires exact_conversion<Int, Float>
//    Float round_down(Int input);
//
//    Round Down | Unsigned -> Float | Inexact
//    template<supported_float Float, supported_unsigned_int Int>
//       requires narrowing_conversion<Int, Float>
//    Float round_down(Int input);
//
//    Round Down | Signed -> Float | Inexact
//    template<supported_float Float, supported_signed_int Int>
//       requires narrowing_conversion<Int, Float>
//    Float round_down(Int input);
//
// round_down_limited — toward negative infinity, for 0 <= input < 2^Bits
//    Round Down | Unsigned -> Float | Caller promises the range
//    template<supported_float Float, int Bits, supported_unsigned_int Int>
//       requires (Bits >= 1 && Bits <= digits<Int>)
//    Float round_down_limited(Int input);
//
// round_up — toward positive infinity
//    Round Up | Int -> Float | Exact
//    template<supported_float Float, supported_int Int>
//       requires exact_conversion<Int, Float>
//    Float round_up(Int input);
//
//    Round Up | Unsigned -> Float | Inexact | Has wider type
//    template<supported_float Float, supported_unsigned_int Int>
//       requires narrowing_conversion<Int, Float> && has_wider_type<Int>
//    Float round_up(Int input);
//
//    Round Up | Unsigned -> Float | Inexact | No wider type (uses countl_zero + ldexp)
//    template<supported_float Float, supported_unsigned_int Int>
//       requires narrowing_conversion<Int, Float> && (!has_wider_type<Int>)
//    Float round_up(Int input);
//
//    Round Up | Signed -> Float | Inexact | Has wider type
//    template<supported_float Float, supported_signed_int Int>
//       requires narrowing_conversion<Int, Float> && has_wider_type<Int>
//    Float round_up(Int input);
//
//    Round Up | Signed -> Float | Inexact | No wider type (INT64_MIN special-cased)
//    template<supported_float Float, supported_signed_int Int>
//       requires narrowing_conversion<Int, Float> && (!has_wider_type<Int>)
//    Float round_up(Int input);
//
// round_truncate — toward zero (truncation)
//    Round Truncate | Unsigned -> Float
//    template<supported_float Float, supported_unsigned_int Int>
//    Float round_truncate(Int input);
//
//    Round Truncate | Signed -> Float
//    template<supported_float Float, supported_signed_int Int>
//    Float round_truncate(Int input);
//
// round_nearest — nearest, ties undefined
//    Round Nearest | Int -> Float
//    template<supported_float Float, supported_int Int>
//    Float round_nearest(Int input);
//
// round_cast — single entry point
//    Round Cast | Int -> Float | Down, Up, Nearest, or Truncate
//    template<supported_float Float, round_direction Direction, supported_int Int>
//    Float round_cast(Int input);
//
// ═════════════════════════════════════════════════════════════════════════════
/// @file
/// @brief `round_cast`: integer to floating point with a chosen rounding direction.
#pragma once

#include <bit>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>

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
struct wider {
private:
   using signed_type =
      std::conditional_t<(sizeof(T) == 1), int16_t,
      std::conditional_t<(sizeof(T) == 2), int32_t,
      std::conditional_t<(sizeof(T) == 4), int64_t, void>>>;
   template<typename S> struct with_sign {
      using type = std::conditional_t<std::is_signed_v<T>, S, std::make_unsigned_t<S>>;
   };
public:
   using type = typename std::conditional_t<std::is_void_v<signed_type>,
      std::type_identity<void>, with_sign<signed_type>>::type;
};

// ─────────────────────────────────────────────────────────────────────────────
// Helper aliases
// ─────────────────────────────────────────────────────────────────────────────

/// Number of base-radix digits `T` can represent, per `std::numeric_limits`.
template<typename T>
inline constexpr int digits = std::numeric_limits<T>::digits;

/// The next-larger integer type of the same signedness as `T`, or `void`
/// if none exists (see `wider`).
template<typename T>
using widen_t = typename wider<T>::type;

/// The signed version of `widen_t<T>`. Only valid when `has_wider_type<T>`;
/// use `widen_t<T>` to test for a wider type, since `make_signed<void>` is a
/// hard error rather than a substitution failure.
template<typename T>
using widen_signed_t = std::make_signed_t<widen_t<T>>;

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
concept twos_complement =
   std::integral<T> &&
   !std::same_as<std::remove_cv_t<T>, bool> &&
   (T(-1) == static_cast<T>(~T(0))) &&
   (static_cast<T>(std::numeric_limits<T>::min() + std::numeric_limits<T>::max()) == T(-1));

/// An integer type supported by this library.
template<typename T>
concept supported_int =
   twos_complement<T>;

/// A supported signed integer type.
template<typename T>
concept supported_signed_int =
   supported_int<T> &&
   std::signed_integral<T>;

/// A supported unsigned integer type.
template<typename T>
concept supported_unsigned_int =
   supported_int<T> &&
   std::unsigned_integral<T>;

/// Binary floating point — excludes decimal float types where digits is base-10.
template<typename T>
concept supported_float =
   std::floating_point<T> &&
   (std::numeric_limits<T>::radix == 2);

/// Conversion is always exact — int precision fits within float significand.
template<typename Int, typename Float>
concept exact_conversion =
   supported_int<Int> &&
   supported_float<Float> &&
   (digits<Int> <= digits<Float>);

/// Conversion requires rounding — int has more precision bits than float significand.
template<typename Int, typename Float>
concept narrowing_conversion =
   supported_int<Int> &&
   supported_float<Float> &&
   (digits<Int> > digits<Float>);

/// Whether `Int` has a portable wider integer type available (i.e. not `(u)int64_t`).
template<typename Int>
concept has_wider_type =
   supported_int<Int> &&
   !std::is_void_v<widen_t<Int>>;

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
// down, then negating back — see its section for details.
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
template<detail::supported_float Float, detail::supported_int Int>
   requires detail::exact_conversion<Int, Float>
Float round_down(Int input) {
   return Float(input);
}

/// Round Down | Unsigned -> Float | Inexact
/// Converts `input` to `Float`, rounding toward negative infinity.
template<detail::supported_float Float, detail::supported_unsigned_int Int>
   requires detail::narrowing_conversion<Int, Float>
Float round_down(Int input) {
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
template<detail::supported_float Float, detail::supported_signed_int Int>
   requires detail::narrowing_conversion<Int, Float>
Float round_down(Int input) {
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
template<detail::supported_float Float, int Bits, detail::supported_unsigned_int Int>
   requires (Bits >= 1 && Bits <= detail::digits<Int>)
Float round_down_limited(Int input) {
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
template<detail::supported_float Float, detail::supported_int Int>
   requires detail::exact_conversion<Int, Float>
Float round_up(Int input) {
   return Float(input);
}

/// Round Up | Unsigned -> Float | Inexact | Has wider type
/// Converts `input` to `Float`, rounding toward positive infinity.
template<detail::supported_float Float, detail::supported_unsigned_int Int>
   requires detail::narrowing_conversion<Int, Float> && detail::has_wider_type<Int>
Float round_up(Int input) {
   using Wide = detail::widen_signed_t<Int>;

   Wide negative = -Wide(input);
   Wide mask     = Wide(input) >> detail::digits<Float>;
   Wide upper    = negative & ~mask;

   return -Float(upper);
}

/// Round Up | Unsigned -> Float | Inexact | No wider type
/// Converts `input` to `Float`, rounding toward positive infinity.
/// Truncates to the significand width, adds one if any discarded bit was
/// set, and scales back with `ldexp`. Inputs that already fit in the
/// significand (including zero) are converted directly.
template<detail::supported_float Float, detail::supported_unsigned_int Int>
   requires detail::narrowing_conversion<Int, Float> && (!detail::has_wider_type<Int>)
Float round_up(Int input) {
   constexpr int Precision = detail::digits<Float>;

   const int bits = std::numeric_limits<Int>::digits
                  - std::countl_zero(input);

   if (bits <= Precision)
      return Float(input);

   const int shift = bits - Precision;

   const Int truncated = input >> shift;
   const Int remainder = input & ((Int(1) << shift) - 1);

   return std::ldexp(
       Float(truncated + (remainder != 0)),
       shift
   );
}

/// Round Up | Signed -> Float | Inexact | Has wider type
/// Converts `input` to `Float`, rounding toward positive infinity.
///
/// @tparam Float The result type, a binary floating-point type.
/// @tparam Int The integer type.
/// @param input The value to convert.
/// @return `input` rounded towards positive infinity, as `Float`.
template<detail::supported_float Float, detail::supported_signed_int Int>
   requires detail::narrowing_conversion<Int, Float> && detail::has_wider_type<Int>
Float round_up(Int input) {
   using Wide = detail::widen_signed_t<Int>;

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
template<detail::supported_float Float, detail::supported_signed_int Int>
   requires detail::narrowing_conversion<Int, Float> && (!detail::has_wider_type<Int>)
Float round_up(Int input) {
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
template<detail::supported_float Float, detail::supported_unsigned_int Int>
Float round_truncate(Int input) {
   return round_down<Float>(input);
}

/// Round Truncate | Signed -> Float
/// Converts `input` to `Float`, truncating toward zero: toward negative
/// infinity for non-negative `input`, toward positive infinity for
/// negative `input`.
template<detail::supported_float Float, detail::supported_signed_int Int>
Float round_truncate(Int input) {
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
template<detail::supported_float Float, detail::supported_int Int>
Float round_nearest(Int input) {
   static_assert(std::numeric_limits<Float>::round_style == std::round_to_nearest,
                  "round_nearest assumes a round-to-nearest floating point type");
   return static_cast<Float>(input);
}

// ─────────────────────────────────────────────────────────────────────────────
// round_cast — single entry point
// ─────────────────────────────────────────────────────────────────────────────

/// @brief Rounding direction for `round_cast`.
enum class round_direction {
    /// Towards negative infinity: the largest float not above the input.
    down,
    /// Towards positive infinity: the smallest float not below the input.
    up,
    /// To nearest, using the platform's conversion (ties are implementation-defined).
    nearest,
    /// Towards zero.
    truncate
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
/// float lo = round_cast<float, round_direction::down>(n);   // largest float <= n
/// float hi = round_cast<float, round_direction::up>(n);     // smallest float >= n
/// @endcode
///
/// @see [Timings](results.html#round-cast)
template<detail::supported_float Float, round_direction Direction, detail::supported_int Int>
Float round_cast(Int input) {
   if constexpr (Direction == round_direction::down) {
       return round_down<Float>(input);
   }

   if constexpr (Direction == round_direction::up) {
       return round_up<Float>(input);
   }

   if constexpr (Direction == round_direction::nearest) {
       return round_nearest<Float>(input);
   }

   if constexpr (Direction == round_direction::truncate) {
       return round_truncate<Float>(input);
   }
}

} // namespace mmj::numerics
