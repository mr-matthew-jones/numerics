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
//    Round Up | Unsigned -> Float | Inexact | No wider type (uses countl_zero + ldexp)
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
#pragma once

#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>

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
inline constexpr int Digits = std::numeric_limits<T>::digits;

/// The next-larger integer type of the same signedness as `T`, or `void`
/// if none exists (see `wider`).
template<typename T>
using Widen = typename wider<T>::type;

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
   (Digits<Int> <= Digits<Float>);

/// Conversion requires rounding — int has more precision bits than float significand.
template<typename Int, typename Float>
concept NarrowingConversion =
   SupportedInt<Int> &&
   SupportedFloat<Float> &&
   (Digits<Int> > Digits<Float>);

/// Whether `Int` has a portable wider integer type available (i.e. not `(u)int64_t`).
template<typename Int>
concept HasWiderType =
   SupportedInt<Int> &&
   !std::is_void_v<Widen<Int>>;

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
// bit; the mantissa captures the following `Digits<Float>` bits, and the
// bit immediately after that — the guard bit — decides whether the result
// rounds up or down (together with the round/sticky bits below it, which
// only matter for breaking a guard-bit tie). To force the conversion to
// round down unconditionally, it is both necessary and sufficient to clear
// the guard bit: this places the adjusted value strictly below the
// halfway point, so the round and sticky bits become irrelevant.
//
// The guard bit sits exactly `Digits<Float>` positions below the leading
// one, but its absolute position moves with the input, since it depends on
// where that leading one is. Rather than locating the leading bit
// explicitly (clz + variable shift), shifting the *original* input right
// by `Digits<Float>` produces a mask whose bits cover everything from the
// guard bit downward — because every bit below the leading one shifts by
// the same amount the guard bit would. ANDing the input with the complement
// of that mask clears exactly the guard/round/sticky region and leaves the
// mantissa bits untouched:
//
//   input : 0001 mmmm mmmm mmmm mmmm mmmm mmmg rsss   (3 leading zeros, 32-bit)
//   mask  : 0000 0000 0000 0000 0000 0000 0001 mmmm   mask = input >> Digits<Float>
//   lower : 0001 mmmm mmmm mmmm mmmm mmmm mmm0 ????   lower = input & ~mask
//                                            ^
//                                   guard bit cleared
//
// (mask stores the uninverted shifted value; `~mask` is applied at each use
// site, which compiles to a single ANDC/BIC-style instruction on most ISAs.)
//
// For inputs that already fit exactly in the significand (Digits<Int> <=
// Digits<Float>, handled by the Exact overload below), `mask` would be zero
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
// fixed 24-bit shift to the shift implied by `Digits<Float>` for any
// supported integer/float pairing.

/// Round Down | Int -> Float | Exact
/// Converts `input` to `Float` exactly (no rounding needed).
template<SupportedFloat Float, SupportedInt Int>
   requires ExactConversion<Int, Float>
Float round_down(Int input) {
   return Float(input);
}

/// Round Down | Unsigned -> Float | Inexact
/// Converts `input` to `Float`, rounding toward negative infinity.
template<SupportedFloat Float, SupportedUnsignedInt Int>
   requires NarrowingConversion<Int, Float>
Float round_down(Int input) {
   Int mask  = input >> Digits<Float>;
   Int lower = input & ~mask;
   return Float(lower);
}

/// Round Down | Signed -> Float | Inexact
/// Converts `input` to `Float`, rounding toward negative infinity.
template<SupportedFloat Float, SupportedSignedInt Int>
   requires NarrowingConversion<Int, Float>
Float round_down(Int input) {
   // magnitude is |input| for positive, |input|-1 for negative.
   // ~input avoids overflow at INT_MIN; the approximation is sufficient
   // since any difference only affects bits below the guard bit.
   Int magnitude = input >= 0 ? input : ~input;
   Int mask      = magnitude >> Digits<Float>;
   Int lower     = input & ~mask;
   return Float(lower);
}

// ─────────────────────────────────────────────────────────────────────────────
// round_up — toward positive infinity
// ─────────────────────────────────────────────────────────────────────────────

/// Round Up | Int -> Float | Exact
/// Converts `input` to `Float` exactly (no rounding needed).
template<SupportedFloat Float, SupportedInt Int>
   requires ExactConversion<Int, Float>
Float round_up(Int input) {
   return Float(input);
}

/// Round Up | Unsigned -> Float | Inexact | Has wider type
/// Converts `input` to `Float`, rounding toward positive infinity.
template<SupportedFloat Float, SupportedUnsignedInt Int>
   requires NarrowingConversion<Int, Float> && HasWiderType<Int>
Float round_up(Int input) {
   using Wide = WidenSigned<Int>;

   Wide negative = -Wide(input);
   Wide mask     = Wide(input) >> Digits<Float>;
   Wide upper    = negative & ~mask;

   return -Float(upper);
}

/// Round Up | Unsigned -> Float | Inexact | No wider type
/// Converts `input` to `Float`, rounding toward positive infinity.
/// Truncates to the significand width, adds one if any discarded bit was
/// set, and scales back with `ldexp`. Inputs that already fit in the
/// significand (including zero) are converted directly.
template<SupportedFloat Float, SupportedUnsignedInt Int>
   requires NarrowingConversion<Int, Float> && (!HasWiderType<Int>)
Float round_up(Int input) {
   constexpr int Precision = Digits<Float>;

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
template<SupportedFloat Float, SupportedSignedInt Int>
   requires NarrowingConversion<Int, Float> && HasWiderType<Int>
Float round_up(Int input) {
   using Wide = WidenSigned<Int>;

   Wide negative  = -Wide(input);
   Wide magnitude = input >= 0 ? Wide(input) : Wide(~input);
   Wide mask      = magnitude >> Digits<Float>;
   Wide upper     = negative & ~mask;

   return -Float(upper);
}

/// Round Up | Signed -> Float | Inexact | No wider type (INT64_MIN special-cased)
/// Converts `input` to `Float`, rounding toward positive infinity.
/// `int64_t` has no portable wider type; `INT64_MIN` is handled as a
/// special case since it is an exact power of 2, representable in any
/// binary float.
template<SupportedFloat Float, SupportedSignedInt Int>
   requires NarrowingConversion<Int, Float> && (!HasWiderType<Int>)
Float round_up(Int input) {
   constexpr auto min = std::numeric_limits<Int>::min();
   if (input == min)
       return Float(min);

   Int negative  = -input;
   Int magnitude = input >= 0 ? input : ~input;
   Int mask      = magnitude >> Digits<Float>;
   Int upper     = negative & ~mask;

   return -Float(upper);
}

// ─────────────────────────────────────────────────────────────────────────────
// round_truncate — toward zero (truncation)
// ─────────────────────────────────────────────────────────────────────────────

/// Round Truncate | Unsigned -> Float
/// Converts `input` to `Float`, truncating toward zero. For unsigned types
/// this is identical to rounding toward negative infinity.
template<SupportedFloat Float, SupportedUnsignedInt Int>
Float round_truncate(Int input) {
   return round_down<Float>(input);
}

/// Round Truncate | Signed -> Float
/// Converts `input` to `Float`, truncating toward zero: toward negative
/// infinity for non-negative `input`, toward positive infinity for
/// negative `input`.
template<SupportedFloat Float, SupportedSignedInt Int>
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
template<SupportedFloat Float, SupportedInt Int>
Float round_nearest(Int input) {
   static_assert(std::numeric_limits<Float>::round_style == std::round_to_nearest,
                  "round_nearest assumes a round-to-nearest floating point type");
   return static_cast<Float>(input);
}

// ─────────────────────────────────────────────────────────────────────────────
// round_cast — single entry point
// ─────────────────────────────────────────────────────────────────────────────

/// Rounding direction for `round_cast`.
enum class RoundDirection { Down, Up, Nearest, Truncate };

/// Round Cast | Int -> Float | Down, Up, Nearest, or Truncate
/// Converts `input` to `Float`, rounding toward negative infinity, positive
/// infinity, nearest (ties undefined), or zero per `Direction`. Single
/// entry point forwarding to `round_down`/`round_up`/`round_nearest`/
/// `round_truncate`.
template<SupportedFloat Float, RoundDirection Direction, SupportedInt Int>
Float round_cast(Int input) {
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

// ═════════════════════════════════════════════════════════════════════════════
// Reference implementations (for testing)
// ═════════════════════════════════════════════════════════════════════════════
//
// `round_down`/`round_up`/`round_truncate`/`round_nearest` above are fast but
// rely on bit-level reasoning that's easy to get subtly wrong. The functions
// below are slow, "obviously correct by inspection" equivalents, meant only
// for testing the fast versions against — not for production use.
//
// Rather than reasoning about bits at all, they are based on two facts:
//
//   1. `long double` arithmetic and comparisons are exact here. `input` is
//      promoted to `long double` once; as long as `long double` has at least
//      as many mantissa bits as `Int` has value bits (checked below by
//      `static_assert`), that promotion is lossless, and every `Float` value
//      compared against it promotes losslessly too (widening a float never
//      loses precision). So `exact` below always holds the true mathematical
//      value of `input`, and every `<`/`>` against it is an exact comparison,
//      not an approximation.
//
//   2. `std::nextafter` steps a `Float` to its immediate neighbor. Starting
//      from the default round-to-nearest cast (which is already within one
//      step of correct) and walking one step at a time toward `target` in a
//      loop reaches the directionally-rounded result — slowly, but without
//      needing to know anything about mantissas, guard bits, or masks.
//
// One shared stepper covers all four directions: which way it steps, and the
// condition it stops on, are just parameters.

/// Steps `approx` toward `target` (`+infinity` or `-infinity`) one
/// representable `Float` at a time, while `stop` is not yet satisfied.
/// Shared by all reference functions below.
template<SupportedFloat Float>
Float round_step_ref(Float approx, long double exact, long double target,
                      bool (*stop)(Float, long double)) {
   while (!stop(approx, exact)) {
       approx = std::nextafter(approx, static_cast<Float>(target));
   }
   return approx;
}

/// Reference | Round Down | Int -> Float
/// Converts `input` to `Float`, rounding toward negative infinity. Starts
/// from the default (round-to-nearest) cast and steps down until the result
/// is no greater than the exact value.
template<SupportedFloat Float, SupportedInt Int>
Float round_down_ref(Int input) {
   static_assert(Digits<long double> >= Digits<Int>,
                  "round_down_ref requires long double to exactly represent Int");
   long double exact = static_cast<long double>(input);
   Float approx       = static_cast<Float>(exact);
   return round_step_ref<Float>(approx, exact, -std::numeric_limits<long double>::infinity(),
                                 [](Float a, long double e) { return static_cast<long double>(a) <= e; });
}

/// Reference | Round Up | Int -> Float
/// Converts `input` to `Float`, rounding toward positive infinity. Starts
/// from the default (round-to-nearest) cast and steps up until the result
/// is no less than the exact value.
template<SupportedFloat Float, SupportedInt Int>
Float round_up_ref(Int input) {
   static_assert(Digits<long double> >= Digits<Int>,
                  "round_up_ref requires long double to exactly represent Int");
   long double exact = static_cast<long double>(input);
   Float approx       = static_cast<Float>(exact);
   return round_step_ref<Float>(approx, exact, std::numeric_limits<long double>::infinity(),
                                 [](Float a, long double e) { return static_cast<long double>(a) >= e; });
}

/// Reference | Round Truncate | Int -> Float
/// Converts `input` to `Float`, truncating toward zero: rounds down for
/// non-negative `input`, up for negative `input`. Delegates to the down/up
/// references above, exactly as the fast `round_truncate` does.
template<SupportedFloat Float, SupportedInt Int>
Float round_truncate_ref(Int input) {
   if constexpr (SupportedUnsignedInt<Int>) {
       return round_down_ref<Float>(input);
   } else {
       return input >= 0 ? round_down_ref<Float>(input) : round_up_ref<Float>(input);
   }
}

/// Reference | Round Nearest | Int -> Float
/// Converts `input` to `Float`, rounding to the nearest representable value
/// (ties resolved to whichever candidate the platform's native cast picks,
/// same caveat as `round_nearest`). Picks between the down/up neighbors by
/// comparing their exact distance to `input` in `long double`.
template<SupportedFloat Float, SupportedInt Int>
Float round_nearest_ref(Int input) {
   static_assert(Digits<long double> >= Digits<Int>,
                  "round_nearest_ref requires long double to exactly represent Int");
   long double exact = static_cast<long double>(input);
   Float down          = round_down_ref<Float>(input);
   Float up             = round_up_ref<Float>(input);
   long double distDown = exact - static_cast<long double>(down);
   long double distUp   = static_cast<long double>(up) - exact;
   if (distDown < distUp) return down;
   if (distUp < distDown) return up;
   return static_cast<Float>(exact); // tie: defer to native round-to-nearest
}

/// Reference | Round Cast | Int -> Float | Down, Up, Nearest, or Truncate
/// Reference equivalent of `round_cast`, forwarding to the reference
/// functions above per `Direction`. Intended for testing `round_cast`
/// against, matching its four-way dispatch shape exactly.
template<SupportedFloat Float, RoundDirection Direction, SupportedInt Int>
Float round_cast_ref(Int input) {
   if constexpr (Direction == RoundDirection::Down) {
       return round_down_ref<Float>(input);
   }

   if constexpr (Direction == RoundDirection::Up) {
       return round_up_ref<Float>(input);
   }

   if constexpr (Direction == RoundDirection::Nearest) {
       return round_nearest_ref<Float>(input);
   }

   if constexpr (Direction == RoundDirection::Truncate) {
       return round_truncate_ref<Float>(input);
   }
}
