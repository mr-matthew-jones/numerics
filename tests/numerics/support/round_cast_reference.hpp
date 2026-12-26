// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// Slow, obviously-correct reference implementations of the round_cast.hpp
// functions, used only by the tests to check the fast versions against.
#pragma once

#include <cmath>
#include <limits>

#include <mmj/numerics/conversion/round_cast.hpp>

namespace mmj::numerics {

// ═════════════════════════════════════════════════════════════════════════════
// Reference implementations (for testing)
// ═════════════════════════════════════════════════════════════════════════════
//
// `round_down`/`round_up`/`round_truncate`/`round_nearest` in round_cast.hpp are fast but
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
template<detail::SupportedFloat Float>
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
template<detail::SupportedFloat Float, detail::SupportedInt Int>
Float round_down_ref(Int input) {
   static_assert(detail::digits<long double> >= detail::digits<Int>,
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
template<detail::SupportedFloat Float, detail::SupportedInt Int>
Float round_up_ref(Int input) {
   static_assert(detail::digits<long double> >= detail::digits<Int>,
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
template<detail::SupportedFloat Float, detail::SupportedInt Int>
Float round_truncate_ref(Int input) {
   if constexpr (detail::SupportedUnsignedInt<Int>) {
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
template<detail::SupportedFloat Float, detail::SupportedInt Int>
Float round_nearest_ref(Int input) {
   static_assert(detail::digits<long double> >= detail::digits<Int>,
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
template<detail::SupportedFloat Float, RoundDirection Direction, detail::SupportedInt Int>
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

} // namespace mmj::numerics
