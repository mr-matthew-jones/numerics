// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// conversion/fixed_point.hpp
/// @file
/// @brief `fixed_point_cast`: a fixed-point integer to a float in a chosen range and rounding.
#pragma once

#include <cstdint>
#include <type_traits>
#include "../detail/host_device.hpp"
#include "round_cast.hpp"

namespace mmj::numerics {


// ============================================================================
// fixed_point_cast<Float, Range, Rounding>(Input)
//
// Converts a fixed-point integer into a floating-point value in one of four ranges.
// All four ranges represent the *same* underlying [0, 1) sample domain; they differ
// only in how that domain is mapped onto the output float range and where
// floating-point precision is concentrated. See "Fixed-Point to Float Range
// Mappings" for the derivation and rationale of each.
//
//   FixedRange::Unit  : [0, 1)        f' = f
//   FixedRange::Full  : [-1, 1)       f' = 2f - 1            (linear stretch)
//   FixedRange::Half  : [-0.5, 0.5)   f' = f - 0.5            (translate)
//   FixedRange::Split : [0, 0.5) | [-0.5, 0)   f' = f < 0.5 ? f : f-1  (branch cut / wrap)
//
// The bar marks the cut at f = 0.5. The pieces are in the order of f: [0, 0.5) maps to
// [0, 0.5), and [0.5, 1) to [-0.5, 0).
//
// Down, Nearest, Up select the rounding mode used
// when the source integer is converted to the float mantissa.
// ============================================================================

// Fixed-point to float range mappings.
//
// These mappings provide different representations of the same [0, 1) QMC sample
// domain. The names describe the resulting range and, where relevant, how the
// original domain is remapped and where floating-point precision is concentrated.
//
//   Unit  - [0, 1)
//     The conventional unit-interval representation. The original domain and its
//     boundaries are preserved directly. Floating-point precision is concentrated
//     at the lower boundary, with the fixed-point value mapping exactly to zero.
//
//   Full  - [-1, 1)
//     A linear expansion of the unit interval about its midpoint:
//         f' = 2f - 1
//     The original ordering and boundaries are preserved. Floating-point precision
//     is concentrated at the centre of the range, around zero.
//
//   Half  - [-0.5, 0.5)
//     A centred representation obtained by translating the unit interval:
//         f' = f - 0.5
//     Floating-point precision is concentrated at the centre of the range, around
//     zero. Unlike Split, Half preserves the local neighbourhood of every point in
//     the original [0, 1) domain: points that are close together remain close
//     together after the mapping.
//
//   Split - [0, 0.5) | [-0.5, 0)
//     A phase-wrapped representation that splits the original [0, 1) domain at 0.5
//     and maps the two halves to opposite sides of zero:
//
//         input:   [0, 0.5)          [0.5, 1)
//                    |                  |
//                    v                  v
//         output:  [0, 0.5)         [-0.5, 0)
//
//     Equivalently, for a normalized input f:
//         f' = f       for f <  0.5
//         f' = f - 1   for f >= 0.5
//
//     The mapping therefore cuts the original domain at its midpoint and wraps
//     the two halves around zero. Values immediately below 0.5 become values
//     immediately below +0.5, while values immediately above 0.5 become values
//     immediately above -0.5.
//
//     Floating point precision is greatest at the lower and upper boundaries
//     of the original domain, corresponding to the centre of the representation
//     range.
//
//     Unlike Half, Split deliberately sacrifices local continuity at the midpoint
//     in order to concentrate floating-point precision at the logical boundaries
//     of the original domain. Values near 0 map to values near 0 from the
//     positive side, while values near 1 map to values near 0 from the negative
//     side. The original endpoints therefore meet at the high-precision point
//     zero.
//
//     QMC / stratification note: when Split is followed by a reconstruction
//     function that is continuous across this branch cut, the split is only a
//     change of representation. The original stratification and local sample
//     relationships are preserved across the periodic boundary.
//
// Half and Split therefore have the same numerical range but fundamentally
// different mappings: Half preserves all local neighbourhoods, while Split moves
// the branch cut to the midpoint to obtain high precision at both logical
// boundaries.
//
//                                   [0, 1)
//     0───────────────────────────────┬───────────────────────────────1
//                                    0.5
//                                      │
//        ┌──────────────────┬──────────┴────────┬────────────────────┐
//        │                  │                   │                    │
//        ▼                  ▼                   ▼                    ▼
//
//      UNIT               FULL                HALF                 SPLIT
//     direct              2f-1                f-0.5              see below
//
//     0     1       -1      0      1    -.5     0      .5
//     ├─────┤        ├──────┼──────┤     ├──────┼──────┤
//    lo      hi     lo     mid      hi  lo     mid      hi
//
//
//                                                SPLIT: [0,0.5) | [-0.5,0), wraps
//
//                                                       0         .5   .5         1
//                                                       ├──────────┤   ├──────────┤
//                                                      lo           hilo
//                                                       ▼          ▼   ▼          ▼
//                                                               branch cut
//                                                       0         .5  -.5         0
//                                                      ├──────────┤   ├──────────┤
/// @brief The output range of `fixed_point_cast`.
///
/// All four read the same [0, 1) sample; they differ in where the output puts the most
/// floating-point precision. See the comment above for diagrams.
enum class FixedRange
{
    /// [0, 1), f′ = f. Most precise near 0.
    Unit,
    /// [−1, 1), f′ = 2f − 1. Most precise near the midpoint of the input.
    Full,
    /// [−½, ½), f′ = f − ½. A translation: neighbouring inputs stay neighbours.
    Half,
    /// [0, ½) → [0, ½), f′ = f, and [½, 1) → [−½, 0), f′ = f − 1. Most precise near both ends of the
    /// input, which meet at 0; the midpoint becomes a branch cut. Written [0, ½) | [−½, 0) for short.
    Split,
};

namespace detail {

template <typename Float, typename UnsignedInteger>
constexpr Float inverse_power_of_two()
{
    Float result = Float(1);

    for (int i = 0; i < detail::digits<UnsignedInteger>; ++i)
        result *= Float(0.5);

    return result;
}

template<typename Float, typename UnsignedInteger>
struct ScaleFixed
{
static constexpr Float Value =
    inverse_power_of_two<Float, UnsignedInteger>();

    // static constexpr Float Value = Float(std::exp2(-detail::digits<UnsignedInteger>));
};

} // namespace detail

// ============================================================================
// fixed_point_cast implementation, specialized per range
// ============================================================================

/// @brief Converts an unsigned fixed-point integer to a float in the range `Range`.
///
/// The input is read as the 0.N fixed-point value f = value / 2ᴺ, where N is the number of bits
/// of `Input`. Any shift to the output range is done in integer arithmetic, so the only rounding
/// is the one conversion to `Float`, in the direction `Rounding`. With the default
/// `RoundDirection::Down`, `FixedRange::Unit` never returns 1.0, unlike
/// multiplying `static_cast<Float>(value)` by 2⁻ᴺ.
///
/// @tparam Float The result type, `float` or `double`.
/// @tparam Range The output range; see `FixedRange`.
/// @tparam Rounding How the integer is rounded to `Float`; see `RoundDirection`.
/// @tparam Input An unsigned integer type.
/// @param value The fixed-point sample.
/// @return The value mapped to `Range`.
///
/// @code
/// float u = fixed_point_cast<float>(x);                        // [0, 1), never 1.0
/// float s = fixed_point_cast<float, FixedRange::Split>(x);    // [0, 0.5) | [-0.5, 0)
/// @endcode
template<typename Float, FixedRange Range = FixedRange::Unit, RoundDirection Rounding = RoundDirection::Down, typename Input>
MMJ_NUMERICS_HD Float fixed_point_cast(Input value)
{
    static_assert(std::is_unsigned<Input>::value,
        "fixed_point_cast: Input must be an unsigned fixed-point integer type "
        "(reinterpret to unsigned at the call site if starting from a signed source)");

    using Scale = detail::ScaleFixed<Float, Input>;

    if constexpr (Range == FixedRange::Unit)
    {
        // f' = f,  f in [0, 1). Boundary preserved: value 0 -> 0.0
        return round_cast<Float, Rounding>(value) * Scale::Value;
    }
    else if constexpr (Range == FixedRange::Full)
    {
        // f' = 2f - 1, f' in [-1, 1). Subtract the midpoint in INTEGER space
        // (exact, wraps correctly via unsigned overflow) before converting to
        // float, so the float conversion only ever represents the small
        // near-zero *difference* -- never a near-1.0 value that then gets
        // cancelled by a float subtraction. This preserves full resolution
        // and entropy at the centre of the range.
        using SignedInput = std::make_signed_t<Input>;
        value += Input(1) << (detail::digits<Input> - 1);
        SignedInput inputSigned(value);
        return round_cast<Float, Rounding>(inputSigned) * (Scale::Value * 2);
    }
    else if constexpr (Range == FixedRange::Half)
    {
        // f' = f - 0.5,  f' in [-0.5, 0.5). Pure translation: preserves
        // local neighbourhoods of the original [0,1) domain.
        using SignedInput = std::make_signed_t<Input>;
        value += Input(1) << (detail::digits<Input> - 1);
        SignedInput inputSigned(value);
        return round_cast<Float, Rounding>(inputSigned) * Scale::Value;
    }
    else // Range == FixedRange::Split
    {
        // f' = f < 0.5 ? f : f - 1,  f' in [0, 0.5) | [-0.5, 0). Branch-cut / wrap,
        // implemented via bit-reinterpret to signed so the split happens
        // exactly at the integer midpoint with no float compare/subtract:
        //   [0, 2^31)    -> [0, 2^31)      (unchanged, positive)
        //   [2^31, 2^32) -> [-2^31, 0)     (wrapped, negative)
        using SignedInput = std::make_signed_t<Input>;
        auto signedValue = static_cast<SignedInput>(value);
        return round_cast<Float, Rounding>(signedValue) * Scale::Value;
    }
}

} // namespace mmj::numerics
