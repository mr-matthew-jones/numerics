/// @file
/// @brief `fixed_point_cast`: a fixed-point integer to a float in a chosen range and rounding.
#pragma once

#include <cstdint>
#include <type_traits>
#include "numerics/conversion/round_cast.hpp"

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
//   fixed_range::unit  : [0, 1)        f' = f
//   fixed_range::full  : [-1, 1)       f' = 2f - 1            (linear stretch)
//   fixed_range::half  : [-0.5, 0.5)   f' = f - 0.5            (translate)
//   fixed_range::split : [-0.5, 0.5)   f' = f < 0.5 ? f : f-1  (branch cut / wrap)
//
// down, nearest, up select the round mode mode used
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
//   Split - [-0.5, 0.5)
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
//     Floating point precision is greatest at the lower abd upper boundarie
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
//                                                SPLIT: [0,1) -> [-0.5,0.5), wraps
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
enum class fixed_range
{
    /// [0, 1), f′ = f. Most precise near 0.
    unit,
    /// [−1, 1), f′ = 2f − 1. Most precise near the midpoint of the input.
    full,
    /// [−½, ½), f′ = f − ½. A translation: neighbouring inputs stay neighbours.
    half,
    /// [−½, ½), f′ = f for f < ½ and f − 1 otherwise. Most precise near both ends of the input,
    /// which meet at 0; the midpoint becomes a branch cut.
    split,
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
struct scale_fixed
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
/// `round_direction::down`, `fixed_range::unit` never returns 1.0, unlike
/// multiplying `static_cast<Float>(value)` by 2⁻ᴺ.
///
/// @tparam Float The result type, `float` or `double`.
/// @tparam Range The output range; see `fixed_range`.
/// @tparam Rounding How the integer is rounded to `Float`; see `round_direction`.
/// @tparam Input An unsigned integer type.
/// @param value The fixed-point sample.
/// @return The value mapped to `Range`.
///
/// @code
/// float u = fixed_point_cast<float>(x);                        // [0, 1), never 1.0
/// float s = fixed_point_cast<float, fixed_range::split>(x);   // [-0.5, 0.5)
/// @endcode
template<typename Float, fixed_range Range = fixed_range::unit, round_direction Rounding = round_direction::down, typename Input>
Float fixed_point_cast(Input value)
{
    static_assert(std::is_unsigned<Input>::value,
        "fixed_point_cast: Input must be an unsigned fixed-point integer type "
        "(reinterpret to unsigned at the call site if starting from a signed source)");

    using Scale = detail::scale_fixed<Float, Input>;

    if constexpr (Range == fixed_range::unit)
    {
        // f' = f,  f in [0, 1). Boundary preserved: value 0 -> 0.0
        return round_cast<Float, Rounding>(value) * Scale::Value;
    }
    else if constexpr (Range == fixed_range::full)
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
    else if constexpr (Range == fixed_range::half)
    {
        // f' = f - 0.5,  f' in [-0.5, 0.5). Pure translation: preserves
        // local neighbourhoods of the original [0,1) domain.
        using SignedInput = std::make_signed_t<Input>;
        value += Input(1) << (detail::digits<Input> - 1);
        SignedInput inputSigned(value);
        return round_cast<Float, Rounding>(inputSigned) * Scale::Value;
    }
    else // Range == fixed_range::split
    {
        // f' = f < 0.5 ? f : f - 1,  f' in [-0.5, 0.5). Branch-cut / wrap,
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
