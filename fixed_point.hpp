#pragma once

#include <cstdint>
#include <type_traits>
#include "round_cast.hpp"

// ============================================================================
// fixed_point_cast<Float, Range, RoundDirectionMode>(Input)
//
// Converts a fixed-point integer into a floating-point value in one of four ranges.
// All four ranges represent the *same* underlying [0, 1) sample domain; they differ
// only in how that domain is mapped onto the output float range and where
// floating-point precision is concentrated. See "Fixed-Point to Float Range
// Mappings" for the derivation and rationale of each.
//
//   range::unit  : [0, 1)        f' = f
//   range::full  : [-1, 1)       f' = 2f - 1            (linear stretch)
//   range::half  : [-0.5, 0.5)   f' = f - 0.5            (translate)
//   range::split : [-0.5, 0.5)   f' = f < 0.5 ? f : f-1  (branch cut / wrap)
//
// down, nearest, up select the round mode mode used
// when the source integer is converted to the float mantissa.
// ============================================================================

enum class range
{
    unit,
    full,
    half,
    split
};

// ----------------------------------------------------------------------
// Scale32<Float>::Value == 1 / 2^32
// ----------------------------------------------------------------------

template<typename Float>
struct Scale32
{
    static constexpr Float Value = Float(1) / (Float(1) * (Float(1 << 16)) * (Float(1 << 16)));
};

template<typename Float, typename UnsignedInteger>
struct ScaleFixed
{
    static constexpr Float Value = Float(std::exp2(-Digits<UnsignedInteger>));
};

// ============================================================================
// fixed_point_cast implementation, specialized per range
// ============================================================================

template<typename Float, range Range = range::unit, RoundDirection RoundDirectionMode = RoundDirection::Down, typename Input>
Float fixed_point_cast(Input value)
{
    static_assert(std::is_unsigned<Input>::value,
        "fixed_point_cast: Input must be an unsigned fixed-point integer type "
        "(reinterpret to unsigned at the call site if starting from a signed source)");

    using Scale = ScaleFixed<Float, Input>;

    if constexpr (Range == range::unit)
    {
        // f' = f,  f in [0, 1). Boundary preserved: value 0 -> 0.0
        return round_cast<Float, RoundDirectionMode>(value) * Scale::Value;
    }
    else if constexpr (Range == range::full)
    {
        // f' = 2f - 1, f' in [-1, 1). Subtract the midpoint in INTEGER space
        // (exact, wraps correctly via unsigned overflow) before converting to
        // float, so the float conversion only ever represents the small
        // near-zero *difference* -- never a near-1.0 value that then gets
        // cancelled by a float subtraction. This preserves full resolution
        // and entropy at the centre of the range.
        using SignedInput = std::make_signed_t<Input>;
        SignedInput inputSigned(value);
        inputSigned += static_cast<SignedInput>(1 << Digits<Input> - 1);
        return round_cast<Float, RoundDirectionMode>(inputSigned) * (Scale::Value * 2);
    }
    else if constexpr (Range == range::half)
    {
        // f' = f - 0.5,  f' in [-0.5, 0.5). Pure translation: preserves
        // local neighbourhoods of the original [0,1) domain.
        using SignedInput = std::make_signed_t<Input>;
        SignedInput inputSigned(value);
        inputSigned += static_cast<SignedInput>(1 << Digits<Input> - 1);
        return round_cast<Float, RoundDirectionMode>(inputSigned) * Scale::Value;
    }
    else // Range == range::split
    {
        // f' = f < 0.5 ? f : f - 1,  f' in [-0.5, 0.5). Branch-cut / wrap,
        // implemented via bit-reinterpret to signed so the split happens
        // exactly at the integer midpoint with no float compare/subtract:
        //   [0, 2^31)    -> [0, 2^31)      (unchanged, positive)
        //   [2^31, 2^32) -> [-2^31, 0)     (wrapped, negative)
        using SignedInput = std::make_signed_t<Input>;
        auto signedValue = static_cast<SignedInput>(value);
        return round_cast<Float, RoundDirectionMode>(signedValue) * Scale::Value;
    }
}
