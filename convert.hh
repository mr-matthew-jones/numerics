#pragma once

#include <stdfloat>
#include <stdint>
#include <limits>

namespace mmj
{

using uint16 = std::uint16_t;
using uint32 = std::uint32_t;
using uint64 = std::uint64_t;

using float16 = std::float16_t;
using float32 = std::float32_t;
using float64 = std::float64_t;

/// Number in range [0,1) in fixed-point 0.16 format
using fixed16 = std::uint16_t;

/// Number in range [0,1) in fixed-point 0.32 format
using fixed32 = std::uint32_t;

/// Number in range [0,1) in fixed-point 0.64 format
using fixed64 = std::uint64_t;

constexpr float32 scale16 = 0x1.0p-16f;
constexpr float32 scale32 = 0x1.0p-32f;
constexpr float64 scale64 = 0x1.0p-64;

// Inline declarations

float16 uint_to_float_down   (uint16 x);
float32 uint_to_float_down   (uint32 x);
float64 uint_to_float_down   (uint64 x);

float16 fixed_to_float_down  (fixed16 x);
float32 fixed_to_float_down  (fixed32 x);
float64 fixed_to_float_down  (fixed64 x);

float16 uint_to_float_up     (uint16 x);
float32 uint_to_float_up     (uint32 x);
float64 uint_to_float_up     (uint64 x);

float16 fixed_to_float_up    (fixed16 x);
float32 fixed_to_float_up    (fixed32 x);
float64 fixed_to_float_up    (fixed64 x);

// Inline definitions

template<typename Float, Float Scale, typename Input>
Float convert_round_down(Input value)
{
   // This algorithm clears the guard bit
   // by shifting the leading one by the precision, without requiring
   // direct knowledge of the position of either.
   //
   // For example, if the integer has three zeroes
   // before the leading one, the following bit patterns 
   // are used:
   //
   // Leading zeros: 3
   // Input : 0001mmmm mmmmmmmm mmmmmmmm mmmgrs??
   // Mask  : 00000000 00000000 00000000 0001mmmm  mask = input >> 24
   // Output: 0001mmmm mmmmmmmm mmmmmmmm mmm0????  value &= ~mask
   //                                       ^
   //                              guard bit cleared
   //
   // If the leading zeroes exceeds 8 then the mantissa extends
   // to bit zero, and the conversion to float is exact. In this case
   // there is no guard bit and the mask is zero, ensuring that the
   // input is not modified.


  
  // Number of bits of precision in mantissa,
  // including the implicit leading one.
  constexpr unsigned precision = 
      std::numeric_limits<Float>::digits;

  // Shift the leading one of the integer right by the float
  // precision so that it is aligned with the guard bit
  // after the mantissa.
  auto mask = value >> precision;

  // Clear the guard bit to ensure the value is strictly
  // beloe the rounding interval midpoint and will therefore
  // round down during round to nearest.
  // Note: unused bits to the right of the guard may also
  // be cleared, without affecting the result.
  value &= ~mask;

  // Convert to float via default rounding mode (nearest even).
  return static_cast<Float>(value) * Scale;
}

template<typename Float, Float Scale, typename Input>
Float convert_round_up(Input value)
{
  // Number of bits of precision in mantissa,
  // including the implicit leading one.
  constexpr unsigned precision = 
      std::numeric_limits<Float>::digits;

  // Shift the leading one of the integer right by the float
  // precision so that it is aligned with the guard
  // and round bits after the mantissa.
  auto guard = value >> precision;
  auto round = guard >> 1;
  
  // Set the guard bit and round bit to ensure that the 
  // value is strictly greater than the rounding interval
  // midpoint and will therefore round up during round
  // to nearest.
  // Note: unused bits to the right of the guard may also
  // be cleared, without affecting the result.
  value |= guard;
  value |= round;

  // Convert to float via default rounding mode (nearest even).
  return static_cast<Float>(value) * Scale;
}

// Syntax explorations
// auto x = round_down_cast<float32>(i)
// auto x = round_up_cast<float16>(i);
// auto x = convert<float16, round_down>(i);
// auto x = rounding_cast<float16, down>(i);
template<typename Float, Direction direction, typename Input>
Float rounding_cast(Input value)
{
    convert_round_down<Input, 1.0f>(value);
}

template<typename Float, typename Input>
Float round_down(Input value)
{
    return convert_round_down<Input, 1.0f>(value);
}

// float x = round_up<float32>(i)
template<typename Float, typename Input>
Float round_up(Input value)
{
    return convert_round_up<Input, 1.0f>(value);
}

template<typename Float, typename Input>
Float uint_to_float_up(Input value)
{
    return convert_round_up<Input, 1.0f>(value);
}

inline float32 uint_to_float_down(uint32 value)
{
    return convert_round_down<float32, 1.0f>(value);
}

inline float64 uint_to_float_down(uint64 value)
{
    return convert_round_down<float64, 1.0>(value);
}
  
inline float32 fixed_to_float_down(fixed32 value)
{
    return convert_round_down<float32, scale32>(value);
}

inline float64 fixed_to_float_down(fixed64 value)
{
    return convert_round_down<float64, scale64>(value);
}

inline float32 uint_to_float_up(uint32 value)
{
    return convert_round_up<float32, 1.0f>(value);
}

inline float64 uint_to_float_up(uint64 value)
{
    return convert_round_up<float64, 1.0>(value);
}
  
inline float32 fixed_to_float_up(fixed32 value)
{
    return convert_round_up<float32, scale32>(value);
}

inline float64 fixed_to_float_up(fixed64 value)
{
    return convert_round_up<float64, scale64>(value);
}

} // namespace mmj
