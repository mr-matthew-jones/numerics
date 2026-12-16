#pragma once

#include <cstdint>
#include <limits>
#include <bit>

#if __has_include(<stdfloat>)
  #include <stdfloat>
#else
using float16_t = _Float16;   // Clang supports this
using float32_t = float;
using float64_t = double;
#endif

namespace mmj
{

    using int16 = std::int16_t;
    using int32 = std::int32_t;
    using int64 = std::int64_t;

    using uint16 = std::uint16_t;
    using uint32 = std::uint32_t;
    using uint64 = std::uint64_t;

#ifdef __STDCPP_FLOAT32_T__
using float16 = std::float16_t;
using float32 = std::float32_t;
using float64 = std::float64_t;
#else
    using float16 = void;
    using float32 = float;
    using float64 = double;
#endif

/// Number in range [0,1) in fixed-point 0.16 format
using fixed16 = std::uint16_t;

/// Number in range [0,1) in fixed-point 0.32 format
using fixed32 = std::uint32_t;

/// Number in range [0,1) in fixed-point 0.64 format
using fixed64 = std::uint64_t;

constexpr float32 scale16 = 0x1.0p-16f;
constexpr float32 scale32 = 0x1.0p-32f;
constexpr float64 scale64 = 0x1.0p-64;
    constexpr float32 oneMinusEpsilon = 0x0.ffffffp-0f;

constexpr float64 oneMinusEpsilon64 = 0x0.fffffffffffff8p-0;

    constexpr float32 infinity = std::numeric_limits<float32>::infinity();


    struct Scale1 {
        static constexpr float32 Value = 1.0f;
    };

    struct Scale32 {
        static constexpr float32 Value = 0x1.0p-32f;
    };

    struct Scale64 {
        static constexpr float64 Value = 0x1.0p-64;
    };

    // Inline declarations

//float16 uint_to_float_down   (uint16 x);
float32 uint_to_float_down   (uint32 x);
//float64 uint_to_float_down   (uint64 x);

//float16 fixed_to_float_down  (fixed16 x);
float32 fixed_to_float_down  (fixed32 x);
//float64 fixed_to_float_down  (fixed64 x);

float16 uint_to_float_up     (uint16 x);
float32 uint_to_float_up     (uint32 x);
float64 uint_to_float_up     (uint64 x);

//float16 fixed_to_float_up    (fixed16 x);
float32 fixed_to_float_up    (fixed32 x);
//float64 fixed_to_float_up    (fixed64 x);

    enum class Direction { Down, Up};

// Inline definitions

template<typename Float, typename Scale, typename Input>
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
  return static_cast<Float>(value) * Scale::Value;
}

inline float32 float_conditional_step(float32 x, bool step)
{
    uint32_t bits = std::bit_cast<uint32_t>(x);
    bits += uint32_t(step);
    return std::bit_cast<float32>(bits);
}

inline float64 float_conditional_step(float64 x, bool step)
{
    uint64_t bits = std::bit_cast<uint64_t>(x);
    bits += uint64_t(step);
    return std::bit_cast<float64>(bits);
}


#define USE_SIGNED_COMPARISON
#define USE_BITWISE_CAST

template<typename Float, typename Scale, typename Input>
Float convert_round_up(Input value)
{
  // Number of bits of precision in mantissa,
  // including the implicit leading one.
  constexpr unsigned precision = std::numeric_limits<Float>::digits;
    using InputSigned = std::make_signed_t<Input>;

    // Test the default rounding (nearest even) for the input,
    // and convert back to integer to determine which way the
    // the result was rounded.
    Float nearest = static_cast<Float>(value);

#ifdef USE_SIGNED_COMPARISON
    // Option 1: use signed comparison to support overflow
    Input rounded = static_cast<Input>(nearest);
    bool down = InputSigned(value - rounded) > 0;
#else
    // Option 2: use wider integer to support overflow
    // TODO: should only be active on architectures that prefer this (ARM?)
    // and for input types that are less than 64-bit.
    uint64 rounded = static_cast<uint64>(nearest);
    bool down = rounded < value;
#endif

#ifdef USE_BITWISE_CAST
    // If the result was rounded down then it is the lower value.
    // Increment it by one representation step to give the upper value.
    auto upper = float_conditional_step(nearest, down);
    return upper * Scale::Value;
#else

      // Shift the leading bits of the integer right by the float
      // precision so that the leading one bit is aligned
      // with the guard. This provides a value in range [0.5, 1.0) ulp.
      auto offset = value >> precision;

    // Clear the bit below the guard in the offset,
    // to avoid overflow for inputs greater than 0xffffff01 in the
    // following addition. This provides a value in range [0.5, 0.75) ulp.
    offset &= ~(offset >> 1);

    /// Calculate a new input above the original that is offset
    /// such that the result will round up, *if* the original rounded
    /// down. If the original was not rounded down then this
    /// value is unused.
    auto above = value + offset;

    // Determine the final value to convert, either the original
    // or the adjusted value above.
    auto final = down ? above : value;

  // Convert to float via default rounding mode (nearest even).
  return static_cast<Float>(final) * Scale::Value;
#endif
    }

// Syntax explorations
// auto x = round_down_cast<float32>(i)
// auto x = round_up_cast<float16>(i);
// auto x = convert<float16, round_down>(i);
// auto x = rounding_cast<float16, down>(i);
template<typename Float, Direction direction, typename Input>
Float rounding_cast(Input value)
{
    convert_round_down<Input, Scale1>(value);
}

template<typename Float, typename Input>
Float round_down(Input value)
{
    return convert_round_down<Input, Scale1>(value);
}

// float x = round_up<float32>(i)
template<typename Float, typename Input>
Float round_up(Input value)
{
    return convert_round_up<Input, Scale1>(value);
}

template<typename Float, typename Input>
Float uint_to_float_up(Input value)
{
    return convert_round_up<Input, 1.0f>(value);
}

inline float32 uint_to_float_down(uint32 value)
{
    return convert_round_down<float32, Scale1>(value);
}

inline float64 uint_to_float_down(uint64 value)
{
    return convert_round_down<float64, Scale1>(value);
}
  
inline float32 fixed_to_float_down(fixed32 value)
{
    return convert_round_down<float32, Scale32>(value);
}

inline float64 fixed_to_float_down(fixed64 value)
{
    return convert_round_down<float64, Scale64>(value);
}

inline float32 uint_to_float_up(uint32 value)
{
    return convert_round_up<float32, Scale1>(value);
}

inline float64 uint_to_float_up(uint64 value)
{
    return convert_round_up<float64, Scale1>(value);
}
  
inline float32 fixed_to_float_up(fixed32 value)
{
    return convert_round_up<float32, Scale32>(value);
}

inline float64 fixed_to_float_up(fixed64 value)
{
    return convert_round_up<float64, Scale64>(value);
}

} // namespace mmj
