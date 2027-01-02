// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// conversion/detail/round_cast.hpp
/// @file
/// @brief Type traits and concepts that select the overloads of the rounding casts.
#pragma once

#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace mmj::numerics::detail {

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

} // namespace mmj::numerics::detail
