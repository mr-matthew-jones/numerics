// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include <mmj/numerics/conversion/round_cast.hpp>
#include "../support/round_cast_reference.hpp"

using namespace mmj::numerics;

// Compares every fast rounding function against its slow reference
// implementation, for every supported integer/float pairing.
//
// 8 and 16-bit inputs are tested exhaustively. Wider inputs are tested on
// the values most likely to expose rounding mistakes (zero, the limits, and
// every power of two and its neighbours, plus the same patterns negated and
// inverted) followed by a fixed-seed random sample at every bit length.

namespace {

template<typename Int, typename Float>
struct Pairing {
   using int_type   = Int;
   using float_type = Float;
};

template<typename Int>
std::vector<Int> test_inputs() {
   std::vector<Int> inputs;
   constexpr int bits = std::numeric_limits<Int>::digits + std::is_signed_v<Int>;

   if constexpr (bits <= 16) {
      for (long long i = std::numeric_limits<Int>::min(); i <= std::numeric_limits<Int>::max(); ++i)
         inputs.push_back(static_cast<Int>(i));
   } else {
      using Unsigned = std::make_unsigned_t<Int>;
      auto add = [&](Unsigned u) {
         inputs.push_back(static_cast<Int>(u));
         inputs.push_back(static_cast<Int>(~u));
         inputs.push_back(static_cast<Int>(Unsigned(0) - u));
      };

      add(0);
      add(static_cast<Unsigned>(std::numeric_limits<Int>::min()));
      add(static_cast<Unsigned>(std::numeric_limits<Int>::max()));
      for (int shift = 0; shift < bits; ++shift)
         for (int delta = -3; delta <= 3; ++delta)
            add(static_cast<Unsigned>((Unsigned(1) << shift) + static_cast<Unsigned>(delta)));

      std::mt19937_64 rng(12345);
      for (int length = 1; length <= bits; ++length)
         for (int i = 0; i < 2000; ++i) {
            Unsigned u = static_cast<Unsigned>(rng());
            if (length < bits)
               u &= static_cast<Unsigned>((Unsigned(1) << length) - 1);
            add(u);
         }
   }

   return inputs;
}

// The reference functions static_assert that long double can hold every
// value of Int, so they must not even be instantiated where it can't (for
// example 64-bit integers on MSVC, where long double is 64-bit double).
template<typename Int>
inline constexpr bool reference_supported = detail::digits<long double> >= detail::digits<Int>;

} // namespace

template<typename P>
class RoundCastTest : public ::testing::Test {};

using Pairings = ::testing::Types<
   Pairing<int8_t,   float>, Pairing<uint8_t,  float>,
   Pairing<int16_t,  float>, Pairing<uint16_t, float>,
   Pairing<int32_t,  float>, Pairing<uint32_t, float>,
   Pairing<int64_t,  float>, Pairing<uint64_t, float>,
   Pairing<int8_t,   double>, Pairing<uint8_t,  double>,
   Pairing<int16_t,  double>, Pairing<uint16_t, double>,
   Pairing<int32_t,  double>, Pairing<uint32_t, double>,
   Pairing<int64_t,  double>, Pairing<uint64_t, double>>;

TYPED_TEST_SUITE(RoundCastTest, Pairings);

#define EXPECT_ROUNDING(fast, ref, input) \
   EXPECT_EQ(fast, ref) << "input " << +(input)

TYPED_TEST(RoundCastTest, MatchesReference) {
   using Int   = typename TypeParam::int_type;
   using Float = typename TypeParam::float_type;

   if constexpr (!reference_supported<Int>) {
      GTEST_SKIP() << "long double cannot represent every value of this integer type";
   } else {
      for (Int x : test_inputs<Int>()) {
         EXPECT_ROUNDING(round_down<Float>(x),     round_down_ref<Float>(x),     x);
         EXPECT_ROUNDING(round_up<Float>(x),       round_up_ref<Float>(x),       x);
         EXPECT_ROUNDING(round_truncate<Float>(x), round_truncate_ref<Float>(x), x);
         EXPECT_ROUNDING(round_nearest<Float>(x),  round_nearest_ref<Float>(x),  x);
      }
   }
}

TYPED_TEST(RoundCastTest, DispatchesByDirection) {
   using Int   = typename TypeParam::int_type;
   using Float = typename TypeParam::float_type;

   for (Int x : test_inputs<Int>()) {
      EXPECT_ROUNDING((round_cast<Float, RoundDirection::Down>(x)),     round_down<Float>(x),     x);
      EXPECT_ROUNDING((round_cast<Float, RoundDirection::Up>(x)),       round_up<Float>(x),       x);
      EXPECT_ROUNDING((round_cast<Float, RoundDirection::Truncate>(x)), round_truncate<Float>(x), x);
      EXPECT_ROUNDING((round_cast<Float, RoundDirection::Nearest>(x)),  round_nearest<Float>(x),  x);
   }
}

TYPED_TEST(RoundCastTest, BracketsInput) {
   using Int   = typename TypeParam::int_type;
   using Float = typename TypeParam::float_type;

   // round_down and round_up are equal when the input is exact, and
   // otherwise adjacent floats. This needs no reference implementation, so
   // it also runs where long double is too narrow for the reference.
   for (Int x : test_inputs<Int>()) {
      Float lower = round_down<Float>(x);
      Float upper = round_up<Float>(x);
      ASSERT_LE(lower, upper) << "input " << +x;
      if (lower != upper) {
         EXPECT_EQ(std::nextafter(lower, upper), upper) << "input " << +x;
      }
   }
}

namespace {

// round_up from uint64_t where the top bit is set, whose rounding step must not overflow: inputs on
// and around multiples of the float spacing and the halfway points between them. The expected value
// is worked out in integers, so this needs no wide long double.
template<typename Float>
void check_round_up_top_bit() {
   constexpr int shift = 64 - detail::digits<Float>;
   constexpr std::uint64_t spacing = std::uint64_t{1} << shift;
   constexpr std::uint64_t first = std::uint64_t{1} << (detail::digits<Float> - 1);
   constexpr std::uint64_t last = 2 * first - 1;

   for (std::uint64_t i = 0; i < 1000; ++i)
      for (std::uint64_t significand : {first + i, last - i})
         for (std::uint64_t offset : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2},
                                      spacing / 2 - 1, spacing / 2, spacing / 2 + 1, spacing - 1}) {
            const std::uint64_t x = significand * spacing + offset;
            const Float expected = Float(significand + (offset != 0)) * Float(spacing);
            EXPECT_ROUNDING(round_up<Float>(x), expected, x);
         }
}

} // namespace

TEST(RoundUpUnsigned64, TopBitSet) {
   check_round_up_top_bit<float>();
   check_round_up_top_bit<double>();
}

TEST(RoundUpUnsigned64, ZeroIsPositiveZero) {
   EXPECT_FALSE(std::signbit(round_up<float>(std::uint64_t{0})));
   EXPECT_FALSE(std::signbit(round_up<double>(std::uint64_t{0})));
}

namespace {

// Compares round_down_limited<Float, Bits> with round_down on [0, 2^Bits): every value up to 16 bits,
// and above that both sides of every power of two, the largest values and a random sample.
template<typename Float, int Bits, typename Int>
void check_round_down_limited() {
   constexpr Int max = std::numeric_limits<Int>::max() >> (detail::digits<Int> - Bits);
   auto check = [](Int x) {
      EXPECT_ROUNDING((round_down_limited<Float, Bits>(x)), round_down<Float>(x), x);
   };

   if constexpr (Bits <= 16) {
      for (long long i = 0; i <= static_cast<long long>(max); ++i)
         check(static_cast<Int>(i));
   } else {
      for (int shift = 0; shift < Bits; ++shift)
         for (Int delta = 0; delta <= 3; ++delta) {
            const Int power = Int(1) << shift;
            check((power + delta) & max);
            check((power - delta) & max);
            check(max - (power - 1));
            check(max - delta);
         }
      std::mt19937_64 rng(Bits);
      for (int i = 0; i < 2000; ++i)
         check(static_cast<Int>(static_cast<Int>(rng()) & max));
   }
}

} // namespace

TYPED_TEST(RoundCastTest, RoundDownLimitedMatchesRoundDown) {
   using Int   = typename TypeParam::int_type;
   using Float = typename TypeParam::float_type;

   if constexpr (std::is_signed_v<Int>) {
      GTEST_SKIP() << "round_down_limited takes unsigned integers";
   } else {
      [&]<int... I>(std::integer_sequence<int, I...>) {
         (check_round_down_limited<Float, I + 1, Int>(), ...);
      }(std::make_integer_sequence<int, detail::digits<Int>>{});
   }
}

#ifndef NDEBUG
TEST(RoundDownLimitedDeathTest, ChecksTheRange) {
   EXPECT_DEATH((void)(round_down_limited<float, 31>(std::uint32_t{1} << 31)), "round_down_limited");
   EXPECT_DEATH((void)(round_down_limited<float, 31>(std::uint64_t{1} << 40)), "round_down_limited");
}
#endif

TEST(RoundCastConcepts, SupportedTypes) {
   static_assert(detail::SupportedInt<int8_t> && detail::SupportedInt<uint8_t>);
   static_assert(detail::SupportedInt<int16_t> && detail::SupportedInt<uint16_t>);
   static_assert(detail::SupportedInt<long> && detail::SupportedInt<long long>);
   static_assert(detail::SupportedInt<unsigned long> && detail::SupportedInt<unsigned long long>);
   static_assert(!detail::SupportedInt<bool>);
   static_assert(detail::HasWiderType<uint32_t> && !detail::HasWiderType<uint64_t>);
   static_assert(detail::HasWiderType<int32_t> && !detail::HasWiderType<int64_t>);
}
