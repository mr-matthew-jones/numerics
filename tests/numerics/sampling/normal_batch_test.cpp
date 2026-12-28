// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// NormalDistributionSampler::sample(out, next), the batch form, against one sample(next) at a time. Built with
// the default flags, and for the vector platforms, where the compiler vectorises the batch.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <type_traits>
#include <vector>

#include <mmj/numerics/sampling/normal_distribution.hpp>

using namespace mmj::numerics::sampling;

namespace {

// On a platform, whether this processor has it.
#ifdef MMJ_TEST_PLATFORM_SUPPORTED
#define SKIP_UNLESS_SUPPORTED() \
    if (!MMJ_TEST_PLATFORM_SUPPORTED) \
    GTEST_SKIP() << "this processor cannot run the platform"
#else
#define SKIP_UNLESS_SUPPORTED() static_cast<void>(0)
#endif

#ifdef __FAST_MATH__
constexpr bool exact = false; // the batch and the single samples can use different logarithms
#else
constexpr bool exact = true;
#endif

// SplitMix64, returning two 32-bit halves. It hashes a counter, so the compiler can vectorise it.
struct SplitMix
{
    std::uint64_t state;
    std::array<std::uint32_t, 2> operator()()
    {
        std::uint64_t z = (state += 0x9e37'79b9'7f4a'7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
        z ^= z >> 31;
        return {static_cast<std::uint32_t>(z), static_cast<std::uint32_t>(z >> 32)};
    }
};

// SplitMix64, with the exact centre in place of every third pair and the corner in place of every seventh.
struct ManyCentres
{
    SplitMix pairs;
    std::uint64_t calls = 0;
    std::array<std::uint32_t, 2> operator()()
    {
        ++calls;
        if (calls % 3 == 0)
            return {0x8000'0000u, 0x8000'0000u};
        if (calls % 7 == 0)
            return {0u, 0u};
        return pairs();
    }
};

// The distance in ulp: how many float values apart a and b are.
std::int64_t ulps(float a, float b)
{
    const auto index = [](float f) {
        const auto i = std::bit_cast<std::int32_t>(f);
        return i < 0 ? -std::int64_t{i & 0x7fff'ffff} : std::int64_t{i};
    };
    return std::abs(index(a) - index(b));
}

// Fills a batch of each size and compares it with single samples from a copy of the generator.
template <PolarMapping Mapping, class Real, class Generator>
void check_batch(Generator generator)
{
    using Sampler = NormalDistributionSampler<Mapping, Real>;
    // Against the exact value, single samples are within 4 ulp and batches with -ffast-math were within 8.
    constexpr std::int64_t tolerance = exact ? 0 : 12;
    constexpr NormalVariates untouched{123.0f, 456.0f};

    std::vector<std::size_t> sizes;
    for (std::size_t n = 0; n <= 40; ++n)
        sizes.push_back(n);
    for (const std::size_t n : {255, 256, 257, 511, 1000, 100'000})
        sizes.push_back(n);

    Generator single = generator;
    for (const std::size_t n : sizes)
    {
        std::vector<NormalVariates> out(n + 1, untouched);
        Sampler::sample(std::span(out).first(n), generator);
        for (std::size_t i = 0; i < n; ++i)
        {
            const NormalVariates expected = Sampler::sample(single);
            ASSERT_LE(ulps(out[i].x, expected.x), tolerance) << i << " of " << n << ": " << out[i].x << ", " << expected.x;
            ASSERT_LE(ulps(out[i].y, expected.y), tolerance) << i << " of " << n << ": " << out[i].y << ", " << expected.y;
        }
        ASSERT_EQ(out[n].x, untouched.x) << "wrote past the end of " << n;
        ASSERT_EQ(out[n].y, untouched.y) << "wrote past the end of " << n;
        // The same number of pairs drawn, so the next pair is the same too.
        ASSERT_EQ(generator(), single()) << n;
    }
}

template <class T>
struct NormalBatch : testing::Test {};

template <PolarMapping M, class R>
struct Case
{
    static constexpr PolarMapping mapping = M;
    using Real = R;
};
using Cases = testing::Types<Case<PolarMapping::Modified, float>, Case<PolarMapping::Modified, double>,
                             Case<PolarMapping::Classical, float>, Case<PolarMapping::Classical, double>>;

} // namespace

TYPED_TEST_SUITE(NormalBatch, Cases);

TYPED_TEST(NormalBatch, MatchesSingleSamples)
{
    SKIP_UNLESS_SUPPORTED();
    check_batch<TypeParam::mapping, typename TypeParam::Real>(SplitMix{11});
}

TYPED_TEST(NormalBatch, HandlesTheCentreAlike)
{
    // The classical mapping skips the exact centre, and the modified one keeps it.
    SKIP_UNLESS_SUPPORTED();
    check_batch<TypeParam::mapping, typename TypeParam::Real>(ManyCentres{{12}});
}

TEST(NormalBatch, TakesAnyContiguousRangeAndGenerator)
{
    SKIP_UNLESS_SUPPORTED();
    using Sampler = NormalDistributionSampler<PolarMapping::Modified, float>;
    std::array<NormalVariates, 20> array{};
    std::vector<NormalVariates> vector(20);
    SplitMix a{13};
    Sampler::sample(array, a);                                           // an lvalue
    Sampler::sample(vector, [g = SplitMix{13}]() mutable { return g(); }); // a temporary
    for (std::size_t i = 0; i < array.size(); ++i)
    {
        EXPECT_EQ(array[i].x, vector[i].x);
        EXPECT_EQ(array[i].y, vector[i].y);
    }
}

// Both forms of the conversion: the same in double, and in float at most the next value along.
TEST(Fixed62ToReal, VectorFormMatches)
{
    SKIP_UNLESS_SUPPORTED();
    using namespace detail;
    SplitMix sm{14};
    // Static, because GCC 13 misaligns a 64-byte local under AddressSanitizer with AVX-512.
    static constexpr std::uint64_t ends[] = {0, 1, 0x7fff'ffff, 0x8000'0000, 0x8000'0001, 0xffff'ffff, fixed62::one - 3, fixed62::one};
    std::vector<std::uint64_t> values(std::begin(ends), std::end(ends));
    for (int shift = 2; shift < 64; ++shift)
        for (int i = 0; i < 10'000; ++i)
        {
            const auto [a, b] = sm();
            values.push_back((std::uint64_t{a} << 32 | b) >> shift);
        }
    std::size_t differ = 0;
    for (const std::uint64_t v : values)
    {
        ASSERT_EQ((fixed62::to_real<double, true>(v)), (fixed62::to_real<double, false>(v))) << v;
        const std::int64_t d = ulps(fixed62::to_real<float, true>(v), fixed62::to_real<float, false>(v));
        ASSERT_LE(d, 1) << v;
        differ += d != 0;
    }
    EXPECT_LE(differ, 2u);
}
