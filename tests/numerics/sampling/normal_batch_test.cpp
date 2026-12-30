// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// sample(out, next) of the normal samplers, the batch form, against one pair at a time. Built with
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

#include <mmj/numerics/sampling/normal.hpp>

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

// SplitMix64, returning the upper half of each result. It hashes a counter, so the compiler can vectorise it.
struct SplitMix
{
    std::uint64_t state;
    std::uint32_t operator()()
    {
        std::uint64_t z = (state += 0x9e37'79b9'7f4a'7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
        return static_cast<std::uint32_t>(z >> 32);
    }
};

// SplitMix64, with the exact centre in place of every third point and the corner in place of every seventh.
struct ManyCentres
{
    SplitMix values;
    std::uint64_t calls = 0;
    std::uint32_t operator()()
    {
        const std::uint64_t point = calls++ / 2 + 1;
        const std::uint32_t v = values();
        return point % 3 == 0 ? 0x8000'0000u : point % 7 == 0 ? 0u : v;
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
template <NormalMethod Mapping, class Real, class Generator>
void check_batch(Generator generator)
{
    using Sampler = NormalSampler2D<Mapping, Real>;
    // Against the exact value, single samples are within 4 ulp and batches with -ffast-math were within 8.
    constexpr std::int64_t tolerance = exact ? 0 : 12;
    // The concentric map rounds each coordinate to a multiple of 2⁻³¹, after a sine or cosine that can differ. In
    // float the coordinate itself has only 24 bits.
    constexpr bool concentric = Mapping == NormalMethod::ConcentricModified || Mapping == NormalMethod::ConcentricClassical;
    const auto close = [](float a, float b) {
        return ulps(a, b) <= tolerance || (!exact && concentric && std::abs(a - b) <= 4e-6f * (std::abs(b) + 1e-2f));
    };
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
        Sampler{}.sample(std::span(out).first(n), generator);
        for (std::size_t i = 0; i < n; ++i)
        {
            const NormalVariates expected = Sampler::canonical(single);
            ASSERT_TRUE(close(out[i].x, expected.x)) << i << " of " << n << ": " << out[i].x << ", " << expected.x;
            ASSERT_TRUE(close(out[i].y, expected.y)) << i << " of " << n << ": " << out[i].y << ", " << expected.y;
        }
        ASSERT_EQ(out[n].x, untouched.x) << "wrote past the end of " << n;
        ASSERT_EQ(out[n].y, untouched.y) << "wrote past the end of " << n;
        // The same number of values drawn, so the next one is the same too.
        ASSERT_EQ(generator(), single()) << n;
    }
}

template <class T>
struct NormalBatch : testing::Test {};

template <NormalMethod M, class R>
struct Case
{
    static constexpr NormalMethod mapping = M;
    using Real = R;
};
using Cases = testing::Types<Case<NormalMethod::PolarModified, float>, Case<NormalMethod::PolarModified, double>,
                             Case<NormalMethod::PolarClassical, float>, Case<NormalMethod::PolarClassical, double>,
                             Case<NormalMethod::InverseCDF, float>, Case<NormalMethod::InverseCDF, double>,
                             Case<NormalMethod::ConcentricModified, float>, Case<NormalMethod::ConcentricModified, double>,
                             Case<NormalMethod::ConcentricClassical, float>, Case<NormalMethod::ConcentricClassical, double>>;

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
    using Sampler = NormalSampler2D<NormalMethod::PolarModified, float>;
    std::array<NormalVariates, 20> array{};
    std::vector<NormalVariates> vector(20);
    SplitMix a{13};
    Sampler{}.sample(array, a);                                           // an lvalue
    Sampler{}.sample(vector, [g = SplitMix{13}]() mutable { return g(); }); // a temporary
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
            const std::uint32_t a = sm(), b = sm();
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

// The form of the inverse CDF that the batch uses with -ffast-math gives the same result as the usual one.
TEST(Normal, BranchFreeFormMatches)
{
    SKIP_UNLESS_SUPPORTED();
    using mmj::numerics::transform::Normal;
    // In double it is not used where this is false, and Clang 18 gets it wrong there.
    constexpr bool in_double = exact || mmj::numerics::transform::detail::fast_log_double;
    for (std::uint64_t i = 0; i < (std::uint64_t{1} << 32); i += 4'099)
    {
        const auto x = static_cast<std::uint32_t>(i);
        ASSERT_LE(ulps(Normal::quantile<float, true>(x), Normal::quantile<float>(x)), exact ? 0 : 12) << x;
        if constexpr (in_double)
        {
            ASSERT_LE(ulps(Normal::quantile<double, true>(x), Normal::quantile<double>(x)), exact ? 0 : 1) << x;
        }
    }
}

// The batch applies the parameters as a single sample does, on both sides of the switch to single samples, with and without a covariance.
TYPED_TEST(NormalBatch, AppliesTheParameters)
{
    SKIP_UNLESS_SUPPORTED();
    using Sampler = NormalSampler2D<TypeParam::mapping, typename TypeParam::Real>;
    for (const Sampler& normal : {Sampler{-3.0f, 0.25f}, Sampler{{-3.0f, 2.0f}, Covariance2D{0.0625f, -0.03f, 0.09f}}})
    {
        SplitMix batch{15}, single{15};
        std::vector<NormalVariates> out(1003);
        normal.sample(out, batch);
        for (const NormalVariates& n : out)
        {
            const NormalVariates expected = normal(single);
            ASSERT_NEAR(n.x, expected.x, exact ? 0.0 : 4e-6);
            ASSERT_NEAR(n.y, expected.y, exact ? 0.0 : 4e-6);
        }
        EXPECT_EQ(batch(), single());
    }
}

TEST(NormalSampler, BatchMatchesSingleSamples)
{
    SKIP_UNLESS_SUPPORTED();
    const auto check = [](auto normal) {
        SplitMix batch{16}, single{16};
        std::vector<float> out(5003);
        normal.sample(out, batch);
        for (const float n : out)
        {
            const float expected = normal(single);
            ASSERT_NEAR(n, expected, exact ? 0.0 : 4e-6);
        }
        EXPECT_EQ(batch(), single());
    };
    check(NormalSampler<double>{-3.0f, 0.25f});
    check(NormalSampler<float>{-3.0f, 0.25f});
}

TEST(NormalSampler3D, BatchMatchesSingleSamples)
{
    SKIP_UNLESS_SUPPORTED();
    const auto check = [](auto normal) {
        constexpr NormalVariates3D untouched{123.0f, 456.0f, 789.0f};
        SplitMix batch{17}, single{17};
        for (const std::size_t n : {0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 255, 256, 257, 511, 512, 513, 100'000})
        {
            std::vector<NormalVariates3D> out(n + 1, untouched);
            normal.sample(std::span(out).first(n), batch);
            for (std::size_t i = 0; i < n; ++i)
            {
                const NormalVariates3D expected = normal(single);
                ASSERT_NEAR(out[i].x, expected.x, exact ? 0.0 : 4e-6) << i << " of " << n;
                ASSERT_NEAR(out[i].y, expected.y, exact ? 0.0 : 4e-6) << i << " of " << n;
                ASSERT_NEAR(out[i].z, expected.z, exact ? 0.0 : 4e-6) << i << " of " << n;
            }
            ASSERT_EQ(out[n].x, untouched.x) << "wrote past the end of " << n;
            ASSERT_EQ(out[n].y, untouched.y) << "wrote past the end of " << n;
            ASSERT_EQ(out[n].z, untouched.z) << "wrote past the end of " << n;
            // The same number of values drawn, so the next one is the same too.
            ASSERT_EQ(batch(), single()) << n;
        }
    };
    check(NormalSampler3D<double>{-3.0f, 0.25f});
    check(NormalSampler3D<float>{-3.0f, 0.25f});
    const Covariance3D covariance{0.0625f, -0.03f, 0.01f, 0.09f, 0.02f, 0.04f};
    check(NormalSampler3D<double>{{-3.0f, 2.0f, 1.0f}, covariance});
    check(NormalSampler3D<float>{{-3.0f, 2.0f, 1.0f}, covariance});
}
