// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// The three forms of the conversions in distribution/detail/conversion.hpp must agree for every input. Built
// with the default flags, and with -ffast-math for x86-64 and AVX2, where the compiler vectorises them.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#include <mmj/numerics/distribution/detail/conversion.hpp>

using namespace mmj::numerics::distribution;

namespace {

bool supported()
{
#ifdef MMJ_TEST_VECTOR_SUPPORTED
    static_assert(detail::vector_sqrt && detail::vector_log);
    return MMJ_TEST_VECTOR_SUPPORTED;
#else
    return true;
#endif
}

// The bits of the three conversions of n inputs from `first`, in a loop that can be vectorised.
constexpr std::size_t n = 4096;
using Block = std::array<std::uint32_t, n>;

template <detail::Conversion How>
void convert(std::uint32_t first, Block& plain, Block& complement, Block& rounding)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        const std::uint32_t x = first + static_cast<std::uint32_t>(i);
        const float t = detail::complement_to_float<How>(x);
        plain[i] = std::bit_cast<std::uint32_t>(detail::to_float<How>(x));
        complement[i] = std::bit_cast<std::uint32_t>(t);
        rounding[i] = std::bit_cast<std::uint32_t>(detail::complement_rounding<How>(x, t));
    }
}

// Whether the forms agree on blocks begin, begin + step, ... below end.
bool agree(std::uint32_t begin, std::uint32_t end, std::uint32_t step)
{
    Block a[3], b[3], c[3];
    for (std::uint32_t block = begin; block < end; block += step)
    {
        convert<detail::Conversion::Plain>(block * std::uint32_t{n}, a[0], a[1], a[2]);
        convert<detail::Conversion::Vector>(block * std::uint32_t{n}, b[0], b[1], b[2]);
        convert<detail::Conversion::Scalar>(block * std::uint32_t{n}, c[0], c[1], c[2]);
        if (a[0] != b[0] || a[1] != b[1] || a[2] != b[2])
            return false;
        if (a[0] != c[0] || a[1] != c[1] || a[2] != c[2])
            return false;
    }
    return true;
}

constexpr std::uint32_t blocks = std::uint32_t{1} << 20;   // blocks * n = 2^32

} // namespace

// With Clang on x86-64, scalar_cast() is written in assembly.
TEST(Conversion, ScalarCastMatchesCast)
{
    if (!supported())
        GTEST_SKIP() << "not supported by this processor";
    const auto check = [](std::int64_t v) {
        ASSERT_EQ(detail::scalar_cast<float>(v), static_cast<float>(v)) << v;
        ASSERT_EQ(detail::scalar_cast<double>(v), static_cast<double>(v)) << v;
    };
    for (int bit = 0; bit < 63; ++bit)
        for (std::int64_t d = -3; d <= 3; ++d)
        {
            check((std::int64_t{1} << bit) + d);
            check(-(std::int64_t{1} << bit) + d);
        }
    std::uint64_t z = 1;
    for (int i = 0; i < 1'000'000; ++i)
    {
        z = z * 6364136223846793005u + 1442695040888963407u;
        check(static_cast<std::int64_t>(z) >> (i % 64));
    }
}

TEST(Conversion, FormsAgreeOnSample)
{
    if (!supported())
        GTEST_SKIP() << "not supported by this processor";
    EXPECT_TRUE(agree(0, 64, 1));                  // the first inputs
    EXPECT_TRUE(agree(blocks - 64, blocks, 1));    // the last
    EXPECT_TRUE(agree(0, blocks, 1021));           // and blocks spread over the rest
}

TEST(Conversion, FormsAgreeOnEveryInput)
{
#ifndef NDEBUG
    GTEST_SKIP() << "seconds in a Release build, minutes in Debug";
#else
    if (!supported())
        GTEST_SKIP() << "not supported by this processor";
    const std::uint32_t threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    std::vector<char> ok(threads, 0);
    for (std::uint32_t t = 0; t < threads; ++t)
        pool.emplace_back([&ok, t, threads] { ok[t] = agree(t, blocks, threads); });
    for (auto& th : pool)
        th.join();
    EXPECT_TRUE(std::all_of(ok.begin(), ok.end(), [](char v) { return v != 0; }));
#endif
}
