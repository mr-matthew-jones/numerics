// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
//
// Measures the entropy of every distribution function's output, with each 32-bit input equally likely, and writes
// it to stdout as JSON. tools/docs/run_entropy.py builds and runs this.
//
// It counts how many inputs give each float, over all of them, so it is exact for any function. The accuracy sweeps
// count runs of equal neighbouring outputs instead, which needs no memory but counts a value again when it comes back
// later. That reads high for a function that rises and falls, or whose rounding errors make it waver.
//
// It takes about 4 GB of memory. The classes with a float input are left out: their inputs are not equally likely.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "../../tests/numerics/support/std_exponential.hpp"
#include <mmj/numerics/distribution/cosine_hemisphere.hpp>
#include <mmj/numerics/distribution/exponential.hpp>
#include <mmj/numerics/distribution/normal.hpp>
#include <mmj/numerics/distribution/normal_polar_scale.hpp>
#include <mmj/numerics/distribution/uniform_hemisphere.hpp>
#include <mmj/numerics/distribution/uniform_sphere.hpp>

using namespace mmj::numerics::distribution;

namespace {

// Magnitudes from 2^-34 up to 2^20 have a counter each. Zero and infinity have the first two.
constexpr std::uint32_t kLow = std::bit_cast<std::uint32_t>(0x1p-34f), kHigh = std::bit_cast<std::uint32_t>(0x1p20f);
constexpr std::uint32_t kInfinity = 0x7f80'0000u;
constexpr std::size_t kSlots = kHigh - kLow + 2;

std::vector<std::uint32_t> counts(2 * kSlots);
bool first = true;

std::size_t slot(float value)
{
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value), magnitude = bits & 0x7fff'ffffu;
    const std::size_t negative = bits >> 31 ? kSlots : 0;
    if (magnitude == 0)
        return 0;   // -0 and 0 are the same value
    if (magnitude == kInfinity)
        return negative + 1;
    if (magnitude < kLow || magnitude >= kHigh) {
        std::fprintf(stderr, "the output %g has no counter\n", double(value));
        std::exit(1);
    }
    return negative + 2 + (magnitude - kLow);
}

template <class Function>
void measure(const char* name, Function function, std::uint64_t begin)
{
    constexpr std::uint64_t kEnd = std::uint64_t{1} << 32, kBlock = 1 << 20;
    std::fill(counts.begin(), counts.end(), 0u);
    std::atomic<std::uint64_t> next{0};
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < std::max(1u, std::thread::hardware_concurrency()); ++t)
        threads.emplace_back([&] {
            for (std::uint64_t block; (block = next++ * kBlock) < kEnd;)
                for (std::uint64_t x = std::max(begin, block); x < block + kBlock; ++x)
                    std::atomic_ref(counts[slot(function(std::uint32_t(x)))]).fetch_add(1, std::memory_order_relaxed);
        });
    for (std::thread& t : threads)
        t.join();

    double n_log_n = 0;
    std::uint64_t distinct = 0;
    for (const std::uint32_t n : counts)
        if (n != 0) {
            n_log_n += double(n) * std::log2(double(n));
            ++distinct;
        }
    const double inputs = double(kEnd - begin);
    std::printf("%s\"%s\": {\"entropy_bits\": %.6f, \"distinct\": %llu}", first ? "{\n" : ",\n", name,
                std::log2(inputs) - n_log_n / inputs, static_cast<unsigned long long>(distinct));
    std::fflush(stdout);
    first = false;
}

template <class D>
void measure_class(const std::string& name, std::uint64_t begin = 0)
{
    measure((name + ".standard").c_str(), [](std::uint32_t x) { return D::standard(x); }, begin);
    if constexpr (requires { D::improved(std::uint32_t{}); })
        measure((name + ".improved").c_str(), [](std::uint32_t x) { return D::improved(x); }, begin);
    measure((name + ".accurate").c_str(), [](std::uint32_t x) { return D::accurate(x); }, begin);
    measure((name + ".reference").c_str(), [](std::uint32_t x) { return D::reference(x); }, begin);
}

} // namespace

int main()
{
    measure_class<CosineHemisphere>("CosineHemisphere");
    measure_class<Exponential>("Exponential");
    measure("Exponential.language", [](std::uint32_t x) { return std_exponential(x); }, 0);
    measure_class<Normal>("Normal");
    measure_class<NormalPolarScaleClassical>("NormalPolarScaleClassical", 1);   // infinite at zero
    measure_class<NormalPolarScaleModified>("NormalPolarScaleModified", 1);
    measure_class<UniformHemisphere>("UniformHemisphere");
    measure_class<UniformSphere>("UniformSphere");
    std::printf("\n}\n");
}
