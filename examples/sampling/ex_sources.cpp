// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2027 Matthew Jones
#include <mmj/numerics/sampling/normal.hpp>
#include <cstdint>
#include <cstdio>
#include <random>
using mmj::numerics::sampling::NormalSampler;

int main() {
    const NormalSampler<> normal;                    // mean 0, standard deviation 1

    std::mt19937 engine(42);                         // a standard engine, as it is
    std::printf("mt19937:    %.3f\n", normal(engine));

    std::uint64_t state = 42;                        // a lambda: here the SplitMix64 generator
    auto splitmix = [&state] {
        std::uint64_t z = state += 0x9e3779b97f4a7c15;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
        return static_cast<std::uint32_t>((z ^ (z >> 31)) >> 32);
    };
    std::printf("SplitMix64: %.3f\n", normal(splitmix));

    // minstd_rand gives fewer than 32 random bits, so normal(minstd_rand) does not compile.
    // This standard adapter collects enough of them.
    std::independent_bits_engine<std::minstd_rand, 32, std::uint32_t> wrapped(42);
    std::printf("minstd:     %.3f\n", normal(wrapped));

    // Evenly spaced values, not random at all. Each variate depends on one value only, so they
    // come out evenly spread too, in ascending order: the middles of 8 equally likely slices.
    std::uint32_t x = 0x1000'0000;
    auto even = [&x] { const std::uint32_t now = x; x += 0x2000'0000; return now; };
    std::printf("even:      ");
    for (float z : normal.sample<8>(even))
        std::printf(" %.3f", z);
    std::printf("\n");
}
