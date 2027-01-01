// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2027 Matthew Jones
#include <mmj/numerics/sampling/normal.hpp>
#include <cstdio>
#include <random>
#include <vector>
using mmj::numerics::sampling::NormalSampler;

int main() {
    std::mt19937 rng(42);
    const NormalSampler<> height{170.0f, 8.0f};      // mean 170, standard deviation 8

    std::printf("one: %.1f\n", height(rng));
    std::printf("another mean, this once: %.1f\n", height(rng, {120.0f, 6.0f}));
    std::printf("standard normal: %.3f\n", NormalSampler<>::canonical(rng));   // needs no object

    auto [a, b, c] = height.sample<3>(rng);          // a std::array<float, 3>
    std::printf("three: %.1f %.1f %.1f\n", a, b, c);

    std::vector<float> many(100'000);
    height.sample(many, rng);                        // fills the vector, in fast blocks
    double sum = 0;
    for (float h : many)
        sum += h;
    std::printf("mean of %zu: %.2f\n", many.size(), sum / double(many.size()));
}
