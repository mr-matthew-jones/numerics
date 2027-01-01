// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2027 Matthew Jones
#include <mmj/numerics/sampling/exponential.hpp>
#include <mmj/numerics/sampling/gumbel.hpp>
#include <mmj/numerics/sampling/lognormal.hpp>
#include <mmj/numerics/sampling/weibull.hpp>
#include <cstdio>
#include <random>
using namespace mmj::numerics::sampling;

// Every sampler is called in the same way, so generic code can take any of them.
double mean(const auto& sampler, auto& next) {
    const int n = 100'000;
    double sum = 0;
    for (int i = 0; i < n; ++i)
        sum += sampler(next);
    return sum / n;
}

int main() {
    std::mt19937 rng(42);

    const ExponentialSampler wait{0.5f};             // rate 0.5
    const LognormalSampler<> size{-1.0f, 0.5f};      // mean and standard deviation of the logarithm
    const WeibullSampler<> wind{2.0f, 8.0f};         // shape 2, scale 8
    const GumbelSampler flood{10.0f, 2.0f};          // location 10, scale 2

    std::printf("one of each: %.3f %.3f %.3f %.3f\n", wait(rng), size(rng), wind(rng), flood(rng));

    std::printf("exponential: mean %.3f, expected 2.000\n", mean(wait, rng));     // 1/rate
    std::printf("lognormal:   mean %.3f, expected 0.417\n", mean(size, rng));     // exp(-1 + 0.5^2/2)
    std::printf("Weibull:     mean %.3f, expected 7.090\n", mean(wind, rng));     // 8 * gamma(1 + 1/2)
    std::printf("Gumbel:      mean %.3f, expected 11.154\n", mean(flood, rng));   // 10 + 0.5772 * 2
}
