// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2027 Matthew Jones
// Pi, by throwing darts at a circle.
//
// Draw a circle that just fits inside a square, and throw darts at the square at random. The
// circle covers pi/4 of the square, so that is the fraction of the darts that land in it. Count
// them, multiply the fraction by 4, and you have an estimate of pi.
//
// DiscSampler already plays this game. To find a random point of the unit disc, it takes two
// random numbers as a point of the square around it, and tries again until one is inside. So each
// point it returns is a hit, and every pair of numbers that it used is a throw. All that is left
// to do is to count the numbers, which a small lambda around the generator does.
//
// The hit test is exact: the coordinates are integers, and so is the sum of their squares. No
// dart near the edge is ever put on the wrong side by rounding.
#include <mmj/numerics/sampling/disc.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <numbers>
#include <random>

using mmj::numerics::sampling::DiscSampler;

int main() {
    std::mt19937 rng(42);
    std::int64_t numbers = 0;                        // how many random numbers were used
    auto counted = [&] {
        ++numbers;
        return static_cast<std::uint32_t>(rng());
    };

    bool ok = true;
    std::int64_t hits = 0;
    for (std::int64_t target : {100, 10'000, 1'000'000}) {
        for (; hits < target; ++hits)
            DiscSampler::sample(counted);            // throws until it hits

        const std::int64_t throws = numbers / 2;     // x and y
        const double pi = 4 * double(hits) / double(throws);
        const double error = std::abs(pi - std::numbers::pi);

        // A hundred times as many darts give only one more digit: the error shrinks with the
        // square root of their number.
        const double standard_error = std::numbers::pi * std::sqrt((1 - std::numbers::pi / 4) / double(hits));
        std::printf("%7lld hits in %7lld throws: pi is about %.5f, error %.5f, typically %.5f\n",
                    static_cast<long long>(hits), static_cast<long long>(throws), pi, error, standard_error);
        ok &= error < 5 * standard_error;
    }
    std::printf("%s\n", ok ? "close enough to pi" : "wrong: too far from pi");
    return ok ? 0 : 1;                               // this example is also a test
}
