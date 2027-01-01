// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2027 Matthew Jones
// How much of the sky does a balloon hide? Two ways to choose the directions.
//
// A patch of ground is lit by an evenly bright sky, and a balloon overhead blocks part of it. To
// find how much light is lost, look up in many random directions and see which ones hit the
// balloon. A renderer does this at every point of an image, as ambient occlusion.
//
// Light that arrives at a slant is spread over more ground, so each direction counts in
// proportion to cos(theta), its z component. There are two ways to take that into account:
//
//   - UniformHemisphereSampler picks every direction alike, and each hit is weighted by 2z.
//   - CosineHemisphereSampler picks directions in proportion to z, so each hit counts as 1.
//
// Both averages approach the same answer. The second wastes no effort on directions that hardly
// matter, so its results vary less and it needs fewer samples. This is importance sampling.
#include <mmj/numerics/sampling/sphere.hpp>
#include <cmath>
#include <cstdio>
#include <random>

using namespace mmj::numerics::sampling;

// The balloon as it is seen from the ground: the direction of its centre, and the ratio of its
// radius to its distance, which is the sine of its apparent radius.
constexpr UnitVector centre{0.6f, 0.0f, 0.8f};
constexpr float radius_over_distance = 0.5f;

bool hits_balloon(UnitVector d) {
    const float cos_angle = d.x * centre.x + d.y * centre.y + d.z * centre.z;
    return cos_angle > std::sqrt(1 - radius_over_distance * radius_over_distance);
}

struct Estimate { double mean, variance; };                      // the variance of one sample

// Averages n values of f().
Estimate average(int n, auto f) {
    double sum = 0, squares = 0;
    for (int i = 0; i < n; ++i) {
        const double v = f();
        sum += v;
        squares += v * v;
    }
    const double mean = sum / n;
    return {mean, squares / n - mean * mean};
}

int main() {
    std::mt19937 rng(42);
    const int n = 1'000'000;

    const Estimate uniform = average(n, [&] {
        const UnitVector d = UniformHemisphereSampler::sample(rng);
        return hits_balloon(d) ? 2.0 * d.z : 0.0;
    });
    const Estimate cosine = average(n, [&] {
        return hits_balloon(CosineHemisphereSampler::sample(rng)) ? 1.0 : 0.0;
    });

    // The known answer, for a ball that is wholly above the horizon: (radius / distance)^2 * z.
    const double expected = radius_over_distance * radius_over_distance * centre.z;
    std::printf("light lost to the balloon: expected %.4f\n", expected);
    std::printf("  uniform directions: %.4f, variance %.3f\n", uniform.mean, uniform.variance);
    std::printf("  cosine directions:  %.4f, variance %.3f\n", cosine.mean, cosine.variance);
    std::printf("uniform directions need %.1f times as many samples for the same error\n",
                uniform.variance / cosine.variance);

    // Each mean is within 5 standard errors. (This example is also a test.)
    const auto close = [&](Estimate e) {
        return std::abs(e.mean - expected) < 5 * std::sqrt(e.variance / n);
    };
    const bool ok = close(uniform) && close(cosine) && cosine.variance < uniform.variance;
    if (!ok)
        std::printf("wrong: too far from the known answer\n");
    return ok ? 0 : 1;
}
