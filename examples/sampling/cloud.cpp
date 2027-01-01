// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2027 Matthew Jones
// Light through a cloud, one photon at a time.
//
// Daylight falls on a flat layer of cloud. How much comes out below, and how much goes back up?
// A photon's life in the cloud is a random walk:
//
//   1. It enters in a random direction. An overcast sky, equally bright all over, sends light
//      through a flat surface with a density proportional to cos(theta): CosineHemisphereSampler.
//   2. It flies in a straight line until it hits a droplet. The droplets are scattered at random,
//      so the distance is exponential: ExponentialSampler, with the droplets' density as its rate.
//   3. The droplet sends it off in a new direction, here any direction alike: UniformSphereSampler.
//      Water hardly absorbs light, so the photon is never lost.
//
// Steps 2 and 3 repeat until the photon leaves through the top or the bottom.
//
// The result depends only on the optical thickness, the thickness times the rate: the number of
// droplets a photon would hit on average if it flew straight down through the cloud.
#include <mmj/numerics/sampling/exponential.hpp>
#include <mmj/numerics/sampling/sphere.hpp>
#include <cmath>
#include <cstdio>
#include <random>

using namespace mmj::numerics::sampling;

// The fraction of the photons that come out at the bottom. Lengths are in metres.
double transmitted(float thickness, const ExponentialSampler& free_path, int photons, auto& next) {
    int through = 0;
    for (int i = 0; i < photons; ++i) {
        float depth = 0;
        UnitVector d = CosineHemisphereSampler::sample(next);    // z points down, into the cloud
        for (;;) {
            depth += d.z * free_path(next);                      // fly to the next droplet
            if (depth < 0 || depth > thickness)
                break;                                           // out of the cloud
            d = UniformSphereSampler::sample(next);              // scatter
        }
        through += depth > thickness;
    }
    return double(through) / photons;
}

int main() {
    std::mt19937 rng(42);
    const int photons = 200'000;
    const ExponentialSampler free_path{0.02f};                   // a droplet every 50 m on average

    // The known answers, from the integral equation for this problem. It is also that of the heat
    // that radiates between two black plates: M. Heaslet and R. Warming, 1965.
    const struct { float thickness; double expected; } clouds[] = {
        {25.0f, 0.7042}, {50.0f, 0.5534}, {100.0f, 0.3901}};

    bool ok = true;
    for (const auto& [thickness, expected] : clouds) {
        const double t = transmitted(thickness, free_path, photons, rng);
        std::printf("%3.0f m of cloud: %.1f%% of the light comes through, expected %.1f%%\n",
                    thickness, 100 * t, 100 * expected);
        ok &= std::abs(t - expected) < 0.005;                    // over 4 standard errors
    }
    std::printf("%s\n", ok ? "all as expected" : "wrong: too far from the known answers");
    return ok ? 0 : 1;                                           // this example is also a test
}
