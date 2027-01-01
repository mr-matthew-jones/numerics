// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2027 Matthew Jones
// The power in the wind, from Weibull wind speeds.
//
// The wind speeds at a site, over a year, follow a Weibull distribution closely. Two numbers
// describe the site: the scale, which is a typical speed, and the shape, which is how steady the
// wind is. A shape of 2 is common, and a higher one is steadier.
//
// The power in the wind grows with the cube of its speed, so the few windy hours carry most of
// the energy. Working out the power from the mean speed therefore gives far too little. Drawing
// many speeds and averaging their power gives the right answer, and it still works for a real
// turbine, whose output does not follow a simple formula.
#include <mmj/numerics/sampling/weibull.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using mmj::numerics::sampling::WeibullSampler;

// The power in the wind, in watts per square metre, at v metres per second.
double wind_power(double v) {
    const double air_density = 1.225;                // kilograms per cubic metre
    return air_density / 2 * v * v * v;
}

// The output of a turbine, as a fraction of its maximum. It starts at 3 m/s, reaches its maximum
// at 12 m/s, and shuts down above 25 m/s to protect itself.
double turbine_output(double v) {
    if (v < 3 || v > 25)
        return 0;
    return std::min(v * v * v / (12.0 * 12.0 * 12.0), 1.0);
}

int main() {
    std::mt19937 rng(42);
    const WeibullSampler<> wind{2.0f, 8.0f};         // shape 2, scale 8 m/s

    std::vector<float> speeds(1'000'000);
    wind.sample(speeds, rng);                        // all of them at once

    double speed = 0, power = 0, output = 0;
    for (float v : speeds) {
        speed += v;
        power += wind_power(v);
        output += turbine_output(v);
    }
    const double n = double(speeds.size());
    speed /= n;
    power /= n;
    output /= n;

    std::printf("mean wind speed: %.2f m/s\n", speed);
    std::printf("power at the mean speed: %.0f W/m^2\n", wind_power(speed));
    std::printf("mean power:              %.0f W/m^2\n", power);
    std::printf("the turbine gives %.0f%% of its maximum on average\n", 100 * output);

    // The known answer: the mean of speed^k is scale^k * gamma(1 + k / shape).
    const double scale = wind.scale(), shape = wind.shape();
    const double expected_speed = scale * std::tgamma(1 + 1 / shape);
    const double expected_power = wind_power(scale) * std::tgamma(1 + 3 / shape);
    std::printf("expected: %.2f m/s and %.0f W/m^2\n", expected_speed, expected_power);

    // Both are within 1%. (This example is also a test.)
    const bool ok = std::abs(speed / expected_speed - 1) < 0.01 && std::abs(power / expected_power - 1) < 0.01;
    if (!ok)
        std::printf("wrong: too far from the known answer\n");
    return ok ? 0 : 1;
}
