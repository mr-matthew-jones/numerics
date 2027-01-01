// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2027 Matthew Jones
#include <mmj/numerics/sampling/sphere.hpp>
#include <cstdio>
#include <random>
using namespace mmj::numerics::sampling;

int main() {
    std::mt19937 rng(42);

    const UnitVector c = CosineHemisphereSampler::sample(rng);    // z >= 0, density cos(theta)/pi
    const UnitVector h = UniformHemisphereSampler::sample(rng);   // z > 0, every direction alike
    const UnitVector s = UniformSphereSampler::sample(rng);       // the whole sphere
    std::printf("cosine hemisphere:  (%.3f, %.3f, %.3f)\n", c.x, c.y, c.z);
    std::printf("uniform hemisphere: (%.3f, %.3f, %.3f)\n", h.x, h.y, h.z);
    std::printf("uniform sphere:     (%.3f, %.3f, %.3f)\n", s.x, s.y, s.z);

    // All three start from a point of the unit disc. You can draw that once and map it yourself.
    const DiscSampler::Point p = DiscSampler::sample(rng);
    std::printf("one disc point, two heights: %.3f and %.3f\n",
                CosineHemisphereSampler::transform(p).z, UniformHemisphereSampler::transform(p).z);
}
