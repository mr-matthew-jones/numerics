// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2027 Matthew Jones
#include <mmj/numerics/sampling/normal.hpp>
#include <cstdio>
#include <random>
using namespace mmj::numerics::sampling;

int main() {
    std::mt19937 rng(42);

    const NormalSampler2D<> round{{1.0f, 2.0f}, 0.5f};          // a mean for each coordinate
    const NormalVariates p = round(rng);
    std::printf("round:    (%.3f, %.3f)\n", p.x, p.y);

    // Variances 4 and 2 on the diagonal, and a covariance of 1, so x and y tend to rise together.
    const NormalSampler2D<> tilted{{1.0f, 2.0f}, Covariance2D{.xx = 4.0f, .xy = 1.0f, .yy = 2.0f}};
    const NormalVariates q = tilted(rng);
    std::printf("tilted:   (%.3f, %.3f)\n", q.x, q.y);

    // Another method, with float arithmetic throughout. The distribution is the same.
    const NormalSampler2D<NormalMethod::PolarModified, float> polar{1.0f, 0.5f};
    const NormalVariates r = polar(rng);
    std::printf("polar:    (%.3f, %.3f)\n", r.x, r.y);

    const NormalSampler3D<> cloud{0.0f, 1.0f};                  // the same in 3D
    for (const NormalVariates3D& v : cloud.sample<3>(rng))
        std::printf("3D:       (%.3f, %.3f, %.3f)\n", v.x, v.y, v.z);
}
