// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2027 Matthew Jones
// Points from a Gaussian splat.
//
// 3D Gaussian splatting describes a scene as millions of soft ellipsoids. Each is a 3D normal
// distribution with a centre, a rotation, and a standard deviation along each of its own axes.
// Drawing points from them turns the scene into a point cloud.
//
// A splat is a round, standard normal cloud that has been stretched along x, y and z, then turned,
// then moved to its centre. The stretch and the turn together are a matrix whose columns are the
// splat's axes, each as long as its standard deviation. NormalSampler3D takes that matrix as it is.
//
// The sampler works out a cheaper, triangular matrix with the same distribution, once, when it is
// made. So make one sampler for each splat and keep it, rather than one for each point.
#include <mmj/numerics/sampling/normal.hpp>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace mmj::numerics::sampling;
using Vector = NormalVariates3D;                     // x, y and z

Vector operator*(float k, Vector v) { return {k * v.x, k * v.y, k * v.z}; }
Vector operator-(Vector a, Vector b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
float dot(Vector a, Vector b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

int main() {
    // A thin leaf: 2 wide, 0.5 across and 0.01 thick. The three axes are perpendicular, with length 1.
    const Vector centre{1.0f, 2.0f, 3.0f};
    const Vector axis[3] = {{2 / 3.0f, 2 / 3.0f, 1 / 3.0f},
                            {-2 / 3.0f, 1 / 3.0f, 2 / 3.0f},
                            {1 / 3.0f, -2 / 3.0f, 2 / 3.0f}};
    const float size[3] = {2.0f, 0.5f, 0.01f};       // the standard deviation along each axis

    const NormalSampler3D<> splat{
        centre, LinearTransform3D::from_columns(size[0] * axis[0], size[1] * axis[1], size[2] * axis[2])};

    std::mt19937 rng(42);
    std::vector<Vector> points(200'000);
    splat.sample(points, rng);                       // all of them at once
    std::printf("the first point: (%.3f, %.3f, %.3f)\n", points[0].x, points[0].y, points[0].z);

    // Look at the points along the splat's own axes, in units of its size. That undoes the stretch
    // and the turn, so what is left has to be a standard normal cloud.
    double squares[3] = {};
    int inside = 0;
    for (Vector p : points) {
        double r2 = 0;
        for (int i = 0; i < 3; ++i) {
            const double t = dot(p - centre, axis[i]) / size[i];
            squares[i] += t * t;
            r2 += t * t;
        }
        inside += r2 < 1;
    }

    const double n = double(points.size());
    bool ok = true;
    for (int i = 0; i < 3; ++i) {
        const double measured = size[i] * std::sqrt(squares[i] / n);
        std::printf("standard deviation along axis %d: %.4f, expected %.4f\n", i + 1, measured, size[i]);
        ok &= std::abs(measured / size[i] - 1) < 0.01;
    }

    // The known answer: in 3D, only 19.9% of the points are within one standard deviation, the
    // ellipsoid that is usually drawn. In 1D it is the familiar 68%. (This example is also a test.)
    const double expected = std::erf(std::sqrt(0.5)) - std::sqrt(2 / 3.14159265358979) * std::exp(-0.5);
    std::printf("inside the ellipsoid: %.1f%%, expected %.1f%%\n", 100 * inside / n, 100 * expected);
    ok &= std::abs(inside / n - expected) < 0.005;
    if (!ok)
        std::printf("wrong: too far from the known answer\n");
    return ok ? 0 : 1;
}
