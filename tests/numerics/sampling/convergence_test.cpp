// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
//
// How fast an integral over the normal distribution converges with each NormalMethod.
//
// Each test estimates the expected value of a signal (support/normal_signals.hpp), where the exact
// answer is known, and compares the root-mean-square (RMS) error of the methods over many randomisations of
// the same points. The points come from OpenQMC, which is a dependency of this test and of
// tools/convergence/ only: see MMJ_NUMERICS_TEST_OPENQMC in CMakeLists.txt.
//
// This is the quick subset. For every signal and method, with charts, see docs/convergence.md.
//
// What to expect, and what the tests check:
//
// - Independent random points: no difference. Every method gives exact normal variates.
// - Sobol points, without rejection: the modified mapping has a smaller error than the classical one for
//   smooth signals, and its lead grows with the number of points.
// - Sobol points with rejection, taking the next point of the sequence each time: it depends on the
//   signal. Rejection cuts the square along the rim of the disc, and the cut points contribute an error
//   in proportion to f(rim) − E[f]. The classical mapping sends the rim to the mode, and the modified
//   one sends it to infinity. So the modified mapping wins for a signal that is concentrated at the
//   mode and vanishes in the tail, and the classical one wins for a signal that grows in the tail.
// - The inverse distribution function has no disc. It is the best for a signal along an axis, and
//   Box–Muller, which is not in the library, for a signal of the radius alone.
// - Blue noise between pixels: OpenQMC's blue noise sampler leaves the error within a pixel as it is, but
//   makes neighbouring pixels err in opposite directions, so that a blur removes more of it. The modified
//   mapping keeps more of that for a signal at the mode.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../support/normal_methods.hpp"
#include "../support/normal_signals.hpp"

using namespace mmj::numerics::sampling;
using namespace normal_methods;
using namespace normal_signals;

namespace {

constexpr int kRandomisations = 256;

const Signal& signal(std::string_view name)
{
    for (const Signal& s : kSignals)
        if (s.name == name)
            return s;
    throw std::invalid_argument(std::string(name));
}

// The RMS error of the mean of `count` samples.
template <class Method, class Points = Sobol>
double rms(const Signal& s, int count)
{
    double total = 0;
    for (int i = 0; i < kRandomisations; ++i)
    {
        Points next(i);
        const View v = view(i);
        double sum = 0;
        for (int n = 0; n < count; ++n)
        {
            const NormalVariates g = Method::sample(next);
            sum += s.f(double(g.x), double(g.y), v);
        }
        const double error = sum / count - s.exact(v);
        total += error * error;
    }
    return std::sqrt(total / kRandomisations);
}

// How many times larger the error of A is than that of B, so above 1 when B is better.
template <class A, class B, class Points = Sobol>
double ratio(const char* name, int count)
{
    const double a = rms<A, Points>(signal(name), count), b = rms<B, Points>(signal(name), count);
    std::printf("%-22s %6d points: RMS error %.3e and %.3e, ratio %.2f\n", name, count, a, b, a / b);
    return a / b;
}

using Inverse = Library<NormalMethod::InverseCdf>;
using ConcentricModified = Library<NormalMethod::ConcentricModified>;
using ConcentricClassical = Library<NormalMethod::ConcentricClassical>;
using PolarModified = Library<NormalMethod::PolarModified>;
using PolarClassical = Library<NormalMethod::PolarClassical>;

} // namespace

// Checks each exact answer by a sum over a grid, which shares nothing with the samplers. The grid is
// turned and shifted, so that no edge of a signal runs along it or through many of its points. The sum converges very fast for a smooth signal, but only
// slowly across an edge or a crease, so those have a finer grid and a wider tolerance.
TEST(NormalSignals, ExactAnswers)
{
    const double c = std::cos(0.5), s = std::sin(0.5);
    for (const Signal& signal : kSignals)
    {
        const double step = signal.smooth ? 1.0 / 32 : 1.0 / 128, reach = signal.smooth ? 10 : 6;
        const int cells = int(reach / step);
        const auto at = [&](int cell, double shift) { return (cell + shift) * step; };
        const auto weights = [&](double shift) {
            std::vector<double> w;
            for (int a = -cells; a <= cells; ++a)
                w.push_back(step * std::exp(-0.5 * at(a, shift) * at(a, shift)) / std::sqrt(2 * std::numbers::pi));
            return w;
        };
        const std::vector<double> weight_p = weights(0.31), weight_q = weights(0.77);
        for (const int i : {0, 700})
        {
            const View v = view(i);
            double sum = 0;
            for (int a = -cells; a <= cells; ++a)
                for (int b = -cells; b <= cells; ++b)
                {
                    const double p = at(a, 0.31), q = at(b, 0.77);
                    sum += weight_p[std::size_t(a + cells)] * weight_q[std::size_t(b + cells)] * signal.f(c * p - s * q, s * p + c * q, v);
                }
            const double exact = signal.exact(v);
            EXPECT_NEAR(sum, exact, signal.smooth ? 1e-12 * std::max(1.0, exact) : std::min(2e-4, 0.02 * exact)) << signal.name;
        }
    }
}

TEST(NormalConvergence, RandomPointsShowNoDifference)
{
    for (const char* name : {"Rotated gradient", "Rotated edge", "Centred spot", "Zone plate"})
        for_each_method([&](const char* method, auto m) {
            const double r = ratio<decltype(m), Inverse, Random>(name, 1024);
            EXPECT_GT(r, 0.75) << name << ", " << method;
            EXPECT_LT(r, 1.33) << name << ", " << method;
        });
}

TEST(NormalConvergence, ModifiedIsBetterWithoutRejection)
{
    for (const char* name : {"Rotated gradient", "Rotated wide stripes", "Horizontal parabola"})
        EXPECT_GT((ratio<ConcentricClassical, ConcentricModified>(name, 4096)), 2.0);
    for (const char* name : {"Centred spot", "Off-centre spot", "Zone plate"})
        EXPECT_GT((ratio<ConcentricClassical, ConcentricModified>(name, 4096)), 1.2);
}

// The same on OpenQMC's other sequences, one of which, the lattice, is built quite differently.
TEST(NormalConvergence, ModifiedIsBetterOnEverySequence)
{
    for_each_sequence([&](const char* sequence, auto type) {
        for (const char* name : {"Rotated gradient", "Zone plate"})
            EXPECT_GT((ratio<ConcentricClassical, ConcentricModified, typename decltype(type)::Type>(name, 1024)), 1.3)
                << name << ", " << sequence;
    });
}

// Not only a smaller error, but a slightly faster fall. Each ratio is an estimate, with an error of several
// percent, so this compares the two ends of a long range.
TEST(NormalConvergence, ModifiedLeadGrowsWithoutRejection)
{
    for (const char* name : {"Horizontal gradient", "Horizontal parabola"})
        EXPECT_GT((ratio<ConcentricClassical, ConcentricModified>(name, 16384)),
                  1.25 * (ratio<ConcentricClassical, ConcentricModified>(name, 16)));
}

TEST(NormalConvergence, RejectionMakesItDependOnTheSignal)
{
    // The spot vanishes in the tail: |f(rim) − E[f]| is 0.8 for the classical mapping, 0.2 for the modified.
    EXPECT_GT((ratio<PolarClassical, PolarModified>("Centred spot", 4096)), 2.0);
    // The gradient is 0 = E[f] at the mode, so the classical mapping has no error from the cut. In the tail it grows.
    EXPECT_LT((ratio<PolarClassical, PolarModified>("Rotated gradient", 4096)), 0.5);
}

TEST(NormalConvergence, InverseCdfAgainstTheDisc)
{
    for (const char* name : {"Horizontal gradient", "Vertical stripes", "Vertical edge"})
        EXPECT_GT((ratio<ConcentricModified, Inverse>(name, 1024)), 1.3);
    // Signals that favour neither are close.
    for (const char* name : {"Rotated gradient", "Rotated edge", "Off-centre spot", "Zone plate"})
        EXPECT_GT((ratio<ConcentricModified, Inverse>(name, 1024)), 0.75);
    EXPECT_GT((ratio<Inverse, BoxMuller>("Centred spot", 1024)), 1.3);
}

// The same signal in every pixel, so that the errors of neighbouring pixels can cancel.
TEST(NormalConvergence, ModifiedKeepsBlueNoiseBetweenPixels)
{
    const Signal& spot = signal("Centred spot");
    constexpr int side = 128, points = 16, radius = 6;
    std::vector<char> cache(oqmc::SobolBnSampler::cacheSize);
    oqmc::SobolBnSampler::initialiseCache(cache.data());

    std::vector<double> classical(side * side), modified(side * side);
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
        {
            double c = 0, m = 0;
            for (int i = 0; i < points; ++i)
            {
                std::uint32_t v[2];
                oqmc::SobolBnSampler(x, y, 0, i, cache.data()).newDomain(0).drawSample<2>(v);
                const DiscSampler::Point p = DiscSampler::concentric(v[0], v[1]);
                const NormalVariates nc = NormalDistributionSampler<NormalMethod::PolarClassical>::transform(p);
                const NormalVariates nm = NormalDistributionSampler<NormalMethod::PolarModified>::transform(p);
                c += spot.f(double(nc.x), double(nc.y), {});
                m += spot.f(double(nm.x), double(nm.y), {});
            }
            classical[std::size_t(y * side + x)] = c / points - spot.exact({});
            modified[std::size_t(y * side + x)] = m / points - spot.exact({});
        }

    // RMS error after a Gaussian blur with a standard deviation of 2 pixels, away from the border.
    const auto blurred = [](const std::vector<double>& image) {
        double total = 0;
        for (int y = radius; y < side - radius; ++y)
            for (int x = radius; x < side - radius; ++x)
            {
                double sum = 0, weight = 0;
                for (int j = -radius; j <= radius; ++j)
                    for (int i = -radius; i <= radius; ++i)
                    {
                        const double w = std::exp(-(i * i + j * j) / 8.0);
                        sum += w * image[std::size_t((y + j) * side + x + i)];
                        weight += w;
                    }
                total += (sum / weight) * (sum / weight);
            }
        return std::sqrt(total) / (side - 2 * radius);
    };
    const auto rms = [](const std::vector<double>& image) {
        double total = 0;
        for (const double e : image)
            total += e * e;
        return std::sqrt(total) / side;
    };

    // How much of the error is left after the blur, relative to its size before.
    const double c = blurred(classical) / rms(classical), m = blurred(modified) / rms(modified);
    std::printf("left after the blur: %.3f classical, %.3f modified\n", c, m);
    EXPECT_LT(m, 0.75 * c);
}
