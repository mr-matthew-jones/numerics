// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
//
// How fast an integral over the normal distribution converges with each polar mapping.
//
// Each test estimates E[f(X, Y)] for independent standard normal X and Y, where the exact value is
// known, and compares the root-mean-square (RMS) error of the classical and the modified mapping on
// the same input points. The points come from OpenQMC (https://github.com/AcademySoftwareFoundation/openqmc),
// which is a dependency of this test only: see MMJ_NUMERICS_TEST_OPENQMC in CMakeLists.txt.
//
// What to expect, and what the tests check:
//
// - Independent random points: no difference. Both mappings give exact normal variates.
// - Sobol points mapped from the square to the disc without rejection: the modified mapping has the
//   smaller error for the smooth signals here, and its lead grows with the number of points.
// - Sobol points with rejection, taking the next point of the sequence each time: it depends on the
//   signal. Rejection cuts the square along the rim of the disc, and the cut points contribute an error
//   in proportion to f(rim) − E[f]. The classical mapping sends the rim to the mode, and the modified
//   one sends it to infinity. So the modified mapping wins for a signal that is concentrated at the
//   mode and vanishes in the tail, and the classical one wins for a signal that grows in the tail.
// - Blue noise between pixels: OpenQMC's blue noise sampler leaves the error within a pixel as it is, but
//   makes neighbouring pixels err in opposite directions, so that a blur removes more of it. The modified
//   mapping keeps more of that for a signal at the mode.
//
// Every point set is a fixed function of its indices, so the results do not vary between runs.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <vector>

#include <oqmc/sobol.h>
#include <oqmc/sobolbn.h>

#include <mmj/numerics/sampling/normal_distribution.hpp>

using namespace mmj::numerics::sampling;

namespace {

using Pair = std::array<std::uint32_t, 2>;

enum class Points { Random, Sobol };
enum class ToDisc { Concentric, Rejection };

// Point `index` of the sequence of pixel (x, y).
Pair draw(Points points, int x, int y, int index)
{
    static_assert(oqmc::SobolSampler::cacheSize == 0);  // so no cache is needed
    const auto domain = oqmc::SobolSampler(x, y, 0, index, nullptr).newDomain(0);
    std::uint32_t v[2];
    if (points == Points::Random)
        domain.drawRnd<2>(v);
    else
        domain.drawSample<2>(v);
    return {v[0], v[1]};
}

// Shirley and Chiu's concentric map from the square to the disc. It keeps areas, and keeps
// neighbouring points together. The centre is moved by one step, since the classical mapping sends it to infinity.
DiscSampler::Point concentric(Pair v)
{
    constexpr double quarter_pi = std::numbers::pi / 4;
    const double a = double(v[0]) * 0x1p-31 - 1.0, b = double(v[1]) * 0x1p-31 - 1.0;
    if (a == 0 && b == 0)
        return {1, 0, 1};
    const bool wide = std::abs(a) > std::abs(b);
    const double r = wide ? a : b;
    const double phi = wide ? quarter_pi * (b / a) : 2 * quarter_pi - quarter_pi * (a / b);
    // Just inside the rim, so that rounding cannot put a point on it.
    const double scale = r * (0x1p31 - 2);
    const auto x = std::int64_t(scale * std::cos(phi)), y = std::int64_t(scale * std::sin(phi));
    if (x == 0 && y == 0)
        return {1, 0, 1};
    return {std::int32_t(x), std::int32_t(y), std::uint64_t(x * x + y * y)};
}

struct Errors
{
    double classical = 0, modified = 0;  // RMS
    double ratio() const { return classical / modified; }  // above 1: the modified mapping is better
};

// The RMS errors after 2^first, 2^(first + 1), ... 2^last points, over side x side pixels, each with its own
// randomisation. signal(x, y) returns the integrand for a pixel, and exact(x, y) its expected value.
template <class Signal, class Exact>
std::vector<Errors> measure(Points points, ToDisc to_disc, int side, int first, int last, Signal signal, Exact exact)
{
    std::vector<Errors> errors(std::size_t(last - first + 1));
    for (int py = 0; py < side; ++py)
        for (int px = 0; px < side; ++px)
        {
            const auto f = signal(px, py);
            const double truth = exact(px, py);
            double classical = 0, modified = 0;
            int index = 0;
            auto next = [&] { return draw(points, px, py, index++); };
            for (int n = 1; n <= (1 << last); ++n)
            {
                DiscSampler::Point p;
                do
                    p = to_disc == ToDisc::Concentric ? concentric(next()) : DiscSampler::sample(next);
                while (p.r2 == 0);
                const NormalVariates c = NormalDistributionSampler<PolarMapping::Classical>::transform(p);
                const NormalVariates m = NormalDistributionSampler<PolarMapping::Modified>::transform(p);
                classical += f(double(c.x), double(c.y));
                modified += f(double(m.x), double(m.y));
                for (int k = first; k <= last; ++k)
                    if (n == (1 << k))
                    {
                        Errors& e = errors[std::size_t(k - first)];
                        e.classical += (classical / n - truth) * (classical / n - truth);
                        e.modified += (modified / n - truth) * (modified / n - truth);
                    }
            }
        }
    for (Errors& e : errors)
    {
        e.classical = std::sqrt(e.classical / (side * side));
        e.modified = std::sqrt(e.modified / (side * side));
    }
    return errors;
}

struct Signal
{
    const char* name;
    double (*f)(double, double);
    double exact;
};

const Signal kLinear{"x", [](double x, double) { return x; }, 0.0};
const Signal kSquare{"x^2", [](double x, double) { return x * x; }, 1.0};
const Signal kWave{"cos(x)", [](double x, double) { return std::cos(x); }, std::exp(-0.5)};
const Signal kSpot{"exp(-2 r^2)", [](double x, double y) { return std::exp(-2 * (x * x + y * y)); }, 0.2};

constexpr int kSide = 16, kFirst = 6, kLast = 12;  // 256 randomisations, 64 to 4096 points

std::vector<Errors> measure(Points points, ToDisc to_disc, const Signal& s, int first = kFirst, int last = kLast)
{
    const auto errors = measure(points, to_disc, kSide, first, last, [&](int, int) { return s.f; }, [&](int, int) { return s.exact; });
    for (std::size_t i = 0; i < errors.size(); ++i)
        std::printf("%-12s %6d points: RMS error %.3e classical, %.3e modified, ratio %.2f\n", s.name, 1 << (first + int(i)),
                    errors[i].classical, errors[i].modified, errors[i].ratio());
    return errors;
}

} // namespace

TEST(NormalConvergence, RandomPointsShowNoDifference)
{
    for (const Signal& s : {kLinear, kSquare, kWave, kSpot})
        for (const Errors& e : measure(Points::Random, ToDisc::Concentric, s))
        {
            EXPECT_GT(e.ratio(), 0.75) << s.name;
            EXPECT_LT(e.ratio(), 1.33) << s.name;
        }
}

TEST(NormalConvergence, ModifiedIsBetterWithoutRejection)
{
    for (const Signal& s : {kLinear, kSquare, kWave})
        EXPECT_GT(measure(Points::Sobol, ToDisc::Concentric, s).back().ratio(), 2.0) << s.name;
    EXPECT_GT(measure(Points::Sobol, ToDisc::Concentric, kSpot).back().ratio(), 1.2);
}

// Not only a smaller error, but a slightly faster fall. Each ratio is an estimate, with an error of several
// percent, so this compares the two ends of a long range: 16 and 16384 points.
TEST(NormalConvergence, ModifiedLeadGrowsWithoutRejection)
{
    for (const Signal& s : {kLinear, kSquare})
    {
        const auto e = measure(Points::Sobol, ToDisc::Concentric, s, 4, 14);
        EXPECT_GT(e.back().ratio(), 1.25 * e.front().ratio()) << s.name;
    }
}

TEST(NormalConvergence, RejectionMakesItDependOnTheSignal)
{
    // The spot vanishes in the tail: |f(rim) − E[f]| is 0.8 for the classical mapping, 0.2 for the modified.
    EXPECT_GT(measure(Points::Sobol, ToDisc::Rejection, kSpot).back().ratio(), 2.0);
    // x is 0 = E[f] at the mode, so the classical mapping has no error from the cut. In the tail it grows.
    EXPECT_LT(measure(Points::Sobol, ToDisc::Rejection, kLinear).back().ratio(), 0.5);
}

// The zone plate ½ + ½ cos(a r²), a standard test image: its frequency rises from 0 at one corner to the
// Nyquist limit along the edges. Each pixel is filtered by a Gaussian with σ = ½ pixel, which has a closed form.
TEST(NormalConvergence, ZonePlateImage)
{
    constexpr int side = 64, first = 4, last = 10;
    constexpr double a = std::numbers::pi / (2 * side), sigma = 0.5;
    const auto image = [](int px, int py) {
        return [cx = px + 0.5, cy = py + 0.5](double x, double y) {
            const double u = cx + sigma * x, v = cy + sigma * y;
            return 0.5 + 0.5 * std::cos(a * (u * u + v * v));
        };
    };
    const auto exact = [](int px, int py) {
        const double r2 = (px + 0.5) * (px + 0.5) + (py + 0.5) * (py + 0.5);
        const std::complex<double> c(1.0, -2 * a * sigma * sigma);
        return 0.5 + 0.5 * (std::exp(std::complex<double>(0.0, a * r2) / c) / c).real();
    };
    const auto errors = measure(Points::Sobol, ToDisc::Concentric, side, first, last, image, exact);
    for (std::size_t i = 0; i < errors.size(); ++i)
        std::printf("zone plate   %6d points: RMS error %.3e classical, %.3e modified, ratio %.2f\n", 1 << (first + int(i)),
                    errors[i].classical, errors[i].modified, errors[i].ratio());
    EXPECT_GT(errors.back().ratio(), 1.5);
    EXPECT_GT(errors.back().ratio(), 1.25 * errors.front().ratio());
}

// The same signal in every pixel, so that the errors of neighbouring pixels can cancel.
TEST(NormalConvergence, ModifiedKeepsBlueNoiseBetweenPixels)
{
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
                const DiscSampler::Point p = concentric({v[0], v[1]});
                const NormalVariates nc = NormalDistributionSampler<PolarMapping::Classical>::transform(p);
                const NormalVariates nm = NormalDistributionSampler<PolarMapping::Modified>::transform(p);
                c += kSpot.f(double(nc.x), double(nc.y));
                m += kSpot.f(double(nm.x), double(nm.y));
            }
            classical[std::size_t(y * side + x)] = c / points - kSpot.exact;
            modified[std::size_t(y * side + x)] = m / points - kSpot.exact;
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
