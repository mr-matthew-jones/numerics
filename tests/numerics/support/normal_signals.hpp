// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
//
// Test signals for normal samplers: functions f(x, y) whose expected value, for independent standard normal
// x and y, is known exactly. Each is named after how it looks as a picture. They cover the kinds in Genz's
// family of integration test functions: smooth, oscillating, peaked, creased and discontinuous.
//
// Used by tests/numerics/sampling/convergence_test.cpp and tools/convergence/normal_convergence.cpp.
//
// A signal along an axis favours a method that treats x and y separately, and one centred on the mode favours
// a method that treats radius and angle separately. So each signal says which it is, and the fair
// comparison is Favours::Neither. The rotated and off-centre signals there have a different angle for each
// randomisation, so that no single angle is lucky.
#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <numbers>

namespace normal_signals {

enum class Favours { Neither, Axis, Centre };

// What varies between randomisations.
struct View
{
    double cos = 1, sin = 0;  // the angle of the rotated signals
    double px = 0, py = 0;    // the pixel of the zone plate, at its centre

    double along(double x, double y) const { return cos * x + sin * y; }
};

// The view of randomisation i. Successive angles are a golden ratio of a turn apart, which spreads any
// number of them evenly. The pixels are every second one of a 64 x 64 image, in each direction.
inline View view(int i)
{
    const double turn = (i + 0.5) * (std::numbers::phi - 1);
    const double angle = 2 * std::numbers::pi * (turn - std::floor(turn));
    return {std::cos(angle), std::sin(angle), 2 * (i % 32) + 0.5, 2 * (i / 32 % 32) + 0.5};
}

struct Signal
{
    const char* name;
    const char* formula;  // t is the distance along the rotated axis, and r the distance from the mode
    Favours favours;
    bool smooth;
    double (*f)(double x, double y, const View&);
    double (*exact)(const View&);
};

inline double upper_tail(double x) { return 0.5 * std::erfc(x / std::numbers::sqrt2); }

// The zone plate ½ + ½ cos(a r²) is a standard test image, whose frequency rises from 0 at one corner to the
// Nyquist limit along the far edges. Each pixel is filtered by a Gaussian with σ = ½ pixel.
inline constexpr double kZoneRate = std::numbers::pi / 128, kZoneSigma = 0.5;

inline double zone_plate(double x, double y, const View& v)
{
    const double u = v.px + kZoneSigma * x, w = v.py + kZoneSigma * y;
    return 0.5 + 0.5 * std::cos(kZoneRate * (u * u + w * w));
}

inline double zone_plate_exact(const View& v)
{
    const std::complex<double> c(1.0, -2 * kZoneRate * kZoneSigma * kZoneSigma);
    return 0.5 + 0.5 * (std::exp(std::complex<double>(0.0, kZoneRate * (v.px * v.px + v.py * v.py)) / c) / c).real();
}

inline constexpr std::array kSignals{
    // Neither: a different angle or place for each randomisation.
    Signal{"Rotated gradient", "t", Favours::Neither, true,
           [](double x, double y, const View& v) { return v.along(x, y); }, [](const View&) { return 0.0; }},
    Signal{"Rotated wide stripes", "cos t", Favours::Neither, true,
           [](double x, double y, const View& v) { return std::cos(v.along(x, y)); },
           [](const View&) { return std::exp(-0.5); }},
    Signal{"Rotated stripes", "cos 2t", Favours::Neither, true,
           [](double x, double y, const View& v) { return std::cos(2 * v.along(x, y)); },
           [](const View&) { return std::exp(-2.0); }},
    Signal{"Rotated fine stripes", "cos 8t", Favours::Neither, true,
           [](double x, double y, const View& v) { return std::cos(8 * v.along(x, y)); },
           [](const View&) { return std::exp(-32.0); }},
    Signal{"Rotated crease", "|t|", Favours::Neither, false,
           [](double x, double y, const View& v) { return std::abs(v.along(x, y)); },
           [](const View&) { return std::sqrt(2 / std::numbers::pi); }},
    Signal{"Rotated edge", "1 if t > 0.3, else 0", Favours::Neither, false,
           [](double x, double y, const View& v) { return v.along(x, y) > 0.3 ? 1.0 : 0.0; },
           [](const View&) { return upper_tail(0.3); }},
    Signal{"Rotated tail event", "1 if t > 3, else 0", Favours::Neither, false,
           [](double x, double y, const View& v) { return v.along(x, y) > 3.0 ? 1.0 : 0.0; },
           [](const View&) { return upper_tail(3.0); }},
    Signal{"Off-centre spot", "exp(−2 d²), d from a point 1σ away", Favours::Neither, true,
           [](double x, double y, const View& v) {
               return std::exp(-2 * ((x - v.cos) * (x - v.cos) + (y - v.sin) * (y - v.sin))); },
           [](const View&) { return 0.2 * std::exp(-0.4); }},
    Signal{"Zone plate", "½ + ½ cos(π d² / 128), d in pixels, σ = ½ pixel", Favours::Neither, true, zone_plate, zone_plate_exact},

    // The axes.
    Signal{"Horizontal gradient", "x", Favours::Axis, true,
           [](double x, double, const View&) { return x; }, [](const View&) { return 0.0; }},
    Signal{"Horizontal parabola", "x²", Favours::Axis, true,
           [](double x, double, const View&) { return x * x; }, [](const View&) { return 1.0; }},
    Signal{"Vertical stripes", "cos 2x", Favours::Axis, true,
           [](double x, double, const View&) { return std::cos(2 * x); }, [](const View&) { return std::exp(-2.0); }},
    Signal{"Vertical edge", "1 if x > 0.3, else 0", Favours::Axis, false,
           [](double x, double, const View&) { return x > 0.3 ? 1.0 : 0.0; }, [](const View&) { return upper_tail(0.3); }},

    // The centre.
    Signal{"Centred spot", "exp(−2 r²)", Favours::Centre, true,
           [](double x, double y, const View&) { return std::exp(-2 * (x * x + y * y)); }, [](const View&) { return 0.2; }},
    Signal{"Centred disc", "1 if r < 1, else 0", Favours::Centre, false,
           [](double x, double y, const View&) { return x * x + y * y < 1.0 ? 1.0 : 0.0; },
           [](const View&) { return -std::expm1(-0.5); }},
    Signal{"Radial bowl", "r⁴", Favours::Centre, true,
           [](double x, double y, const View&) { const double r2 = x * x + y * y; return r2 * r2; },
           [](const View&) { return 8.0; }},
};

} // namespace normal_signals
