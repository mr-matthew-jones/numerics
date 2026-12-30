// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// The standard and reference versions of the sampler mappings, to time next to the library's own.
//
// The words mean what they do in mmj/numerics/transform/:
//
//   standard   the textbook formula in float, from the squared radius u rounded to float. It loses
//              precision where 1 - u, 1 - 2u or 2 - u cancels. The normal pairs take the logarithm as
//              NormalPolarScaleClassical::standard and NormalPolarScaleModified::standard do.
//   accurate   the library's sampler. For the normal pairs, the one that works in float.
//   reference  the formula in double, rounded once to float at the end. For the normal pairs this is
//              the library's own sampler in double, which is its default.
//
// All of them map the same DiscSampler::Point, so they differ only in the mapping. The library has
// only the accurate versions and the normal pairs in double. The others are for comparison.
#pragma once

#include <cmath>
#include <cstdint>

#include <mmj/numerics/transform/exponential.hpp>
#include <mmj/numerics/transform/gumbel.hpp>
#include <mmj/numerics/transform/lognormal.hpp>
#include <mmj/numerics/sampling/disc.hpp>
#include <mmj/numerics/sampling/normal.hpp>
#include <mmj/numerics/sampling/sphere.hpp>
#include <mmj/numerics/sampling/weibull.hpp>

namespace sampler_versions {

using mmj::numerics::sampling::NormalSampler2D;
using mmj::numerics::sampling::NormalVariates;
using mmj::numerics::sampling::NormalMethod;
using mmj::numerics::sampling::UnitVector;
using Point = mmj::numerics::sampling::DiscSampler::Point;

// The point (x, y) and its squared radius u, each rounded once to Real. r2 is below 2^62, so the
// conversion can be from the signed type, which is one instruction on x86-64.
template <class Real>
struct Disc {
    Real x, y, u;

    explicit Disc(Point p)
        : x(static_cast<Real>(p.x) * Real(0x1p-31)),
          y(static_cast<Real>(p.y) * Real(0x1p-31)),
          u(static_cast<Real>(static_cast<std::int64_t>(p.r2)) * Real(0x1p-62)) {}
};

// The textbook formulas in Real: float gives the standard version and double the reference.

template <class Real>
struct CosineHemisphere {
    static UnitVector transform(Point p) {
        const Disc<Real> d(p);
        return {float(d.x), float(d.y), float(std::sqrt(1 - d.u))};
    }
};

template <class Real>
struct UniformHemisphere {
    static UnitVector transform(Point p) {
        const Disc<Real> d(p);
        const Real k = std::sqrt(2 - d.u);
        return {float(d.x * k), float(d.y * k), float(1 - d.u)};
    }
};

template <class Real>
struct UniformSphere {
    static UnitVector transform(Point p) {
        const Disc<Real> d(p);
        const Real k = 2 * std::sqrt(1 - d.u);
        return {float(d.x * k), float(d.y * k), float(1 - 2 * d.u)};
    }
};

template <NormalMethod Mapping>
struct NormalStandard {
    static NormalVariates transform(Point p) {
        const Disc<float> d(p);
        const float v = Mapping == NormalMethod::PolarClassical ? d.u : 1.0f - d.u;
        const float k = static_cast<float>(std::sqrt(-2.0 * std::log(v) / d.u));
        return {d.x * k, d.y * k};
    }
};

// The textbook formula and the one in double, each on one value from the generator, as ExponentialSampler applies its own.
struct ExponentialStandard {
    static float canonical(auto& next) { return mmj::numerics::transform::Exponential::standard(next()); }
};
struct ExponentialReference {
    static float canonical(auto& next) { return mmj::numerics::transform::Exponential::reference(next()); }
};
// A Weibull variate with a shape of 1 is an exponential one, so WeibullSampler is measured with a shape of 1.5.
inline constexpr float weibull_shape = 1.5f;
template <class Real>
struct Weibull {
    static constexpr mmj::numerics::sampling::WeibullSampler<Real> sampler{weibull_shape};
    static float canonical(auto& next) { return sampler(next); }
    static void sample(auto&& out, auto&& next) { sampler.sample(out, next); }
};
struct WeibullStandard {
    static float canonical(auto& next) {
        return std::pow(mmj::numerics::transform::Exponential::standard(next()), 1.0f / weibull_shape);
    }
};
struct GumbelStandard {
    static float canonical(auto& next) { return mmj::numerics::transform::Gumbel::standard(next()); }
};
struct GumbelReference {
    static float canonical(auto& next) { return mmj::numerics::transform::Gumbel::reference(next()); }
};
struct LognormalStandard {
    static float canonical(auto& next) { return mmj::numerics::transform::Lognormal::standard(next()); }
};

}  // namespace sampler_versions
