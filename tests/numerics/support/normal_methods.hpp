// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
//
// Every way of making normal pairs that the convergence test and tools/convergence/ compare, and the
// points of OpenQMC (https://github.com/AcademySoftwareFoundation/openqmc) that they are fed.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>

#include <oqmc/sobol.h>

#include <mmj/numerics/sampling/normal_distribution.hpp>

namespace normal_methods {

using mmj::numerics::sampling::NormalDistributionSampler;
using mmj::numerics::sampling::NormalMethod;
using mmj::numerics::sampling::NormalVariates;
using Pair = std::array<std::uint32_t, 2>;

template <NormalMethod Method, class Real = float>
struct Library
{
    template <class Next>
    static NormalVariates sample(Next&& next) { return NormalDistributionSampler<Method, Real>::sample(next); }
};

// The Box–Muller method, for reference. It is not in the library: it costs a sine and a cosine as the concentric
// map does, and is only better for signals of the radius alone.
struct BoxMuller
{
    template <class Next>
    static NormalVariates sample(Next&& next)
    {
        const Pair v = next();
        const float r = std::sqrt(-2.0f * std::log((static_cast<float>(v[0]) + 0.5f) * 0x1p-32f));
        const float angle = 2.0f * std::numbers::pi_v<float> * 0x1p-32f * static_cast<float>(static_cast<std::int32_t>(v[1]));
        return {r * std::cos(angle), r * std::sin(angle)};
    }
};

// Calls visit(name, Sampler{}) for each method.
template <class Visit>
void for_each_method(Visit visit)
{
    visit("InverseCdf", Library<NormalMethod::InverseCdf>{});
    visit("ConcentricModified", Library<NormalMethod::ConcentricModified>{});
    visit("ConcentricClassical", Library<NormalMethod::ConcentricClassical>{});
    visit("PolarModified", Library<NormalMethod::PolarModified>{});
    visit("PolarClassical", Library<NormalMethod::PolarClassical>{});
    visit("BoxMuller", BoxMuller{});
}

enum class Points { Random, Sobol };

// One 2D sequence for each randomisation. Every call gives the next point. Each point is a fixed function
// of the randomisation and its index, so results do not vary between runs.
struct Sequence
{
    Points points;
    int randomisation;
    int index = 0;

    Pair operator()()
    {
        static_assert(oqmc::SobolSampler::cacheSize == 0);  // so no cache is needed
        const auto domain = oqmc::SobolSampler(randomisation & 255, randomisation >> 8, 0, index++, nullptr).newDomain(0);
        std::uint32_t v[2];
        if (points == Points::Random)
            domain.drawRnd<2>(v);
        else
            domain.drawSample<2>(v);
        return {v[0], v[1]};
    }
};

} // namespace normal_methods
