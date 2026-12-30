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
#include <vector>

#include <oqmc/lattice.h>
#include <oqmc/latticebn.h>
#include <oqmc/pmj.h>
#include <oqmc/pmjbn.h>
#include <oqmc/sobol.h>
#include <oqmc/sobolbn.h>

#include <mmj/numerics/sampling/normal.hpp>

namespace normal_methods {

using mmj::numerics::sampling::NormalPairSampler;
using mmj::numerics::sampling::NormalMethod;
using mmj::numerics::sampling::NormalVariates;
using Pair = std::array<std::uint32_t, 2>;

template <NormalMethod Method, class Real = float>
struct Library
{
    template <class Next>
    static NormalVariates sample(Next&& next) { return NormalPairSampler<Method, Real>::canonical(next); }
};

// The Box–Muller method, for reference. It is not in the library: it costs a sine and a cosine as the concentric
// map does, and is only better for signals of the radius alone.
struct BoxMuller
{
    template <class Next>
    static NormalVariates sample(Next&& next)
    {
        const std::uint32_t a = next(), b = next();
        const float r = std::sqrt(-2.0f * std::log((static_cast<float>(a) + 0.5f) * 0x1p-32f));
        const float angle = 2.0f * std::numbers::pi_v<float> * 0x1p-32f * static_cast<float>(static_cast<std::int32_t>(b));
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

// One 2D sequence for each randomisation. Every two calls give the next point, x and then y. Each point is a fixed function
// of the randomisation and its index, so results do not vary between runs. The randomisations are the pixels of a
// 256-pixel-wide image, which is what OpenQMC's blue noise is arranged over.
template <class Sampler, bool Independent = false>
struct Sequence
{
    int x, y, index = 0;
    Pair point{};
    bool second = false;

    explicit Sequence(int randomisation) : Sequence(randomisation & 255, randomisation >> 8) {}
    Sequence(int x_, int y_) : x(x_), y(y_) { cache(); }

    std::uint32_t operator()()
    {
        second = !second;
        if (second)
            point = next_point();
        return point[second ? 0 : 1];
    }

private:
    Pair next_point()
    {
        const auto domain = Sampler(x, y, 0, index++, cache()).newDomain(0);
        std::uint32_t v[2];
        if constexpr (Independent)
            domain.template drawRnd<2>(v);
        else
            domain.template drawSample<2>(v);
        return {v[0], v[1]};
    }

    // The tables that some samplers need, filled in on first use.
    static const void* cache()
    {
        if constexpr (Sampler::cacheSize == 0)
            return nullptr;
        else
        {
            static const std::vector<std::uint32_t> table = [] {
                std::vector<std::uint32_t> t((Sampler::cacheSize + 3) / 4);
                Sampler::initialiseCache(t.data());
                return t;
            }();
            return table.data();
        }
    }
};

using Random = Sequence<oqmc::SobolSampler, true>;
using Sobol = Sequence<oqmc::SobolSampler>;
using Lattice = Sequence<oqmc::LatticeSampler>;
using Pmj = Sequence<oqmc::PmjSampler>;
using SobolBlueNoise = Sequence<oqmc::SobolBnSampler>;
using LatticeBlueNoise = Sequence<oqmc::LatticeBnSampler>;
using PmjBlueNoise = Sequence<oqmc::PmjBnSampler>;

// Names a sequence, so that for_each_sequence can pass it as a value.
template <class T>
struct SequenceType { using Type = T; };

// Calls visit(name, SequenceType<Sequence>{}) for each structured sequence.
template <class Visit>
void for_each_sequence(Visit visit)
{
    visit("Sobol", SequenceType<Sobol>{});
    visit("Lattice", SequenceType<Lattice>{});
    visit("Pmj", SequenceType<Pmj>{});
    visit("SobolBlueNoise", SequenceType<SobolBlueNoise>{});
    visit("LatticeBlueNoise", SequenceType<LatticeBlueNoise>{});
    visit("PmjBlueNoise", SequenceType<PmjBlueNoise>{});
}

} // namespace normal_methods
