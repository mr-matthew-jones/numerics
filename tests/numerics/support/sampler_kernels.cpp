// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// Compiled once for each platform, with MMJ_PLATFORM set to its name. See sampler_kernels.hpp.
#include "sampler_kernels.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <iterator>
#include <limits>
#include <random>
#include <span>
#include <type_traits>

#define MMJ_JOIN2(a, b) a##b
#define MMJ_JOIN(a, b) MMJ_JOIN2(a, b)

// Different namespaces in each platform, for the reason given in platform_kernels.cpp.
#define mmj MMJ_JOIN(mmj_, MMJ_PLATFORM)
#define sampler_versions MMJ_JOIN(sampler_versions_, MMJ_PLATFORM)

#include <mmj/numerics/sampling/disc.hpp>
#include <mmj/numerics/sampling/exponential.hpp>
#include <mmj/numerics/sampling/gumbel.hpp>
#include <mmj/numerics/sampling/lognormal.hpp>
#include <mmj/numerics/sampling/normal.hpp>
#include <mmj/numerics/sampling/sphere.hpp>
#include <mmj/numerics/sampling/weibull.hpp>
#include "numerics/support/sampler_versions.hpp"   // in benchmarks/

namespace {

using namespace mmj::numerics::sampling;
namespace versions = sampler_versions;

// Returns the two values of each given pair in turn.
struct Replay {
    const SamplePair* next;
    bool second = false;

    std::uint32_t operator()()
    {
        second = !second;
        return second ? next->a : next++->b;
    }
};

// The same values one at a time, as the standard library's distributions take them.
struct ReplayBits {
    using result_type = std::uint32_t;
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }

    SamplePair pair;
    unsigned draws = 0;

    result_type operator()()
    {
        // The library's float arithmetic can round a point near the rim to outside the disc, and then it asks for
        // another. It gets the centre of a quadrant, and the caller drops the result.
        const unsigned i = draws++;
        return i == 0 ? pair.a : i == 1 ? pair.b : 0xa000'0000u;
    }
};

template <class T>
T* results(float* out)
{
    static_assert(sizeof(T) % sizeof(float) == 0);
    return reinterpret_cast<T*>(out);
}

// The whole sample: the disc point and the mapping, one at a time.
template <class Version>
void sample_disc(const SamplePair* pairs, std::size_t n, float* out)
{
    Replay next{pairs};
    auto* r = results<decltype(Version::transform({}))>(out);
    for (std::size_t i = 0; i < n; ++i)
        r[i] = Version::transform(DiscSampler::sample(next));
}

// The mapping alone, in a loop.
template <class Version>
void transform_disc(const SamplePair* pairs, std::size_t n, float* out)
{
    constexpr std::size_t block = 1024;
    DiscSampler::Point points[block];
    Replay next{pairs};
    auto* r = results<decltype(Version::transform({}))>(out);
    for (std::size_t first = 0; first < n; first += block)
    {
        const std::size_t size = std::min(block, n - first);
        for (std::size_t i = 0; i < size; ++i)
            points[i] = DiscSampler::sample(next);
        for (std::size_t i = 0; i < size; ++i)
            r[first + i] = Version::transform(points[i]);
    }
}

template <class Sampler>
void sample_each(const SamplePair* pairs, std::size_t n, float* out)
{
    Replay next{pairs};
    auto* r = results<NormalVariates>(out);
    for (std::size_t i = 0; i < n; ++i)
        r[i] = Sampler::canonical(next);
}

template <class Sampler>
void sample_batch(const SamplePair* pairs, std::size_t n, float* out)
{
    Sampler{}.sample(std::span(results<NormalVariates>(out), n), Replay{pairs});
}

// A sampler that gives one variate for each value, so two for each pair.
template <class Sampler>
void single_each(const SamplePair* pairs, std::size_t n, float* out)
{
    Replay next{pairs};
    for (std::size_t i = 0; i < 2 * n; ++i)
        out[i] = Sampler::canonical(next);
}

template <class Sampler>
void single_batch(const SamplePair* pairs, std::size_t n, float* out)
{
    Sampler{}.sample(std::span(out, 2 * n), Replay{pairs});
}

// A sampler that gives a 3D point for each three values, so the pairs run together. Up to two values are left over at
// the end, and their results are discarded: see std_normal() below.
template <class Sampler>
void triple_each(const SamplePair* pairs, std::size_t n, float* out)
{
    const std::size_t points = 2 * n / 3;
    Replay next{pairs};
    auto* r = results<NormalVariates3D>(out);
    for (std::size_t i = 0; i < points; ++i)
        r[i] = Sampler::canonical(next);
    std::fill(out + 3 * points, out + 2 * n, 1e30f);
}

template <class Sampler>
void triple_batch(const SamplePair* pairs, std::size_t n, float* out)
{
    const std::size_t points = 2 * n / 3;
    Sampler{}.sample(std::span(results<NormalVariates3D>(out), points), Replay{pairs});
    std::fill(out + 3 * points, out + 2 * n, 1e30f);
}

#ifdef __GLIBCXX__
// The library's normal or lognormal distribution, which makes two variates from each point.
template <class Distribution>
void std_normal(const SamplePair* pairs, std::size_t n, float* out)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        ReplayBits bits{pairs[i]};
        Distribution normal;
        out[2 * i] = normal(bits);
        out[2 * i + 1] = normal(bits);
        if (bits.draws != 2)   // discarded: a mark that the test skips, which no result can be
            out[2 * i] = out[2 * i + 1] = 1e30f;
    }
}
#endif

#ifdef __GLIBCXX__
// One value each. The few inputs that the library rejects are discarded, as above.
template <class Distribution>
void std_each(const SamplePair* pairs, std::size_t n, float* out, Distribution distribution)
{
    for (std::size_t i = 0; i < 2 * n; ++i)
    {
        const std::uint32_t x = i % 2 == 0 ? pairs[i / 2].a : pairs[i / 2].b;
        ReplayBits bits{{x, x}};
        out[i] = distribution(bits);
        if (bits.draws != 1)
            out[i] = 1e30f;
    }
}

void std_exponential_each(const SamplePair* pairs, std::size_t n, float* out)
{
    std_each(pairs, n, out, std::exponential_distribution<float>{});
}

void std_gumbel_each(const SamplePair* pairs, std::size_t n, float* out)
{
    std_each(pairs, n, out, std::extreme_value_distribution<float>{});
}

void std_weibull_each(const SamplePair* pairs, std::size_t n, float* out)
{
    std_each(pairs, n, out, std::weibull_distribution<float>{versions::weibull_shape});
}
#endif

#define MMJ_DISC(name, version, result, V)                                                                  \
    SamplerKernel{name "." version ".sample", SamplerResult::result, sample_disc<V>},                       \
        SamplerKernel{name "." version ".transform", SamplerResult::result, transform_disc<V>}

#define MMJ_DIRECTION(D)                                                                                    \
    MMJ_DISC(#D "Sampler", "standard", D, versions::D<float>), MMJ_DISC(#D "Sampler", "accurate", D, D##Sampler), \
        MMJ_DISC(#D "Sampler", "reference", D, versions::D<double>)

template <NormalMethod Method, class Real>
using Normal = NormalSampler2D<Method, Real>;

#define MMJ_NORMAL(name, M)                                                                                 \
    SamplerKernel{"NormalSampler2D." name ".accurate.sample", SamplerResult::M,                   \
                  sample_each<Normal<NormalMethod::M, float>>},                                             \
        SamplerKernel{"NormalSampler2D." name ".accurate.batch", SamplerResult::M,                \
                      sample_batch<Normal<NormalMethod::M, float>>},                                        \
        SamplerKernel{"NormalSampler2D." name ".reference.sample", SamplerResult::M,              \
                      sample_each<Normal<NormalMethod::M, double>>},                                        \
        SamplerKernel{"NormalSampler2D." name ".reference.batch", SamplerResult::M,               \
                      sample_batch<Normal<NormalMethod::M, double>>}

#define MMJ_POLAR(name, M)                                                                                  \
    MMJ_DISC("NormalSampler2D." name, "standard", M, versions::NormalStandard<NormalMethod::M>),  \
        SamplerKernel{"NormalSampler2D." name ".accurate.transform", SamplerResult::M,            \
                      transform_disc<Normal<NormalMethod::M, float>>},                                      \
        SamplerKernel{"NormalSampler2D." name ".reference.transform", SamplerResult::M,           \
                      transform_disc<Normal<NormalMethod::M, double>>},                                     \
        MMJ_NORMAL(name, M)

constexpr SamplerKernel kernels[] = {
    MMJ_DIRECTION(CosineHemisphere),
    MMJ_DIRECTION(UniformHemisphere),
    MMJ_DIRECTION(UniformSphere),
    SamplerKernel{"NormalSampler.accurate.sample", SamplerResult::InverseCDF, single_each<NormalSampler<float>>},
    SamplerKernel{"NormalSampler.accurate.batch", SamplerResult::InverseCDF, single_batch<NormalSampler<float>>},
    SamplerKernel{"NormalSampler.reference.sample", SamplerResult::InverseCDF, single_each<NormalSampler<double>>},
    SamplerKernel{"NormalSampler.reference.batch", SamplerResult::InverseCDF, single_batch<NormalSampler<double>>},
    SamplerKernel{"NormalSampler3D.accurate.sample", SamplerResult::InverseCDF, triple_each<NormalSampler3D<float>>},
    SamplerKernel{"NormalSampler3D.accurate.batch", SamplerResult::InverseCDF, triple_batch<NormalSampler3D<float>>},
    SamplerKernel{"NormalSampler3D.reference.sample", SamplerResult::InverseCDF, triple_each<NormalSampler3D<double>>},
    SamplerKernel{"NormalSampler3D.reference.batch", SamplerResult::InverseCDF, triple_batch<NormalSampler3D<double>>},
    SamplerKernel{"ExponentialSampler.standard.sample", SamplerResult::Exponential, single_each<versions::ExponentialStandard>},
    SamplerKernel{"ExponentialSampler.accurate.sample", SamplerResult::Exponential, single_each<ExponentialSampler>},
    SamplerKernel{"ExponentialSampler.accurate.batch", SamplerResult::Exponential, single_batch<ExponentialSampler>},
    SamplerKernel{"ExponentialSampler.reference.sample", SamplerResult::Exponential, single_each<versions::ExponentialReference>},
    SamplerKernel{"LognormalSampler.standard.sample", SamplerResult::Lognormal, single_each<versions::LognormalStandard>},
    SamplerKernel{"LognormalSampler.accurate.sample", SamplerResult::Lognormal, single_each<LognormalSampler<float>>},
    SamplerKernel{"LognormalSampler.accurate.batch", SamplerResult::Lognormal, single_batch<LognormalSampler<float>>},
    SamplerKernel{"LognormalSampler.reference.sample", SamplerResult::Lognormal, single_each<LognormalSampler<double>>},
    SamplerKernel{"LognormalSampler.reference.batch", SamplerResult::Lognormal, single_batch<LognormalSampler<double>>},
    SamplerKernel{"WeibullSampler.standard.sample", SamplerResult::Weibull, single_each<versions::WeibullStandard>},
    SamplerKernel{"WeibullSampler.accurate.sample", SamplerResult::Weibull, single_each<versions::Weibull<float>>},
    SamplerKernel{"WeibullSampler.accurate.batch", SamplerResult::Weibull, single_batch<versions::Weibull<float>>},
    SamplerKernel{"WeibullSampler.reference.sample", SamplerResult::Weibull, single_each<versions::Weibull<double>>},
    SamplerKernel{"WeibullSampler.reference.batch", SamplerResult::Weibull, single_batch<versions::Weibull<double>>},
    SamplerKernel{"GumbelSampler.standard.sample", SamplerResult::Gumbel, single_each<versions::GumbelStandard>},
    SamplerKernel{"GumbelSampler.accurate.sample", SamplerResult::Gumbel, single_each<GumbelSampler>},
    SamplerKernel{"GumbelSampler.accurate.batch", SamplerResult::Gumbel, single_batch<GumbelSampler>},
    SamplerKernel{"GumbelSampler.reference.sample", SamplerResult::Gumbel, single_each<versions::GumbelReference>},
    MMJ_POLAR("Classical", PolarClassical),
    MMJ_POLAR("Modified", PolarModified),
    MMJ_NORMAL("InverseCDF", InverseCDF),
    MMJ_NORMAL("ConcentricModified", ConcentricModified),
    MMJ_NORMAL("ConcentricClassical", ConcentricClassical),
#ifdef __GLIBCXX__
    SamplerKernel{"std_normal_distribution.sample", SamplerResult::StdNormal, std_normal<std::normal_distribution<float>>},
    SamplerKernel{"std_lognormal_distribution.single", SamplerResult::StdLognormal, std_normal<std::lognormal_distribution<float>>},
    SamplerKernel{"std_exponential_distribution.single", SamplerResult::Exponential, std_exponential_each},
    SamplerKernel{"std_weibull_distribution.single", SamplerResult::Weibull, std_weibull_each},
    SamplerKernel{"std_extreme_value_distribution.single", SamplerResult::StdGumbel, std_gumbel_each},
#endif
};

} // namespace

SamplerKernels MMJ_JOIN(sampler_kernels_, MMJ_PLATFORM)()
{
    return {std::begin(kernels), std::end(kernels)};
}
