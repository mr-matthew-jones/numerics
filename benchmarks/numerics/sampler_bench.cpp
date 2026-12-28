// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// The samplers in mmj/numerics/sampling/, on Google Benchmark.
//
// Each benchmark fills an array of 1024 results on one thread, which stays in the L1 cache with its
// inputs, and reports the time per result (a point, a direction or a pair of normal variates):
//
//   sample     Draws a disc point from the generator below and maps it. This is the whole cost: about
//              1.27 candidate pairs, the rejection test and the mapping.
//   transform  The mapping alone, on disc points drawn beforehand.
//   batch      The same as sample, with one call for the whole array. Only the normal pairs have it.
//
// The mapping is timed in three versions, standard, accurate and reference; accurate is the library's.
// See support/sampler_versions.hpp.
//
// Two more put those in context. `generator` is one call of the generator, one pair. DiscSampler has
// no mapping, so its `sample` is the cost of the generator and the rejection together, which every
// other sampler shares.
//
// The generator runs live, instead of replaying stored pairs, because a branch predictor can learn
// the accept/reject pattern of a short array that is read again and again, which would hide the
// cost of the mispredictions.
//
// std::normal_distribution<float> is the baseline for the normal samplers. It is timed for two
// variates, to match a NormalVariates, and takes the same 32-bit values from the same generator.
//
// Metric names: sampling.<sampler>.<standard|accurate|reference>.<sample|transform|batch>.small, where
// <sampler> is a class name or NormalDistributionSampler.<mapping>; and sampling.<name>.sample.small for
// generator, DiscSampler and std_normal_distribution.
//
// The same source also builds sampler_bench_<platform> for each platform in cmake/platforms.cmake, such as
// avx2_fast. Their metric names end in the platform instead of small. sampler_bench itself is x86_64.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "gbench.hpp"
#include <mmj/numerics/sampling/directions.hpp>
#include <mmj/numerics/sampling/disc.hpp>
#include <mmj/numerics/sampling/normal_distribution.hpp>
#include "numerics/support/sampler_versions.hpp"

#ifdef MMJ_BENCH_PLATFORM
#define MMJ_BENCH_SIZE MMJ_BENCH_PLATFORM
#else
#define MMJ_BENCH_SIZE "small"
#endif

namespace sampling = mmj::numerics::sampling;
using mmj_bench::state;

namespace {

constexpr std::size_t count = 1024;

// SplitMix64, one 64-bit output split into a pair. Small and fast, so that the samplers dominate.
struct SplitMix {
    std::uint64_t state;

    std::array<std::uint32_t, 2> operator()() {
        std::uint64_t z = (state += 0x9e37'79b9'7f4a'7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
        z ^= z >> 31;
        return {static_cast<std::uint32_t>(z), static_cast<std::uint32_t>(z >> 32)};
    }
};

// The same values one at a time, as the standard library's distributions take them.
struct SplitMixBits {
    using result_type = std::uint32_t;
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }

    SplitMix pairs;
    std::array<std::uint32_t, 2> pair{};
    bool second = false;

    result_type operator()() {
        if (!second) {
            pair = pairs();
        }
        second = !second;
        return pair[second ? 0 : 1];
    }
};

// Times f(i) for each i in [0, count), storing the results.
template <class F>
void fill(state& s, F f) {
    std::vector<decltype(f(std::size_t{0}))> out(count);
    for (auto _ : s) {
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = f(i);
        }
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    mmj_bench::per_op_each(s, double(count));
}

// One version of a mapping, as a class with transform(p).
template <class Version>
void add_version(const std::string& name) {
    using sampling::DiscSampler;
    mmj_bench::reg(name + ".sample." MMJ_BENCH_SIZE, [](state& s) {
        fill(s, [next = SplitMix{1}](std::size_t) mutable {
            return Version::transform(DiscSampler::sample(next));
        });
    });
    mmj_bench::reg(name + ".transform." MMJ_BENCH_SIZE, [](state& s) {
        SplitMix next{2};
        std::vector<DiscSampler::Point> points(count);
        for (auto& p : points) {
            p = DiscSampler::sample(next);
        }
        fill(s, [in = points.data()](std::size_t i) { return Version::transform(in[i]); });
    });
}

template <class Standard, class Accurate, class Reference>
void add_sampler(const std::string& name) {
    add_version<Standard>("sampling." + name + ".standard");
    add_version<Accurate>("sampling." + name + ".accurate");
    add_version<Reference>("sampling." + name + ".reference");
}

// The library's own batch form: Sampler::sample(out, next).
template <class Sampler>
void add_batch(const std::string& name) {
    mmj_bench::reg(name + ".batch." MMJ_BENCH_SIZE, [](state& s) {
        std::vector<sampling::NormalVariates> out(count);
        SplitMix next{1};
        for (auto _ : s) {
            Sampler::sample(out, next);
            benchmark::DoNotOptimize(out.data());
            benchmark::ClobberMemory();
        }
        mmj_bench::per_op_each(s, double(count));
    });
}

template <sampling::NormalMethod Mapping>
void add_normal(const std::string& mapping) {
    add_sampler<sampler_versions::NormalStandard<Mapping>,
                sampling::NormalDistributionSampler<Mapping, float>,
                sampling::NormalDistributionSampler<Mapping, double>>("NormalDistributionSampler." +
                                                                      mapping);
    add_batch<sampling::NormalDistributionSampler<Mapping, float>>(
        "sampling.NormalDistributionSampler." + mapping + ".accurate");
    add_batch<sampling::NormalDistributionSampler<Mapping, double>>(
        "sampling.NormalDistributionSampler." + mapping + ".reference");
}

// The other normal methods. They have no rejection, and the textbook version of each is not of interest here,
// so only the library's own sample and batch are timed.
template <sampling::NormalMethod Method, class Real>
void add_method_version(const std::string& name) {
    using Sampler = sampling::NormalDistributionSampler<Method, Real>;
    mmj_bench::reg(name + ".sample." MMJ_BENCH_SIZE, [](state& s) {
        fill(s, [next = SplitMix{1}](std::size_t) mutable { return Sampler::sample(next); });
    });
    add_batch<Sampler>(name);
}

template <sampling::NormalMethod Method>
void add_method(const std::string& method) {
    add_method_version<Method, float>("sampling.NormalDistributionSampler." + method + ".accurate");
    add_method_version<Method, double>("sampling.NormalDistributionSampler." + method + ".reference");
}

}  // namespace

int main(int argc, char** argv) {
    namespace versions = sampler_versions;

#ifdef MMJ_BENCH_PLATFORM
    if (!MMJ_BENCH_PLATFORM_SUPPORTED) {
        std::fputs("this processor cannot run " MMJ_BENCH_PLATFORM "\n", stderr);
        return 77;  // run_benchmarks.py keeps the earlier results
    }
#endif

    mmj_bench::reg("sampling.generator.sample." MMJ_BENCH_SIZE, [](state& s) {
        fill(s, [next = SplitMix{1}](std::size_t) mutable { return next(); });
    });
    mmj_bench::reg("sampling.DiscSampler.sample." MMJ_BENCH_SIZE, [](state& s) {
        fill(s, [next = SplitMix{1}](std::size_t) mutable {
            return sampling::DiscSampler::sample(next);
        });
    });
    add_sampler<versions::CosineHemisphere<float>, sampling::CosineHemisphereSampler,
                versions::CosineHemisphere<double>>("CosineHemisphereSampler");
    add_sampler<versions::UniformHemisphere<float>, sampling::UniformHemisphereSampler,
                versions::UniformHemisphere<double>>("UniformHemisphereSampler");
    add_sampler<versions::UniformSphere<float>, sampling::UniformSphereSampler,
                versions::UniformSphere<double>>("UniformSphereSampler");
    add_normal<sampling::NormalMethod::PolarClassical>("Classical");
    add_normal<sampling::NormalMethod::PolarModified>("Modified");
    add_method<sampling::NormalMethod::InverseCdf>("InverseCdf");
    add_method<sampling::NormalMethod::ConcentricModified>("ConcentricModified");
    add_method<sampling::NormalMethod::ConcentricClassical>("ConcentricClassical");
    mmj_bench::reg("sampling.std_normal_distribution.sample." MMJ_BENCH_SIZE, [](state& s) {
        fill(s, [bits = SplitMixBits{{1}}, normal = std::normal_distribution<float>{}](
                    std::size_t) mutable {
            const float x = normal(bits);
            const float y = normal(bits);
            return sampling::NormalVariates{x, y};
        });
    });

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
        return 1;
    }
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
