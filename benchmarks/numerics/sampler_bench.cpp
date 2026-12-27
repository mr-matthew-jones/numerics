// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// The samplers in mmj/numerics/sampling/, on Google Benchmark.
//
// Each benchmark fills an array of 1024 results on one thread, which stays in the L1 cache with its
// inputs, and reports the time per result (a point, a direction or a pair of normal variates):
//
//   sample     Sampler::sample(next), with the generator below. This is the whole cost: about 1.27
//              candidate pairs, the rejection test and the mapping.
//   transform  Sampler::transform(p) alone, on disc points drawn beforehand.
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
// Metric names: sampling.<sampler>.<sample|transform>.small, where <sampler> is a class name,
// NormalDistributionSampler.<mapping>.<real>, generator or std_normal_distribution.
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "gbench.hpp"
#include <mmj/numerics/sampling/directions.hpp>
#include <mmj/numerics/sampling/disc.hpp>
#include <mmj/numerics/sampling/normal_distribution.hpp>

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

template <class Sampler>
void add_sample(const std::string& name) {
    mmj_bench::reg("sampling." + name + ".sample.small", [](state& s) {
        fill(s, [next = SplitMix{1}](std::size_t) mutable { return Sampler::sample(next); });
    });
}

template <class Sampler>
void add_sampler(const std::string& name) {
    add_sample<Sampler>(name);
    mmj_bench::reg("sampling." + name + ".transform.small", [](state& s) {
        SplitMix next{2};
        std::vector<sampling::DiscSampler::Point> points(count);
        for (auto& p : points) {
            p = sampling::DiscSampler::sample(next);
        }
        fill(s, [in = points.data()](std::size_t i) { return Sampler::transform(in[i]); });
    });
}

}  // namespace

int main(int argc, char** argv) {
    using sampling::NormalDistributionSampler;
    using sampling::PolarMapping;

    mmj_bench::reg("sampling.generator.sample.small", [](state& s) {
        fill(s, [next = SplitMix{1}](std::size_t) mutable { return next(); });
    });
    add_sample<sampling::DiscSampler>("DiscSampler");
    add_sampler<sampling::CosineHemisphereSampler>("CosineHemisphereSampler");
    add_sampler<sampling::UniformHemisphereSampler>("UniformHemisphereSampler");
    add_sampler<sampling::UniformSphereSampler>("UniformSphereSampler");
    add_sampler<NormalDistributionSampler<PolarMapping::Classical, double>>(
        "NormalDistributionSampler.Classical.double");
    add_sampler<NormalDistributionSampler<PolarMapping::Classical, float>>(
        "NormalDistributionSampler.Classical.float");
    add_sampler<NormalDistributionSampler<PolarMapping::Modified, double>>(
        "NormalDistributionSampler.Modified.double");
    add_sampler<NormalDistributionSampler<PolarMapping::Modified, float>>(
        "NormalDistributionSampler.Modified.float");
    mmj_bench::reg("sampling.std_normal_distribution.sample.small", [](state& s) {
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
