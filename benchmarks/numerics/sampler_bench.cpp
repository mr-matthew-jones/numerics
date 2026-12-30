// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// The samplers in mmj/numerics/sampling/, on Google Benchmark.
//
// Each benchmark fills an array of 1024 results on one thread, which stays in the L1 cache with its
// inputs, and reports the time per result (a point, a direction, a variate, or two or three of them):
//
//   sample     Draws a disc point from the generator below and maps it. This is the whole cost: about
//              1.27 candidate points, the rejection test and the mapping.
//   transform  The mapping alone, on disc points drawn beforehand.
//   batch      The same as sample, with one call for the whole array. The directions do not have it.
//
// The mapping is timed in three versions, standard, accurate and reference; accurate is the library's.
// See support/sampler_versions.hpp.
//
// Two more put those in context. `generator` is two calls of the generator, one point. DiscSampler has
// no mapping, so its `sample` is the cost of the generator and the rejection together, which every
// other sampler shares.
//
// The generator runs live, instead of replaying stored values, because a branch predictor can learn
// the accept/reject pattern of a short array that is read again and again, which would hide the
// cost of the mispredictions.
//
// std::normal_distribution<float> is the baseline for the normal samplers. Its `sample` is two
// variates, to match a NormalVariates, its `single` is one, to match NormalSampler, and its `triple` is three, to match
// a NormalVariates3D. It takes its 32-bit values from the same generator.
// std::exponential_distribution, lognormal_distribution, weibull_distribution and extreme_value_distribution are the same for
// their samplers. The Weibull ones have a shape of 1.5.
//
// Metric names: sampling.<sampler>.<standard|accurate|reference>.<sample|transform|batch>.small, where
// <sampler> is a class name, NormalSampler2D.<mapping>, or NormalSampler2D.Covariance or NormalSampler3D.Covariance for a sampler
// with a covariance (by InverseCDF in 2D); and sampling.<name>.sample.small for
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
#include <mmj/numerics/sampling/disc.hpp>
#include <mmj/numerics/sampling/exponential.hpp>
#include <mmj/numerics/sampling/gumbel.hpp>
#include <mmj/numerics/sampling/lognormal.hpp>
#include <mmj/numerics/sampling/normal.hpp>
#include <mmj/numerics/sampling/sphere.hpp>
#include <mmj/numerics/sampling/weibull.hpp>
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

// SplitMix64, the upper half of each output. Small and fast, so that the samplers dominate. It is also an engine for the
// standard library's distributions.
struct SplitMix {
    using result_type = std::uint32_t;
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }

    std::uint64_t state;

    result_type operator()() {
        std::uint64_t z = (state += 0x9e37'79b9'7f4a'7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
        return static_cast<std::uint32_t>(z >> 32);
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

// The library's own batch form: Sampler{}.sample(out, next).
template <class Sampler, class Result = sampling::NormalVariates>
void add_batch(const std::string& name) {
    mmj_bench::reg(name + ".batch." MMJ_BENCH_SIZE, [](state& s) {
        std::vector<Result> out(count);
        SplitMix next{1};
        for (auto _ : s) {
            Sampler{}.sample(out, next);
            benchmark::DoNotOptimize(out.data());
            benchmark::ClobberMemory();
        }
        mmj_bench::per_op_each(s, double(count));
    });
}

template <sampling::NormalMethod Mapping>
void add_normal(const std::string& mapping) {
    add_sampler<sampler_versions::NormalStandard<Mapping>,
                sampling::NormalSampler2D<Mapping, float>,
                sampling::NormalSampler2D<Mapping, double>>("NormalSampler2D." +
                                                                      mapping);
    add_batch<sampling::NormalSampler2D<Mapping, float>>(
        "sampling.NormalSampler2D." + mapping + ".accurate");
    add_batch<sampling::NormalSampler2D<Mapping, double>>(
        "sampling.NormalSampler2D." + mapping + ".reference");
}

// The other normal methods. They have no rejection, and the textbook version of each is not of interest here,
// so only the library's own sample and batch are timed.
template <sampling::NormalMethod Method, class Real>
void add_method_version(const std::string& name) {
    using Sampler = sampling::NormalSampler2D<Method, Real>;
    mmj_bench::reg(name + ".sample." MMJ_BENCH_SIZE, [](state& s) {
        fill(s, [next = SplitMix{1}](std::size_t) mutable { return Sampler::canonical(next); });
    });
    add_batch<Sampler>(name);
}

template <sampling::NormalMethod Method>
void add_method(const std::string& method) {
    add_method_version<Method, float>("sampling.NormalSampler2D." + method + ".accurate");
    add_method_version<Method, double>("sampling.NormalSampler2D." + method + ".reference");
}

// A sampler that gives one variate at a time.
template <class Sampler>
void add_single(const std::string& name) {
    mmj_bench::reg(name + ".sample." MMJ_BENCH_SIZE, [](state& s) {
        fill(s, [next = SplitMix{1}](std::size_t) mutable { return Sampler::canonical(next); });
    });
}

// A sampler object with its parameters, one point at a time and as a batch. The compiler does not see their values, so it
// cannot leave out the branch on the covariance, or the multiplications.
template <class Sampler>
void add_object(const std::string& name, Sampler sampler) {
    mmj_bench::reg(name + ".sample." MMJ_BENCH_SIZE, [sampler](state& s) mutable {
        benchmark::DoNotOptimize(sampler);
        fill(s, [next = SplitMix{1}, sampler](std::size_t) mutable { return sampler(next); });
    });
    mmj_bench::reg(name + ".batch." MMJ_BENCH_SIZE, [sampler](state& s) mutable {
        benchmark::DoNotOptimize(sampler);
        SplitMix next{1};
        std::vector<decltype(sampler(next))> out(count);
        for (auto _ : s) {
            sampler.sample(out, next);
            benchmark::DoNotOptimize(out.data());
            benchmark::ClobberMemory();
        }
        mmj_bench::per_op_each(s, double(count));
    });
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
        fill(s, [next = SplitMix{1}](std::size_t) mutable {
            const std::uint32_t a = next(), b = next();
            return std::array{a, b};
        });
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
    add_single<sampling::NormalSampler<float>>("sampling.NormalSampler.accurate");
    add_batch<sampling::NormalSampler<float>, float>("sampling.NormalSampler.accurate");
    add_single<sampling::NormalSampler<double>>("sampling.NormalSampler.reference");
    add_batch<sampling::NormalSampler<double>, float>("sampling.NormalSampler.reference");
    add_object("sampling.NormalSampler3D.accurate", sampling::NormalSampler3D<float>{});
    add_object("sampling.NormalSampler3D.reference", sampling::NormalSampler3D<double>{});
    constexpr sampling::Covariance3D covariance3d{4.0f, 2.0f, -6.0f, 10.0f, 9.0f, 50.0f};
    add_object("sampling.NormalSampler3D.Covariance.accurate", sampling::NormalSampler3D<float>{{}, covariance3d});
    add_object("sampling.NormalSampler3D.Covariance.reference", sampling::NormalSampler3D<double>{{}, covariance3d});
    add_single<versions::ExponentialStandard>("sampling.ExponentialSampler.standard");
    add_single<sampling::ExponentialSampler>("sampling.ExponentialSampler.accurate");
    add_batch<sampling::ExponentialSampler, float>("sampling.ExponentialSampler.accurate");
    add_single<versions::ExponentialReference>("sampling.ExponentialSampler.reference");
    add_single<versions::LognormalStandard>("sampling.LognormalSampler.standard");
    add_single<sampling::LognormalSampler<float>>("sampling.LognormalSampler.accurate");
    add_batch<sampling::LognormalSampler<float>, float>("sampling.LognormalSampler.accurate");
    add_single<sampling::LognormalSampler<double>>("sampling.LognormalSampler.reference");
    add_batch<sampling::LognormalSampler<double>, float>("sampling.LognormalSampler.reference");
    add_single<versions::WeibullStandard>("sampling.WeibullSampler.standard");
    add_single<versions::Weibull<float>>("sampling.WeibullSampler.accurate");
    add_batch<versions::Weibull<float>, float>("sampling.WeibullSampler.accurate");
    add_single<versions::Weibull<double>>("sampling.WeibullSampler.reference");
    add_batch<versions::Weibull<double>, float>("sampling.WeibullSampler.reference");
    add_single<versions::GumbelStandard>("sampling.GumbelSampler.standard");
    add_single<sampling::GumbelSampler>("sampling.GumbelSampler.accurate");
    add_batch<sampling::GumbelSampler, float>("sampling.GumbelSampler.accurate");
    add_single<versions::GumbelReference>("sampling.GumbelSampler.reference");
    add_normal<sampling::NormalMethod::PolarClassical>("Classical");
    add_normal<sampling::NormalMethod::PolarModified>("Modified");
    add_method<sampling::NormalMethod::InverseCDF>("InverseCDF");
    constexpr sampling::Covariance2D covariance2d{4.0f, 2.0f, 10.0f};
    add_object("sampling.NormalSampler2D.Covariance.accurate",
               sampling::NormalSampler2D<sampling::NormalMethod::InverseCDF, float>{{}, covariance2d});
    add_object("sampling.NormalSampler2D.Covariance.reference",
               sampling::NormalSampler2D<sampling::NormalMethod::InverseCDF, double>{{}, covariance2d});
    add_method<sampling::NormalMethod::ConcentricModified>("ConcentricModified");
    add_method<sampling::NormalMethod::ConcentricClassical>("ConcentricClassical");
    mmj_bench::reg("sampling.std_normal_distribution.sample." MMJ_BENCH_SIZE, [](state& s) {
        fill(s, [bits = SplitMix{1}, normal = std::normal_distribution<float>{}](
                    std::size_t) mutable {
            const float x = normal(bits);
            const float y = normal(bits);
            return sampling::NormalVariates{x, y};
        });
    });
    mmj_bench::reg("sampling.std_normal_distribution.single." MMJ_BENCH_SIZE, [](state& s) {
        fill(s, [bits = SplitMix{1}, normal = std::normal_distribution<float>{}](
                    std::size_t) mutable { return normal(bits); });
    });
    mmj_bench::reg("sampling.std_normal_distribution.triple." MMJ_BENCH_SIZE, [](state& s) {
        fill(s, [bits = SplitMix{1}, normal = std::normal_distribution<float>{}](
                    std::size_t) mutable {
            const float x = normal(bits);
            const float y = normal(bits);
            const float z = normal(bits);
            return sampling::NormalVariates3D{x, y, z};
        });
    });
    mmj_bench::reg("sampling.std_exponential_distribution.single." MMJ_BENCH_SIZE, [](state& s) {
        fill(s, [bits = SplitMix{1}, exponential = std::exponential_distribution<float>{}](
                    std::size_t) mutable { return exponential(bits); });
    });
    mmj_bench::reg("sampling.std_lognormal_distribution.single." MMJ_BENCH_SIZE, [](state& s) {
        fill(s, [bits = SplitMix{1}, lognormal = std::lognormal_distribution<float>{}](
                    std::size_t) mutable { return lognormal(bits); });
    });
    mmj_bench::reg("sampling.std_weibull_distribution.single." MMJ_BENCH_SIZE, [](state& s) {
        fill(s, [bits = SplitMix{1}, weibull = std::weibull_distribution<float>{versions::weibull_shape}](
                    std::size_t) mutable { return weibull(bits); });
    });
    mmj_bench::reg("sampling.std_extreme_value_distribution.single." MMJ_BENCH_SIZE, [](state& s) {
        fill(s, [bits = SplitMix{1}, gumbel = std::extreme_value_distribution<float>{}](
                    std::size_t) mutable { return gumbel(bits); });
    });

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
        return 1;
    }
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
