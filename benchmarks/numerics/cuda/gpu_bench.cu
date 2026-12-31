// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// Times the transforms and the samplers on an NVIDIA GPU, and measures the accuracy of the transforms there.
// tools/bench/run_gpu_benchmarks.py builds and runs this, and records the results.
//
//   gpu_bench results.json             everything, on the first GPU
//   gpu_bench results.json --dry-run   the same functions on the CPU, with few inputs. It checks this program, and its
//                                      numbers mean nothing.
//
// The metrics are transform.<Class>.<version>.<way> and sampling.<Sampler>.<version>.sample.<way>, in ns per result
// of the whole GPU: the time of a run divided by the number of results. There are two ways:
//
//   arithmetic   2^20 threads each add up their results. Only the arithmetic counts, as in a kernel that uses the
//                result at once.
//   memory       each thread writes one result to the GPU's memory, which can take longer than computing it.
//
// The inputs are every 32-bit number, in an order that puts unrelated numbers next to each other. A GPU runs threads in
// groups of 32, and a group takes both sides of a branch if its threads disagree, so sorted inputs would look faster
// than they are in use. "input" is the time to make the inputs, which every transform time includes.
//
// The accuracy is measured as in tests/numerics/transform/platform_accuracy.cpp: for every input, against the
// reference computed on the CPU, in whole ulps.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <mmj/numerics/transform/accuracy.hpp>
#include <mmj/numerics/transform/cosine_hemisphere.hpp>
#include <mmj/numerics/transform/exponential.hpp>
#include <mmj/numerics/transform/gumbel.hpp>
#include <mmj/numerics/transform/lognormal.hpp>
#include <mmj/numerics/transform/normal.hpp>
#include <mmj/numerics/transform/normal_polar_scale.hpp>
#include <mmj/numerics/transform/uniform_hemisphere.hpp>
#include <mmj/numerics/transform/uniform_sphere.hpp>
#include <mmj/numerics/sampling/exponential.hpp>
#include <mmj/numerics/sampling/gumbel.hpp>
#include <mmj/numerics/sampling/lognormal.hpp>
#include <mmj/numerics/sampling/normal.hpp>
#include <mmj/numerics/sampling/sphere.hpp>
#include <mmj/numerics/sampling/weibull.hpp>

#include "../../../tests/numerics/cuda/generator.hpp"
#include "integer_normal.hpp"

namespace transform = mmj::numerics::transform;
namespace smp = mmj::numerics::sampling;

// ---- what is measured: functions of one 32-bit input -------------------------------------------------------------

template <class Input>
MMJ_NUMERICS_HD Input input(std::uint32_t x)
{
    if constexpr (std::is_same_v<Input, float>)
        return static_cast<float>(x) * 0x1p-32f;
    else
        return x;
}

struct InputAlone {
    MMJ_NUMERICS_HD float operator()(std::uint32_t x) const { return std::bit_cast<float>(x); }
};

template <class D, transform::Accuracy A>
struct Version {
    MMJ_NUMERICS_HD float operator()(std::uint32_t x) const { return transform::evaluate<D, A>(input<transform::InputType<D>>(x)); }
};

// CUDA's own inverse normal functions, used in the obvious way.
struct Normcdfinvf {
    MMJ_NUMERICS_HD float operator()(std::uint32_t x) const { return normcdfinvf(static_cast<float>(x) * 0x1p-32f); }
};
struct Erfinvf {
    MMJ_NUMERICS_HD float operator()(std::uint32_t x) const
    {
        return 1.41421356f * erfinvf(static_cast<float>(static_cast<std::int32_t>(x ^ 0x8000'0000u)) * 0x1p-31f);
    }
};
struct Normcdfinv {
    MMJ_NUMERICS_HD float operator()(std::uint32_t x) const { return static_cast<float>(normcdfinv((x + 0.5) * 0x1p-32)); }
};
struct IntegerNormal {
    MMJ_NUMERICS_HD float operator()(std::uint32_t x) const { return integer_normal(x); }
};

// One sample. The samplers with parameters draw it with canonical(), and the directions with sample().
template <class Sampler>
MMJ_NUMERICS_HD auto draw(Generator next)
{
    if constexpr (requires { Sampler::canonical(next); })
        return Sampler::canonical(next);
    else
        return Sampler::sample(next);
}

// WeibullSampler with a shape of 1.5, as on the CPU, because a shape of 1 is the exponential distribution.
template <class Real>
struct Weibull {
    template <class Generator>
    MMJ_NUMERICS_HD static float canonical(Generator&& next)
    {
        return smp::WeibullSampler<Real>{1.5f}(next);
    }
};

// One result of a sampler, with a generator that starts from x. All of the result is used, so none is optimised away.
template <class Sampler>
struct Sample {
    MMJ_NUMERICS_HD float operator()(std::uint32_t x) const
    {
        const auto v = draw<Sampler>(Generator{x});
        if constexpr (requires { v.z; })
            return v.x + v.y + v.z;
        else if constexpr (requires { v.y; })
            return v.x + v.y;
        else
            return v;
    }
};

struct GeneratorAlone {
    MMJ_NUMERICS_HD float operator()(std::uint32_t x) const
    {
        Generator g{x};
        const std::uint32_t a = g(), b = g();
        return std::bit_cast<float>(a ^ b);
    }
};

// ---- kernels -------------------------------------------------------------------------------------------------------

constexpr std::uint32_t threads_per_block = 256, blocks = 4096;
constexpr std::uint32_t gpu_threads = threads_per_block * blocks;   // 2^20

// Reorders the 32-bit numbers without repeating any: the last step of MurmurHash3.
MMJ_NUMERICS_HD std::uint32_t scramble(std::uint32_t x)
{
    x = (x ^ (x >> 16)) * 0x85eb'ca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2'ae35u;
    return x ^ (x >> 16);
}

// What one thread does in the arithmetic timing. With 2^12 results in each thread, together they use every input once.
template <class F>
MMJ_NUMERICS_HD std::uint32_t add_up(std::uint32_t thread, std::uint32_t each)
{
    std::uint32_t sum = 0;
    for (std::uint32_t k = 0; k < each; ++k)
        sum += std::bit_cast<std::uint32_t>(F{}(scramble(thread + k * gpu_threads)));
    return sum;
}

template <class F>
__global__ void arithmetic_kernel(std::uint32_t each, std::uint32_t* sink)
{
    const std::uint32_t sum = add_up<F>(blockIdx.x * blockDim.x + threadIdx.x, each);
    if (sum == 0x5a5a'1234u)   // rarely true, but the compiler cannot know, so it has to compute the sum
        *sink = sum;
}

// Writes the results of n inputs from `first`, in order or scrambled.
template <class F, bool Scrambled>
__global__ void write_kernel(std::uint32_t first, std::uint32_t n, float* out)
{
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = F{}(Scrambled ? scramble(first + i) : first + i);
}

// ---- running them --------------------------------------------------------------------------------------------------

void check(cudaError_t e, const char* what)
{
    if (e == cudaSuccess)
        return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

bool dry_run = false;
constexpr std::uint32_t max_results = 1u << 24;   // written at a time: 64 MB
constexpr std::uint32_t dry_results = 1u << 12;
float* gpu_results = nullptr;
float* cpu_results = nullptr;
std::uint32_t* gpu_sink = nullptr;

// The results of the n inputs from `first`, in cpu_results.
template <class F>
void evaluate(std::uint32_t first, std::uint32_t n)
{
    if (dry_run)
    {
        for (std::uint32_t i = 0; i < n; ++i)
            cpu_results[i] = F{}(first + i);
        return;
    }
    write_kernel<F, false><<<(n + threads_per_block - 1) / threads_per_block, threads_per_block>>>(first, n, gpu_results);
    check(cudaGetLastError(), "start a kernel");
    check(cudaMemcpy(cpu_results, gpu_results, n * sizeof(float), cudaMemcpyDeviceToHost), "copy the results");
}

struct Metric {
    std::string name;
    double ns;
};
std::vector<Metric> metrics;

// Runs launch() until a measurement takes long enough, then takes the best of 5, in ns per result. Each kernel stays
// short, because an operating system can stop one that keeps the display waiting for a few seconds.
template <class Launch>
double best_time(double results_per_launch, Launch launch)
{
    const auto measure = [&](int launches) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < launches; ++i)
            launch();
        check(cudaGetLastError(), "start a kernel");
        check(cudaDeviceSynchronize(), "run a kernel");
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    measure(1);
    int launches = 1;
    while (measure(launches) < 0.1 && launches < 1 << 16)
        launches *= 2;
    double best = measure(launches);
    for (int i = 1; i < 5; ++i)
        best = std::min(best, measure(launches));
    return best * 1e9 / (launches * results_per_launch);
}

template <class F>
void time_it(const std::string& name)
{
    if (dry_run)
    {
        std::uint32_t sum = add_up<F>(0, dry_results);
        metrics.push_back({name + ".arithmetic", 1.0 + sum % 2});   // a made-up number
        metrics.push_back({name + ".memory", 2.0});
        return;
    }
    // More results per thread until a run takes 25 ms, or uses every input.
    std::uint32_t each = 1;
    for (; each < 1u << 12; each *= 2)
    {
        const auto start = std::chrono::steady_clock::now();
        arithmetic_kernel<F><<<blocks, threads_per_block>>>(each, gpu_sink);
        check(cudaGetLastError(), "start a kernel");
        check(cudaDeviceSynchronize(), "run a kernel");
        if (std::chrono::steady_clock::now() - start > std::chrono::milliseconds(25))
            break;
    }
    const double arithmetic = best_time(double(gpu_threads) * each, [&] {
        arithmetic_kernel<F><<<blocks, threads_per_block>>>(each, gpu_sink);
    });
    const double memory = best_time(max_results, [&] {
        write_kernel<F, true><<<max_results / threads_per_block, threads_per_block>>>(0, max_results, gpu_results);
    });
    metrics.push_back({name + ".arithmetic", arithmetic});
    metrics.push_back({name + ".memory", memory});
    std::printf("%-72s %9.5f ns %9.5f ns to memory\n", name.c_str(), arithmetic, memory);
    std::fflush(stdout);
}

// ---- accuracy ------------------------------------------------------------------------------------------------------

struct Stats {
    std::uint64_t count = 0, exact = 0, infinity = 0, nan = 0;
    double sum = 0.0, sum2 = 0.0, max = 0.0;

    void add(float got, float want)
    {
        ++count;
        exact += got == want;
        if (!std::isfinite(got))
        {
            ++(std::isnan(got) ? nan : infinity);
            return;
        }
        // 1 / ulp(want), including 2^24 for want = 0, as in platform_accuracy.cpp.
        const std::uint64_t e = std::bit_cast<std::uint32_t>(want) >> 23 & 0xffu;
        const double per_unit = std::bit_cast<double>((e != 0 ? 150 + 1023 - e : 24 + 1023) << 52);
        const double ulp = std::floor(std::fabs(double(got) - double(want)) * per_unit);
        sum += ulp, sum2 += ulp * ulp, max = std::max(max, ulp);
    }

    void merge(const Stats& o)
    {
        count += o.count, exact += o.exact, infinity += o.infinity, nan += o.nan;
        sum += o.sum, sum2 += o.sum2, max = std::max(max, o.max);
    }
};

struct Accuracy {
    std::string name;
    Stats stats;
};
std::vector<Accuracy> accuracies;

// Runs f(thread, begin, end) for equal parts of [0, n), one on each CPU thread.
template <class F>
void parallel(std::uint32_t n, F f)
{
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back([=] { f(t, std::uint32_t(std::uint64_t{n} * t / threads), std::uint32_t(std::uint64_t{n} * (t + 1) / threads)); });
    for (auto& th : pool)
        th.join();
}

// Compares each of Fs with D::reference on the CPU, for the inputs in [first, last].
template <class D, class... Fs>
void sweep(const std::vector<std::string>& names, std::uint32_t first, std::uint32_t last)
{
    std::vector<Stats> stats(names.size());
    std::vector<float> want(max_results);
    const auto chunk = [&](std::uint32_t begin, std::uint32_t n) {
        parallel(n, [&, begin](unsigned, std::uint32_t b, std::uint32_t e) {
            for (std::uint32_t i = b; i < e; ++i)
                want[i] = D::reference(input<transform::InputType<D>>(begin + i));
        });
        std::size_t j = 0;
        const auto one = [&]<class F>(F) {
            evaluate<F>(begin, n);
            std::vector<Stats> parts(std::max(1u, std::thread::hardware_concurrency()));
            parallel(n, [&](unsigned t, std::uint32_t b, std::uint32_t e) {
                Stats s;
                for (std::uint32_t i = b; i < e; ++i)
                    s.add(cpu_results[i], want[i]);
                parts[t] = s;
            });
            for (const Stats& s : parts)
                stats[j].merge(s);
            ++j;
        };
        (one(Fs{}), ...);
    };
    if (dry_run)   // the two ends
    {
        chunk(first, dry_results);
        chunk(last - dry_results + 1, dry_results);
    }
    else
        for (std::uint64_t x = first; x <= last; x += max_results)
            chunk(std::uint32_t(x), std::uint32_t(std::min<std::uint64_t>(max_results, last - x + 1)));
    for (std::size_t j = 0; j < names.size(); ++j)
    {
        const Stats& s = stats[j];
        std::printf("%-48s exact %6.2f%%  mean %10.4f  max %11.0f ulp  inf %" PRIu64 "  nan %" PRIu64 "\n", names[j].c_str(),
                    100.0 * double(s.exact) / double(s.count), s.sum / double(s.count - s.infinity - s.nan), s.max, s.infinity, s.nan);
        std::fflush(stdout);
        accuracies.push_back({names[j], s});
    }
}

// Times and sweeps every version of D.
template <class D>
void time_versions(const std::string& name, std::uint32_t first = 0, std::uint32_t last = 0xffff'ffffu)
{
    transform::for_each_accuracy<D>([&]<transform::Accuracy A>(transform::AccuracyConstant<A>) {
        const std::string full = name + "." + to_string(A);
        time_it<Version<D, A>>("transform." + full);
        if constexpr (A != transform::Accuracy::Reference)
            sweep<D, Version<D, A>>({full}, first, last);
    });
}

template <smp::NormalMethod Method>
void normal_sampler(const std::string& name)
{
    time_it<Sample<smp::NormalSampler2D<Method, float>>>("sampling.NormalSampler2D." + name + ".accurate.sample");
    time_it<Sample<smp::NormalSampler2D<Method, double>>>("sampling.NormalSampler2D." + name + ".reference.sample");
}

// ---- main ----------------------------------------------------------------------------------------------------------

int main(int argc, char** argv)
{
    if (argc < 2 || argc > 3 || (argc == 3 && std::strcmp(argv[2], "--dry-run") != 0))
    {
        std::fprintf(stderr, "usage: %s results.json [--dry-run]\n", argv[0]);
        return 2;
    }
    dry_run = argc == 3;

    cudaDeviceProp gpu{};
    int driver = 0;
    std::vector<float> dry_buffer;
    if (dry_run)
    {
        std::snprintf(gpu.name, sizeof gpu.name, "Dry run on the CPU");
        dry_buffer.resize(dry_results);
        cpu_results = dry_buffer.data();
    }
    else
    {
        int count = 0;
        if (const cudaError_t e = cudaGetDeviceCount(&count); e != cudaSuccess || count == 0)
        {
            std::fprintf(stderr, "No NVIDIA GPU that this program can use: %s\n", cudaGetErrorString(e));
            return 77;
        }
        check(cudaGetDeviceProperties(&gpu, 0), "read the GPU's properties");
        check(cudaDriverGetVersion(&driver), "read the driver's version");
        check(cudaMalloc(&gpu_results, max_results * sizeof(float)), "allocate GPU memory");
        check(cudaMalloc(&gpu_sink, sizeof *gpu_sink), "allocate GPU memory");
        check(cudaMallocHost(&cpu_results, max_results * sizeof(float)), "allocate memory");
    }
    std::printf("%s\n", gpu.name);

    time_it<InputAlone>("transform.input");
    time_versions<transform::CosineHemisphere>("CosineHemisphere");
    time_versions<transform::Exponential>("Exponential");
    time_versions<transform::Gumbel>("Gumbel");
    time_versions<transform::Lognormal>("Lognormal");
    time_versions<transform::Normal>("Normal");
    time_it<IntegerNormal>("transform.Normal.integer");
    time_it<Normcdfinvf>("transform.Normal.normcdfinvf");
    time_it<Erfinvf>("transform.Normal.erfinvf");
    time_it<Normcdfinv>("transform.Normal.normcdfinv");
    sweep<transform::Normal, IntegerNormal, Normcdfinvf, Erfinvf, Normcdfinv>(
        {"Normal.integer", "Normal.normcdfinvf", "Normal.erfinvf", "Normal.normcdfinv"}, 0, 0xffff'ffffu);
    // The ranges leave out the inputs whose exact result is infinite.
    time_versions<transform::NormalF>("NormalF", 1, 0xffff'ff7fu);
    time_versions<transform::NormalPolarScaleClassical>("NormalPolarScaleClassical", 1);
    time_versions<transform::NormalPolarScaleModified>("NormalPolarScaleModified", 1);
    time_versions<transform::UniformHemisphere>("UniformHemisphere");
    time_versions<transform::UniformHemisphereF>("UniformHemisphereF");
    time_versions<transform::UniformHemisphereComplementF>("UniformHemisphereComplementF");
    time_versions<transform::UniformSphere>("UniformSphere");

    time_it<GeneratorAlone>("sampling.generator.sample");
    time_it<Sample<smp::CosineHemisphereSampler>>("sampling.CosineHemisphereSampler.accurate.sample");
    time_it<Sample<smp::UniformHemisphereSampler>>("sampling.UniformHemisphereSampler.accurate.sample");
    time_it<Sample<smp::UniformSphereSampler>>("sampling.UniformSphereSampler.accurate.sample");
    time_it<Sample<smp::ExponentialSampler>>("sampling.ExponentialSampler.accurate.sample");
    time_it<Sample<smp::GumbelSampler>>("sampling.GumbelSampler.accurate.sample");
    time_it<Sample<smp::LognormalSampler<float>>>("sampling.LognormalSampler.accurate.sample");
    time_it<Sample<smp::LognormalSampler<double>>>("sampling.LognormalSampler.reference.sample");
    time_it<Sample<smp::NormalSampler<float>>>("sampling.NormalSampler.accurate.sample");
    time_it<Sample<smp::NormalSampler<double>>>("sampling.NormalSampler.reference.sample");
    time_it<Sample<smp::NormalSampler3D<float>>>("sampling.NormalSampler3D.accurate.sample");
    time_it<Sample<smp::NormalSampler3D<double>>>("sampling.NormalSampler3D.reference.sample");
    time_it<Sample<Weibull<float>>>("sampling.WeibullSampler.accurate.sample");
    time_it<Sample<Weibull<double>>>("sampling.WeibullSampler.reference.sample");
    normal_sampler<smp::NormalMethod::PolarClassical>("Classical");
    normal_sampler<smp::NormalMethod::PolarModified>("Modified");
    normal_sampler<smp::NormalMethod::InverseCDF>("InverseCDF");
    normal_sampler<smp::NormalMethod::ConcentricModified>("ConcentricModified");
    normal_sampler<smp::NormalMethod::ConcentricClassical>("ConcentricClassical");

    std::FILE* f = std::fopen(argv[1], "w");
    if (f == nullptr)
    {
        std::perror(argv[1]);
        return 1;
    }
    std::fprintf(f, "{\"dry_run\":%s,\"gpu\":\"%s\",\"driver_cuda\":\"%d.%d\",\"compiler\":\"nvcc %d.%d\",\"metrics\":{",
                 dry_run ? "true" : "false", gpu.name, driver / 1000, driver / 10 % 100, __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__);
    const char* comma = "";
    for (const Metric& m : metrics)
        std::fprintf(f, "%s\n\"%s\":{\"value\":%.4g,\"unit\":\"ns\"}", std::exchange(comma, ","), m.name.c_str(), m.ns);
    std::fprintf(f, "},\"accuracy\":{");
    comma = "";
    for (const Accuracy& a : accuracies)
    {
        const Stats& s = a.stats;
        const double n = double(s.count), finite = n - double(s.infinity) - double(s.nan);
        std::fprintf(f, "%s\n\"%s\":{\"count\":%" PRIu64 ",\"exact\":%" PRIu64 ",\"infinity\":%" PRIu64 ",\"nan\":%" PRIu64
                     ",\"exactness\":%.17g,\"ulp\":{\"mean\":%.17g,\"rms\":%.17g,\"max\":%.17g}}",
                     std::exchange(comma, ","), a.name.c_str(), s.count, s.exact, s.infinity, s.nan,
                     100.0 * double(s.exact) / n, s.sum / finite, std::sqrt(s.sum2 / finite), s.max);
    }
    std::fprintf(f, "}}\n");
    if (std::fclose(f) != 0)
    {
        std::perror(argv[1]);
        return 1;
    }
    return 0;
}
