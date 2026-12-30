// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2025-2026 Matthew Jones
// The transforms (standard, improved, accurate and their double-precision reference),
// on Google Benchmark. This replaces the timing the accuracy tests used to print.
//
// Each benchmark maps an array of random inputs to floats and reports the time per element:
//
//   small     4096 elements on one thread, in the L1 cache: the cost of the function itself
//   large     4M elements on one thread, too big for any cache
//   parallel  the same 4M elements split across every hardware thread (wall-clock time per
//             element, so lower means more throughput)
//
// Inputs are stratified over the whole input range and shuffled; see inputs() below. The NormalPolar*
// classes leave out zero, and NormalF 0 and 1, where the formula is singular. The *F classes take a float in [0, 1]:
// the same 32-bit inputs times 2^-32, rounded to float before the timing starts. The accuracy tests in
// tests/numerics/transform/ sweep the same inputs.
//
// The same source also builds transform_bench_<platform> for each platform in cmake/platforms.cmake, such
// as avx2_fast, with MMJ_BENCH_PLATFORM naming it. They time the small size only, and report it under the
// platform's name. transform_bench itself is the platform x86_64.
//
// Exponential has one more version, language: std::exponential_distribution<float>, given the same inputs.
//
// Metric names: transform.<class>.<standard|improved|accurate|reference|language>.<size>, where <size> is
// small, large, parallel or a platform
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "gbench.hpp"
#include <mmj/numerics/transform/accuracy.hpp>
#include <mmj/numerics/transform/cosine_hemisphere.hpp>
#include <mmj/numerics/transform/exponential.hpp>
#include <mmj/numerics/transform/gumbel.hpp>
#include <mmj/numerics/transform/lognormal.hpp>
#include <mmj/numerics/transform/normal.hpp>
#include <mmj/numerics/transform/normal_polar_scale.hpp>
#include <mmj/numerics/transform/uniform_hemisphere.hpp>
#include <mmj/numerics/transform/uniform_sphere.hpp>
#include "numerics/support/std_exponential.hpp"  // in tests/

namespace transform = mmj::numerics::transform;
using mmj_bench::state;

namespace {

constexpr std::size_t small_n = 4096;
[[maybe_unused]] constexpr std::size_t large_n = std::size_t(1) << 22;

struct Range {
    std::uint32_t begin = 0;
    std::uint32_t end = std::numeric_limits<std::uint32_t>::max();
    bool as_float = false;  // give the bits of the float x * 2^-32 instead of x
};

const Range full{};

// Stratified 32-bit inputs over [r.begin, r.end], the way these functions are meant to be fed (one
// sample from each of n equal strata, as from a jittered or low-discrepancy sequence), then put in
// random order, so no variant gains from a predictable branch pattern. Each output is a function
// of its one input only. The same array is returned for the same arguments.
const std::vector<std::uint32_t>& inputs(std::size_t n, Range r) {
    static std::map<std::tuple<std::size_t, std::uint32_t, std::uint32_t, bool>, std::vector<std::uint32_t>> cache;
    auto& v = cache[{n, r.begin, r.end, r.as_float}];
    if (v.empty()) {
        std::mt19937_64 rng(0x5eed + n);
        std::uniform_real_distribution<double> jitter(0.0, 1.0);
        const double span = double(r.end) - double(r.begin) + 1.0;
        v.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double at = (double(i) + jitter(rng)) * span / double(n);
            v[i] = r.begin + static_cast<std::uint32_t>(std::min(at, span - 1.0));
            if (r.as_float) {
                v[i] = std::bit_cast<std::uint32_t>(static_cast<float>(v[i]) * 0x1p-32f);
            }
        }
        std::shuffle(v.begin(), v.end(), rng);
    }
    return v;
}

// Applies f to in[begin, end) into out.
template <class F>
void apply(F f, const std::uint32_t* in, float* out, std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
        out[i] = f(in[i]);
    }
}

template <class F>
void run(state& s, std::size_t n, Range r, unsigned threads, F f) {
    const auto& in = inputs(n, r);
    std::vector<float> out(n);
    for (auto _ : s) {
        if (threads <= 1) {
            apply(f, in.data(), out.data(), 0, n);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(threads);
            for (unsigned t = 0; t < threads; ++t) {
                pool.emplace_back(apply<F>, f, in.data(), out.data(), n * t / threads, n * (t + 1) / threads);
            }
            for (auto& th : pool) {
                th.join();
            }
        }
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    mmj_bench::per_op_each(s, double(n));
}

template <class F>
void add(const std::string& name, Range r, F f) {
#ifdef MMJ_BENCH_PLATFORM
    mmj_bench::reg(name + "." MMJ_BENCH_PLATFORM, [r, f](state& s) { run(s, small_n, r, 1, f); });
#else
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    mmj_bench::reg(name + ".small", [r, f](state& s) { run(s, small_n, r, 1, f); });
    mmj_bench::reg(name + ".large", [r, f](state& s) { run(s, large_n, r, 1, f); });
    mmj_bench::reg(name + ".parallel", [r, f, hw](state& s) { run(s, large_n, r, hw, f); });
#endif
}

// The version A of the class D as a float(uint32_t) function. For a class that takes a float, the
// uint32_t is the float's bit pattern.
template <class D, transform::Accuracy A>
float from_bits(std::uint32_t x) {
    return transform::evaluate<D, A>(std::bit_cast<transform::InputType<D>>(x));
}

const Range unit_float{0, std::numeric_limits<std::uint32_t>::max(), true};
const Range open_unit_float{0x0000'0001u, 0xffff'ff7fu, true};  // without the inputs that round to 0 and 1

// Adds every version the class D has.
template <class D>
void add_class(const std::string& name, Range r) {
    transform::for_each_accuracy<D>([&]<transform::Accuracy A>(transform::AccuracyConstant<A>) {
        add("transform." + name + "." + transform::to_string(A), r,
            // A lambda, not a function pointer, so that the function is inlined into the loop as in real code.
            [](std::uint32_t x) { return from_bits<D, A>(x); });
    });
}

}  // namespace

int main(int argc, char** argv) {
#ifdef MMJ_BENCH_PLATFORM
    if (!MMJ_BENCH_PLATFORM_SUPPORTED) {
        std::fputs("this processor cannot run " MMJ_BENCH_PLATFORM "\n", stderr);
        return 77;  // run_benchmarks.py keeps the earlier results
    }
#endif
    const Range not_zero{0x0000'0001u, 0xffff'ffffu};

    add_class<transform::CosineHemisphere>("CosineHemisphere", full);
    add_class<transform::Exponential>("Exponential", full);
    add("transform.Exponential.language", full, [](std::uint32_t x) { return std_exponential(x); });
    add_class<transform::Gumbel>("Gumbel", full);
    add_class<transform::Lognormal>("Lognormal", full);
    add_class<transform::Normal>("Normal", full);
    add_class<transform::NormalF>("NormalF", open_unit_float);
    add_class<transform::NormalPolarScaleClassical>("NormalPolarScaleClassical", not_zero);
    add_class<transform::NormalPolarScaleModified>("NormalPolarScaleModified", not_zero);
    add_class<transform::UniformHemisphere>("UniformHemisphere", full);
    add_class<transform::UniformHemisphereF>("UniformHemisphereF", unit_float);
    add_class<transform::UniformHemisphereComplementF>("UniformHemisphereComplementF", unit_float);
    add_class<transform::UniformSphere>("UniformSphere", full);

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
        return 1;
    }
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
