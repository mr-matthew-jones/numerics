// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2025-2026 Matthew Jones
// The distribution functions (standard, improved, accurate and their double-precision reference),
// on Google Benchmark. This replaces the timing the accuracy tests used to print.
//
// Each benchmark maps an array of random inputs to floats and reports the time per element:
//
//   small     4096 elements on one thread, in the L1 cache: the cost of the function itself
//   large     4M elements on one thread, too big for any cache
//   parallel  the same 4M elements split across every hardware thread (wall-clock time per
//             element, so lower means more throughput)
//
// Inputs are stratified over the range the variant's accuracy test sweeps (see
// tests/numerics/distribution/) and shuffled; see inputs() below. The
// reference is timed over the widest of its class's ranges. The *_float classes take a float in
// (0, 1]; their inputs are bit patterns from the smallest denormal up to 1.0, as in their tests.
//
// Metric names: distribution.<class>.<standard|improved|accurate|reference>.<small|large|parallel>
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "gbench.hpp"
#include "numerics/distribution/cosine_hemisphere.hpp"
#include "numerics/distribution/exponential.hpp"
#include "numerics/distribution/normal.hpp"
#include "numerics/distribution/uniform_hemisphere.hpp"
#include "numerics/distribution/uniform_sphere.hpp"

namespace dist = mmj::numerics::distribution;
using mmj_bench::state;

namespace {

constexpr std::size_t small_n = 4096;
constexpr std::size_t large_n = std::size_t(1) << 22;

struct range {
    std::uint32_t begin = 0;
    std::uint32_t end = std::numeric_limits<std::uint32_t>::max();
};

const range full{};

// Stratified 32-bit inputs over [r.begin, r.end], the way these functions are meant to be fed (one
// sample from each of n equal strata, as from a jittered or low-discrepancy sequence), then put in
// random order, so no variant gains from a predictable branch pattern. Each output is a function
// of its one input only. The same array is returned for the same arguments.
const std::vector<std::uint32_t>& inputs(std::size_t n, range r) {
    static std::map<std::tuple<std::size_t, std::uint32_t, std::uint32_t>, std::vector<std::uint32_t>> cache;
    auto& v = cache[{n, r.begin, r.end}];
    if (v.empty()) {
        std::mt19937_64 rng(0x5eed + n);
        std::uniform_real_distribution<double> jitter(0.0, 1.0);
        const double span = double(r.end) - double(r.begin) + 1.0;
        v.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double at = (double(i) + jitter(rng)) * span / double(n);
            v[i] = r.begin + static_cast<std::uint32_t>(std::min(at, span - 1.0));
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
void run(state& s, std::size_t n, range r, unsigned threads, F f) {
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
void add(const std::string& name, range r, F f) {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    mmj_bench::reg(name + ".small", [r, f](state& s) { run(s, small_n, r, 1, f); });
    mmj_bench::reg(name + ".large", [r, f](state& s) { run(s, large_n, r, 1, f); });
    mmj_bench::reg(name + ".parallel", [r, f, hw](state& s) { run(s, large_n, r, hw, f); });
}

// Adapts a float(float) function to the uint32_t inputs: they are the float's bit pattern.
template <float (*F)(float)>
float from_bits(std::uint32_t x) {
    return F(std::bit_cast<float>(x));
}

const range unit_float{std::bit_cast<std::uint32_t>(std::numeric_limits<float>::denorm_min()),
                       std::bit_cast<std::uint32_t>(1.0f)};

}  // namespace

int main(int argc, char** argv) {
    const std::string p = "distribution.";

    add(p + "cosine_hemisphere.standard", full, dist::cosine_hemisphere::standard);
    add(p + "cosine_hemisphere.improved", full, dist::cosine_hemisphere::improved);
    add(p + "cosine_hemisphere.accurate", full, dist::cosine_hemisphere::accurate);
    add(p + "cosine_hemisphere.reference", full, dist::cosine_hemisphere::reference);

    add(p + "exponential.standard", full, dist::exponential::standard);
    add(p + "exponential.accurate", full, dist::exponential::accurate);
    add(p + "exponential.reference", full, dist::exponential::reference);

    add(p + "normal_polar.standard", {0xf000'0001u, 0xffff'ffffu}, dist::normal_polar::standard);
    add(p + "normal_polar.accurate", {0x0000'0001u, 0xffff'ffffu}, dist::normal_polar::accurate);
    add(p + "normal_polar.reference", {0x0000'0001u, 0xffff'ffffu}, dist::normal_polar::reference);

    add(p + "normal_polar_modified.standard", {0x0000'0001u, 0x7fff'ffffu}, dist::normal_polar_modified::standard);
    add(p + "normal_polar_modified.accurate", {0x0000'0001u, 0xffff'ffffu}, dist::normal_polar_modified::accurate);
    add(p + "normal_polar_modified.reference", {0x0000'0001u, 0xffff'ffffu}, dist::normal_polar_modified::reference);

    add(p + "uniform_hemisphere.standard", full, dist::uniform_hemisphere::standard);
    add(p + "uniform_hemisphere.improved", full, dist::uniform_hemisphere::improved);
    add(p + "uniform_hemisphere.accurate", full, dist::uniform_hemisphere::accurate);
    add(p + "uniform_hemisphere.reference", full, dist::uniform_hemisphere::reference);

    add(p + "uniform_hemisphere_float.standard", unit_float, from_bits<dist::uniform_hemisphere_float::standard>);
    add(p + "uniform_hemisphere_float.accurate", unit_float, from_bits<dist::uniform_hemisphere_float::accurate>);
    add(p + "uniform_hemisphere_float.reference", unit_float, from_bits<dist::uniform_hemisphere_float::reference>);

    add(p + "uniform_hemisphere_reverse_float.standard", unit_float,
        from_bits<dist::uniform_hemisphere_reverse_float::standard>);
    add(p + "uniform_hemisphere_reverse_float.accurate", unit_float,
        from_bits<dist::uniform_hemisphere_reverse_float::accurate>);
    add(p + "uniform_hemisphere_reverse_float.reference", unit_float,
        from_bits<dist::uniform_hemisphere_reverse_float::reference>);

    add(p + "uniform_sphere.standard", full, dist::uniform_sphere::standard);
    add(p + "uniform_sphere.improved", full, dist::uniform_sphere::improved);
    add(p + "uniform_sphere.accurate", full, dist::uniform_sphere::accurate);
    add(p + "uniform_sphere.reference", full, dist::uniform_sphere::reference);

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
        return 1;
    }
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
