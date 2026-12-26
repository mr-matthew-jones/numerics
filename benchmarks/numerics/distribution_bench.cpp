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
// reference is timed over the widest of its class's ranges. The *Float classes take a float in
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
#include <mmj/numerics/distribution/cosine_hemisphere.hpp>
#include <mmj/numerics/distribution/exponential.hpp>
#include <mmj/numerics/distribution/normal.hpp>
#include <mmj/numerics/distribution/uniform_hemisphere.hpp>
#include <mmj/numerics/distribution/uniform_sphere.hpp>

namespace dist = mmj::numerics::distribution;
using mmj_bench::state;

namespace {

constexpr std::size_t small_n = 4096;
constexpr std::size_t large_n = std::size_t(1) << 22;

struct Range {
    std::uint32_t begin = 0;
    std::uint32_t end = std::numeric_limits<std::uint32_t>::max();
};

const Range full{};

// Stratified 32-bit inputs over [r.begin, r.end], the way these functions are meant to be fed (one
// sample from each of n equal strata, as from a jittered or low-discrepancy sequence), then put in
// random order, so no variant gains from a predictable branch pattern. Each output is a function
// of its one input only. The same array is returned for the same arguments.
const std::vector<std::uint32_t>& inputs(std::size_t n, Range r) {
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

const Range unit_float{std::bit_cast<std::uint32_t>(std::numeric_limits<float>::denorm_min()),
                       std::bit_cast<std::uint32_t>(1.0f)};

}  // namespace

int main(int argc, char** argv) {
    const std::string p = "distribution.";

    add(p + "CosineHemisphere.standard", full, dist::CosineHemisphere::standard);
    add(p + "CosineHemisphere.improved", full, dist::CosineHemisphere::improved);
    add(p + "CosineHemisphere.accurate", full, dist::CosineHemisphere::accurate);
    add(p + "CosineHemisphere.reference", full, dist::CosineHemisphere::reference);

    add(p + "Exponential.standard", full, dist::Exponential::standard);
    add(p + "Exponential.accurate", full, dist::Exponential::accurate);
    add(p + "Exponential.reference", full, dist::Exponential::reference);

    add(p + "NormalPolar.standard", {0xf000'0001u, 0xffff'ffffu}, dist::NormalPolar::standard);
    add(p + "NormalPolar.accurate", {0x0000'0001u, 0xffff'ffffu}, dist::NormalPolar::accurate);
    add(p + "NormalPolar.reference", {0x0000'0001u, 0xffff'ffffu}, dist::NormalPolar::reference);

    add(p + "NormalPolarModified.standard", {0x0000'0001u, 0x7fff'ffffu}, dist::NormalPolarModified::standard);
    add(p + "NormalPolarModified.accurate", {0x0000'0001u, 0xffff'ffffu}, dist::NormalPolarModified::accurate);
    add(p + "NormalPolarModified.reference", {0x0000'0001u, 0xffff'ffffu}, dist::NormalPolarModified::reference);

    add(p + "UniformHemisphere.standard", full, dist::UniformHemisphere::standard);
    add(p + "UniformHemisphere.improved", full, dist::UniformHemisphere::improved);
    add(p + "UniformHemisphere.accurate", full, dist::UniformHemisphere::accurate);
    add(p + "UniformHemisphere.reference", full, dist::UniformHemisphere::reference);

    add(p + "UniformHemisphereFloat.standard", unit_float, from_bits<dist::UniformHemisphereFloat::standard>);
    add(p + "UniformHemisphereFloat.accurate", unit_float, from_bits<dist::UniformHemisphereFloat::accurate>);
    add(p + "UniformHemisphereFloat.reference", unit_float, from_bits<dist::UniformHemisphereFloat::reference>);

    add(p + "UniformHemisphereReverseFloat.standard", unit_float,
        from_bits<dist::UniformHemisphereReverseFloat::standard>);
    add(p + "UniformHemisphereReverseFloat.accurate", unit_float,
        from_bits<dist::UniformHemisphereReverseFloat::accurate>);
    add(p + "UniformHemisphereReverseFloat.reference", unit_float,
        from_bits<dist::UniformHemisphereReverseFloat::reference>);

    add(p + "UniformSphere.standard", full, dist::UniformSphere::standard);
    add(p + "UniformSphere.improved", full, dist::UniformSphere::improved);
    add(p + "UniformSphere.accurate", full, dist::UniformSphere::accurate);
    add(p + "UniformSphere.reference", full, dist::UniformSphere::reference);

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
        return 1;
    }
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
