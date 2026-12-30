// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
//
// Measures the entropy of every transform's output, with each 32-bit input equally likely, and writes
// it to stdout as JSON. tools/docs/run_entropy.py builds and runs this.
//
// The accuracy sweeps measure the entropy in the same way, but not the reference's, which this is for.
//
// It takes about 4 GB of memory. The classes with a float input get x * 2^-32, rounded.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "../../tests/numerics/support/fixed_input.hpp"
#include "../../tests/numerics/support/output_counts.hpp"
#include "../../tests/numerics/support/std_exponential.hpp"
#include <mmj/numerics/transform/accuracy.hpp>
#include <mmj/numerics/transform/cosine_hemisphere.hpp>
#include <mmj/numerics/transform/exponential.hpp>
#include <mmj/numerics/transform/gumbel.hpp>
#include <mmj/numerics/transform/lognormal.hpp>
#include <mmj/numerics/transform/normal.hpp>
#include <mmj/numerics/transform/normal_polar_scale.hpp>
#include <mmj/numerics/transform/uniform_hemisphere.hpp>
#include <mmj/numerics/transform/uniform_sphere.hpp>

using namespace mmj::numerics::transform;

namespace {

constexpr std::uint64_t all = std::uint64_t{1} << 32;

bool first = true;

template <class Function>
void measure(const char* name, Function function, std::uint64_t begin, std::uint64_t end)
{
    constexpr std::uint64_t kBlock = 1 << 20;
    OutputCounts counts;
    std::atomic<std::uint64_t> next{0};
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < std::max(1u, std::thread::hardware_concurrency()); ++t)
        threads.emplace_back([&] {
            OutputCounts::Adder adder(counts);
            for (std::uint64_t block; (block = next++ * kBlock) < end;)
                for (std::uint64_t x = std::max(begin, block); x < std::min(end, block + kBlock); ++x)
                    adder.add(function(std::uint32_t(x)));
        });
    for (std::thread& t : threads)
        t.join();
    const OutputCounts::Summary s = counts.summarise();
    std::printf("%s\"%s\": {\"entropy_bits\": %.6f, \"distinct\": %llu}", first ? "{\n" : ",\n", name, s.entropy,
                static_cast<unsigned long long>(s.distinct));
    std::fflush(stdout);
    first = false;
}

template <class D>
void measure_class(const std::string& name, std::uint64_t begin = 0, std::uint64_t end = all)
{
    using Input = InputType<D>;
    measure((name + ".standard").c_str(), [](std::uint32_t x) { return D::standard(fixed_input<Input>(x)); }, begin, end);
    if constexpr (requires { D::improved(Input{}); })
        measure((name + ".improved").c_str(), [](std::uint32_t x) { return D::improved(fixed_input<Input>(x)); }, begin, end);
    measure((name + ".accurate").c_str(), [](std::uint32_t x) { return D::accurate(fixed_input<Input>(x)); }, begin, end);
    measure((name + ".reference").c_str(), [](std::uint32_t x) { return D::reference(fixed_input<Input>(x)); }, begin, end);
}

} // namespace

int main()
{
    measure_class<CosineHemisphere>("CosineHemisphere");
    measure_class<Exponential>("Exponential");
    measure("Exponential.language", [](std::uint32_t x) { return std_exponential(x); }, 0, all);
    measure_class<Gumbel>("Gumbel");
    measure_class<Lognormal>("Lognormal");
    measure_class<Normal>("Normal");
    measure_class<NormalF>("NormalF", 1, all - 128);   // infinite where x * 2^-32 rounds to 0 or 1
    measure_class<NormalPolarScaleClassical>("NormalPolarScaleClassical", 1);   // infinite at zero
    measure_class<NormalPolarScaleModified>("NormalPolarScaleModified", 1);
    measure_class<UniformHemisphere>("UniformHemisphere");
    measure_class<UniformHemisphereF>("UniformHemisphereF");
    measure_class<UniformHemisphereComplementF>("UniformHemisphereComplementF");
    measure_class<UniformSphere>("UniformSphere");
    std::printf("\n}\n");
}
