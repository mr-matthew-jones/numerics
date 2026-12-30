// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// Accuracy of the samplers on each platform (see cmake/platforms.cmake), in each way that the benchmarks time them.
// A sampler takes 64 random bits, too many to try them all, so this uses 2^26 random points. Each component of
// each result is compared with the exact one, computed in long double and rounded to float.
//
// The polar methods get points inside the disc only, so that every kernel gives one result for each pair. With
// MMJ_ACCURACY_JSON set, each record has a "platform" and a "sampler".
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "../support/sampler_kernels.hpp"
#include <mmj/numerics/transform/gumbel.hpp>
#include <mmj/numerics/transform/lognormal.hpp>
#include <mmj/numerics/transform/normal.hpp>

// MMJ_PLATFORM_LIST(X) is X(name, whether the processor can run it) for each platform; CMake writes it.
#include "platform_list.hpp"

#define MMJ_DECLARE(name, supported) SamplerKernels sampler_kernels_##name();
MMJ_PLATFORM_LIST(MMJ_DECLARE)

namespace {

static_assert(std::numeric_limits<long double>::digits >= 64, "the exact results need x87 or quad long double");

using Real = long double;

constexpr std::size_t block = 4096;
constexpr std::uint64_t total = std::uint64_t{1} << 26;
constexpr float discarded = 1e30f;   // see std_normal() in sampler_kernels.cpp

struct Stats {
    std::uint64_t count = 0, infinity = 0, nan = 0;
    double sum_ulp = 0.0, max_ulp = 0.0;

    void add(const float* cand, const float* exact, std::size_t n)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            if (cand[i] == discarded)
                continue;
            ++count;
            if (cand[i] == exact[i])
                continue;
            if (!std::isfinite(cand[i]))
            {
                ++(std::isnan(cand[i]) ? nan : infinity);
                continue;
            }
            int e;
            std::frexp(exact[i], &e);
            // Whole ulps of the exact result, as in accuracy_analysis.hpp.
            const double ulp = std::floor(std::ldexp(std::fabs(double(cand[i]) - double(exact[i])), 24 - e));
            sum_ulp += ulp;
            max_ulp = std::max(max_ulp, ulp);
        }
    }

    void merge(const Stats& o)
    {
        count += o.count, infinity += o.infinity, nan += o.nan;
        sum_ulp += o.sum_ulp, max_ulp = std::max(max_ulp, o.max_ulp);
    }
};

// The scale of the polar methods, sqrt(-2 ln v / u), for v = u (classical) or 1 - u, from u and 1 - u, both exact.
Real polar_scale(Real u, Real u_bar, bool classical)
{
    const Real v = classical ? u : u_bar, v_bar = classical ? u_bar : u;
    const Real log_v = v < 0.5L ? std::log(v) : std::log1p(-v_bar);
    return std::sqrt(-2 * log_v / u);
}

// The exact result for one pair, rounded once. Returns how many components it has.
//
// It must not be inlined: GCC 13 at -O3 then gets the first three cases wrong in the loop over every kind below.
#if defined(__GNUC__)
[[gnu::noinline]]
#endif
std::size_t exact_result(SamplerResult result, SamplePair pair, float* out)
{
    const auto xi = static_cast<std::int32_t>(pair.a ^ 0x8000'0000u), yi = static_cast<std::int32_t>(pair.b ^ 0x8000'0000u);
    auto store = [out](std::initializer_list<Real> v) {
        std::size_t n = 0;
        for (Real c : v)
            out[n++] = static_cast<float>(c);
        return n;
    };

    if (result == SamplerResult::InverseCDF)   // its relative error is about 1e-16
    {
        using mmj::numerics::transform::Normal;
        out[0] = Normal::reference(pair.a), out[1] = Normal::reference(pair.b);
        return 2;
    }
    if (result == SamplerResult::Lognormal)
    {
        using mmj::numerics::transform::Lognormal;
        out[0] = Lognormal::reference(pair.a), out[1] = Lognormal::reference(pair.b);
        return 2;
    }
    if (result == SamplerResult::Gumbel)
    {
        using mmj::numerics::transform::Gumbel;
        out[0] = Gumbel::reference(pair.a), out[1] = Gumbel::reference(pair.b);
        return 2;
    }
    if (result == SamplerResult::Exponential || result == SamplerResult::Weibull || result == SamplerResult::StdGumbel)
    {
        const Real a = -std::log1p(-Real(pair.a) * 0x1p-32L), b = -std::log1p(-Real(pair.b) * 0x1p-32L);
        if (result == SamplerResult::Exponential)
            return store({a, b});
        if (result == SamplerResult::StdGumbel)
            return store({-std::log(a), -std::log(b)});
        const Real exponent = 1 / Real(1.5L);   // weibull_shape in sampler_versions.hpp
        return store({std::pow(a, exponent), std::pow(b, exponent)});
    }
    if (result == SamplerResult::ConcentricClassical || result == SamplerResult::ConcentricModified)
    {
        const Real a = (Real(xi) + 0.5L) * 0x1p-31L, b = (Real(yi) + 0.5L) * 0x1p-31L;
        const bool wide = std::abs(a) >= std::abs(b);
        const Real p = wide ? a : b, q = wide ? b : a;
        const Real phi = std::numbers::pi_v<Real> / 4 * (q / p);
        const Real k = polar_scale(p * p, (1 - p) * (1 + p), result == SamplerResult::ConcentricClassical);
        const Real along = p * std::cos(phi) * k, across = p * std::sin(phi) * k;
        return wide ? store({along, across}) : store({across, along});
    }

    const std::uint64_t r2 = std::uint64_t(std::int64_t{xi} * xi) + std::uint64_t(std::int64_t{yi} * yi);
    constexpr std::uint64_t one = std::uint64_t{1} << 62;
    const Real x = Real(xi) * 0x1p-31L, y = Real(yi) * 0x1p-31L;
    const Real u = Real(r2) * 0x1p-62L, u_bar = Real(one - r2) * 0x1p-62L;
    switch (result)
    {
    case SamplerResult::CosineHemisphere: return store({x, y, std::sqrt(u_bar)});
    case SamplerResult::UniformHemisphere:
    {
        const Real k = std::sqrt(1 + u_bar);
        return store({x * k, y * k, u_bar});
    }
    case SamplerResult::UniformSphere:
    {
        const Real k = 2 * std::sqrt(u_bar);
        return store({x * k, y * k, Real(std::int64_t(one) - 2 * std::int64_t(r2)) * 0x1p-62L});
    }
    case SamplerResult::StdNormal:
    {
        const Real k = polar_scale(u, u_bar, true);
        return store({y * k, x * k});
    }
    case SamplerResult::StdLognormal:
    {
        const Real k = polar_scale(u, u_bar, true);
        return store({std::exp(y * k), std::exp(x * k)});
    }
    default:
    {
        const Real k = polar_scale(u, u_bar, result == SamplerResult::PolarClassical);
        return store({x * k, y * k});
    }
    }
}

// The pairs of one block, always the same for the same block. Only pairs inside the disc, and not its centre.
void draw(std::uint64_t index, SamplePair* pairs)
{
    std::uint64_t state = (index + 1) * 0xd134'2543'de82'ef95ull;
    for (std::size_t i = 0; i < block;)
    {
        std::uint64_t z = (state += 0x9e37'79b9'7f4a'7c15ull);   // SplitMix64
        z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
        z ^= z >> 31;
        const SamplePair p{static_cast<std::uint32_t>(z), static_cast<std::uint32_t>(z >> 32)};
        const std::int64_t x = static_cast<std::int32_t>(p.a ^ 0x8000'0000u), y = static_cast<std::int32_t>(p.b ^ 0x8000'0000u);
        const std::uint64_t r2 = std::uint64_t(x * x) + std::uint64_t(y * y);
        if (r2 != 0 && r2 < std::uint64_t{1} << 62)
            pairs[i++] = p;
    }
}

void write_json(const std::string& platform, const SamplerKernel& k, const Stats& s)
{
    const char* path = std::getenv("MMJ_ACCURACY_JSON");
    if (path == nullptr || *path == '\0')
        return;
    if (std::FILE* f = std::fopen(path, "a"))
    {
        std::fprintf(f, "{\"platform\":\"%s\",\"sampler\":\"%s\",\"count\":%" PRIu64 ",\"infinity\":%" PRIu64
                        ",\"nan\":%" PRIu64 ",\"ulp\":{\"mean\":%.6g,\"max\":%.17g}}\n",
                     platform.c_str(), k.name, s.count, s.infinity, s.nan,
                     s.sum_ulp / double(s.count - s.infinity - s.nan), s.max_ulp);
        std::fclose(f);
    }
}

} // namespace

TEST(PlatformAccuracy, Samplers)
{
    struct Job {
        std::string platform;
        const SamplerKernel* kernel;
    };
    std::vector<Job> jobs;
#define MMJ_ADD(name, supported)                                                                            \
    if (supported)                                                                                          \
    {                                                                                                       \
        const SamplerKernels k = sampler_kernels_##name();                                                  \
        for (const SamplerKernel* i = k.begin; i != k.end; ++i)                                             \
            jobs.push_back({#name, i});                                                                     \
    }                                                                                                       \
    else                                                                                                    \
        std::printf("%s: not supported by this processor, skipped\n", #name);
    MMJ_PLATFORM_LIST(MMJ_ADD)

    constexpr std::size_t kinds = std::size_t(SamplerResult::StdNormal) + 1;
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::vector<Stats>> stats(threads, std::vector<Stats>(jobs.size()));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            std::vector<SamplePair> pairs(block);
            std::vector<float> cand(3 * block);
            std::array<std::vector<float>, kinds> exact;
            for (auto& e : exact)
                e.resize(3 * block);
            std::array<std::size_t, kinds> size{};
            for (std::uint64_t b = t; b < total / block; b += threads)
            {
                draw(b, pairs.data());
                for (std::size_t kind = 0; kind < kinds; ++kind)
                {
                    size[kind] = 0;
                    for (const SamplePair& p : pairs)
                        size[kind] += exact_result(SamplerResult(kind), p, &exact[kind][size[kind]]);
                }
                for (std::size_t j = 0; j < jobs.size(); ++j)
                {
                    const auto kind = std::size_t(jobs[j].kernel->result);
                    jobs[j].kernel->evaluate(pairs.data(), block, cand.data());
                    stats[t][j].add(cand.data(), exact[kind].data(), size[kind]);
                }
            }
        });
    for (auto& th : pool)
        th.join();

    for (std::size_t j = 0; j < jobs.size(); ++j)
    {
        Stats s;
        for (const auto& mine : stats)
            s.merge(mine[j]);
        const std::string_view name = jobs[j].kernel->name;
        std::printf("%-12s %-60s mean %10.4f  max %9.0f ulp  inf %" PRIu64 "  nan %" PRIu64 "\n",
                    jobs[j].platform.c_str(), jobs[j].kernel->name, s.sum_ulp / double(s.count - s.infinity - s.nan),
                    s.max_ulp, s.infinity, s.nan);
        // The library's own samplers: accurate and reference. The bounds leave room for other compilers and maths
        // libraries. A concentric point is stored to 2^-31, so a component near 0 can be many ulp off, and only its mean is checked.
        const bool fast = jobs[j].platform.ends_with("_fast"), reference = name.find(".reference.") != name.npos;
        if (reference || name.find(".accurate.") != name.npos)
        {
            EXPECT_EQ(s.infinity + s.nan, 0u) << jobs[j].platform << ' ' << name;
            // In float, the exponential magnifies the error of the normal variate.
            const bool magnified = name.starts_with("Lognormal");
            // The Weibull variate starts from an exponential one in float, whatever its own type.
            const bool rounded_twice = fast && name.starts_with("Weibull");
            if (name.find("Concentric") == name.npos)
                EXPECT_LE(s.max_ulp, reference && !rounded_twice ? 2 : magnified ? 30 : fast ? 12 : 7) << jobs[j].platform << ' ' << name;
            else
                EXPECT_LE(s.sum_ulp / double(s.count), 1.5) << jobs[j].platform << ' ' << name;
        }
        write_json(jobs[j].platform, *jobs[j].kernel, s);
    }
}
