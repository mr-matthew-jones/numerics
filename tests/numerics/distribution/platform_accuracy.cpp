// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// Accuracy of the distributions on each platform: x86-64, AVX2 and AVX-512, with and without -ffast-math
// (see cmake/platforms.cmake). Each version is evaluated for every input, in loops the compiler can
// vectorise, and compared with the reference. This file and the reference are built without -ffast-math, so
// infinities and NaNs are counted correctly.
//
// The statistics mean what they do in accuracy_analysis.hpp, which gives more of them for the default
// platform. MMJ_ACCURACY_JSON works here too: each record has a "platform" and a "function".
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "../support/platform_kernels.hpp"
#include <mmj/numerics/distribution/accuracy.hpp>
#include <mmj/numerics/distribution/cosine_hemisphere.hpp>
#include <mmj/numerics/distribution/exponential.hpp>
#include <mmj/numerics/distribution/normal.hpp>
#include <mmj/numerics/distribution/normal_polar_scale.hpp>
#include <mmj/numerics/distribution/uniform_hemisphere.hpp>
#include <mmj/numerics/distribution/uniform_sphere.hpp>

namespace dist = mmj::numerics::distribution;

// MMJ_PLATFORM_LIST(X) is X(name, whether the processor can run it) for each platform; CMake writes it.
#include "platform_list.hpp"

#define MMJ_DECLARE(name, supported) PlatformKernels platform_kernels_##name();
MMJ_PLATFORM_LIST(MMJ_DECLARE)

namespace {

struct Platform {
    std::string name;
    bool supported;
    PlatformKernels kernels;
};

const std::vector<Platform>& platforms()
{
#define MMJ_ENTRY(name, supported) Platform{#name, supported, platform_kernels_##name()},
    static const std::vector<Platform> all{MMJ_PLATFORM_LIST(MMJ_ENTRY)};
    return all;
}

constexpr std::size_t block = 4096;   // inputs at a time
constexpr std::size_t lanes = 4;      // sums kept side by side, so that they can be vectorised

struct Stats {
    std::uint64_t count = 0, exact = 0, unique = 0, infinity = 0, nan = 0;
    double sum_ulp = 0.0, sum_ulp2 = 0.0, max_ulp = 0.0;
    double sum_n_log_n = 0.0;
    float run_value = 0.0f;
    std::uint64_t run_length = 0;

    void flush()
    {
        if (run_length > 1)   // 1 * log2(1) is 0
            sum_n_log_n += n_log_n(run_length);
        run_length = 0;
    }

    // Separate, simple loops, so that the compiler can vectorise most of them. n is at most `block`.
    void add(const float* cand, const float* ref, std::size_t n)
    {
        count += n;
        add_runs(cand, n);

        std::uint32_t equal = 0, not_finite = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            equal += cand[i] == ref[i];
            not_finite += (std::bit_cast<std::uint32_t>(cand[i]) & 0x7f80'0000u) == 0x7f80'0000u;
        }
        exact += equal;

        double ulp[block + lanes];
        for (std::size_t i = 0; i < n; ++i)
            ulp[i] = std::fabs(double(cand[i]) - double(ref[i])) * ulps_per_unit(ref[i]);
        for (std::size_t i = n; i < n + lanes; ++i)
            ulp[i] = 0.0;

        // Whole ulps. Truncating to int32_t is the same as std::floor when it fits, and can be vectorised.
        if (not_finite == 0 && largest(ulp, n) < 0x1p31)
            for (std::size_t i = 0; i < n; ++i)
                ulp[i] = double(static_cast<std::int32_t>(ulp[i]));
        else
            for (std::size_t i = 0; i < n; ++i)
            {
                if (std::isfinite(cand[i]))
                    ulp[i] = std::floor(ulp[i]);
                else
                {
                    ++(std::isnan(cand[i]) ? nan : infinity);
                    ulp[i] = 0.0;
                }
            }
        max_ulp = std::max(max_ulp, largest(ulp, n));

        double sum[lanes] = {}, sum2[lanes] = {};
        for (std::size_t i = 0; i < n; i += lanes)
            for (std::size_t l = 0; l < lanes; ++l)
            {
                sum[l] += ulp[i + l];
                sum2[l] += ulp[i + l] * ulp[i + l];
            }
        for (std::size_t l = 0; l < lanes; ++l)
            sum_ulp += sum[l], sum_ulp2 += sum2[l];
    }

    // The largest of n values. The array is padded with zeros to a whole number of lanes.
    static double largest(const double* v, std::size_t n)
    {
        double m[lanes] = {};
        for (std::size_t i = 0; i < n; i += lanes)
            for (std::size_t l = 0; l < lanes; ++l)
                m[l] = v[i + l] > m[l] ? v[i + l] : m[l];
        return *std::max_element(m, m + lanes);
    }

    // Counts how often each output repeats. The functions are monotonic, or nearly, so equal outputs are together.
    void add_runs(const float* cand, std::size_t n)
    {
        for (std::size_t i = 0; i < n;)
        {
            if (run_length == 0 || cand[i] != run_value)
            {
                flush();
                run_value = cand[i];
                ++unique;
            }
            const std::size_t start = i++;
            while (i < n && cand[i] == run_value)
                ++i;
            run_length += i - start;
        }
    }

    static double n_log_n(std::uint64_t n)
    {
        static const std::vector<double> table = [] {
            std::vector<double> t(1024);
            for (std::size_t i = 1; i < t.size(); ++i)
                t[i] = double(i) * std::log2(double(i));
            return t;
        }();
        return n < table.size() ? table[n] : double(n) * std::log2(double(n));
    }

    // Runs split between threads are counted twice; there are only a few.
    void merge(const Stats& o)
    {
        count += o.count, exact += o.exact, unique += o.unique, infinity += o.infinity, nan += o.nan;
        sum_ulp += o.sum_ulp, sum_ulp2 += o.sum_ulp2, max_ulp = std::max(max_ulp, o.max_ulp);
        sum_n_log_n += o.sum_n_log_n;
    }

    // 1 / ulp(r), as in ulp_distance() in accuracy_analysis.hpp, including 2^24 for r = 0. No reference here
    // gives a subnormal number.
    static double ulps_per_unit(float r)
    {
        const std::uint64_t e = std::bit_cast<std::uint32_t>(r) >> 23 & 0xffu;
        return std::bit_cast<double>((e != 0 ? 150 + 1023 - e : 24 + 1023) << 52);   // 2^(150 - e)
    }
};

void write_json(const std::string& platform, const PlatformKernel& k, const Stats& s)
{
    const char* path = std::getenv("MMJ_ACCURACY_JSON");
    if (path == nullptr || *path == '\0')
        return;
    const double n = double(s.count), finite = n - double(s.infinity) - double(s.nan);
    const double bits = std::log2(n), entropy = bits - s.sum_n_log_n / n;
    char line[1024];
    const int length = std::snprintf(line, sizeof line,
        "{\"platform\":\"%s\",\"function\":\"%s.%s\",\"count\":%" PRIu64 ",\"exact\":%" PRIu64
        ",\"unique\":%" PRIu64 ",\"infinity\":%" PRIu64 ",\"nan\":%" PRIu64
        ",\"entropy_bits\":%.17g,\"quality\":%.17g,\"exactness\":%.17g"
        ",\"ulp\":{\"mean\":%.17g,\"rms\":%.17g,\"max\":%.17g}}\n",
        platform.c_str(), k.distribution, k.version, s.count, s.exact, s.unique, s.infinity, s.nan, entropy,
        100.0 * entropy / bits, 100.0 * double(s.exact) / n, s.sum_ulp / finite, std::sqrt(s.sum_ulp2 / finite),
        s.max_ulp);
    ASSERT_TRUE(length > 0 && length < int(sizeof line));
    if (std::FILE* f = std::fopen(path, "a"))
    {
        std::fwrite(line, 1, std::size_t(length), f);
        std::fclose(f);
    }
}

// Sweeps every version of D on every platform over the inputs [first, last], and checks the accurate one:
// at most max_default whole ulps of error, or max_fast with -ffast-math. The fast bound leaves room for
// other compilers and maths libraries; the errors measured with GCC 13.3 and glibc 2.39 are up to 7.
template <class D>
void sweep(std::string_view distribution, std::uint32_t first, std::uint32_t last, double max_default, double max_fast,
           std::uint64_t max_fast_not_finite = 0)
{
    struct Job {
        const Platform* platform;
        const PlatformKernel* kernel;
        Stats stats;
    };
    std::vector<Job> jobs;
    for (const Platform& p : platforms())
    {
        if (!p.supported)
        {
            std::printf("%s: not supported by this processor, skipped\n", p.name.c_str());
            continue;
        }
        for (const PlatformKernel* k = p.kernels.begin; k != p.kernels.end; ++k)
            if (distribution == k->distribution)
                jobs.push_back({&p, k, {}});
    }

    const std::uint64_t total = std::uint64_t{last} - first + 1;
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::vector<Stats>> stats(threads, std::vector<Stats>(jobs.size()));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            std::vector<float> ref(block), cand(block);
            std::vector<Stats> mine(jobs.size());
            const std::uint64_t end = first + total * (t + 1) / threads;
            for (std::uint64_t x = first + total * t / threads; x < end; x += block)
            {
                const std::size_t n = std::size_t(std::min<std::uint64_t>(block, end - x));
                for (std::size_t i = 0; i < n; ++i)
                    ref[i] = D::reference(std::bit_cast<dist::InputType<D>>(static_cast<std::uint32_t>(x + i)));
                for (std::size_t j = 0; j < jobs.size(); ++j)
                {
                    jobs[j].kernel->evaluate(static_cast<std::uint32_t>(x), n, cand.data());
                    mine[j].add(cand.data(), ref.data(), n);
                }
            }
            for (Stats& s : mine)
                s.flush();
            stats[t] = mine;
        });
    for (auto& th : pool)
        th.join();

    for (std::size_t j = 0; j < jobs.size(); ++j)
    {
        Stats& s = jobs[j].stats;
        for (const auto& mine : stats)
            s.merge(mine[j]);
        const std::string& platform = jobs[j].platform->name;
        const std::string_view version = jobs[j].kernel->version;
        std::printf("%-12s %-9s exact %6.2f%%  mean %10.4f  max %11.0f ulp  inf %" PRIu64 "  nan %" PRIu64 "\n",
                    platform.c_str(), jobs[j].kernel->version, 100.0 * double(s.exact) / double(s.count),
                    s.sum_ulp / double(s.count - s.infinity - s.nan), s.max_ulp, s.infinity, s.nan);
        EXPECT_EQ(s.count, total);
        if (version == "accurate")
        {
            const bool fast = platform.ends_with("_fast");
            EXPECT_LE(s.max_ulp, fast ? max_fast : max_default) << platform;
            EXPECT_LE(s.infinity + s.nan, fast ? max_fast_not_finite : 0u) << platform;
        }
        write_json(platform, *jobs[j].kernel, s);
    }
}

constexpr std::uint32_t max32 = 0xffff'ffffu;
const std::uint32_t one = std::bit_cast<std::uint32_t>(1.0f);

} // namespace

TEST(PlatformAccuracy, CosineHemisphere) { sweep<dist::CosineHemisphere>("CosineHemisphere", 0, max32, 1, 9); }
TEST(PlatformAccuracy, Exponential) { sweep<dist::Exponential>("Exponential", 0, max32, 1, 9); }
TEST(PlatformAccuracy, Normal) { sweep<dist::Normal>("Normal", 0, max32, 1, 9); }
TEST(PlatformAccuracy, NormalPolarScaleClassical) { sweep<dist::NormalPolarScaleClassical>("NormalPolarScaleClassical", 1, max32, 2, 9); }
TEST(PlatformAccuracy, NormalPolarScaleModified) { sweep<dist::NormalPolarScaleModified>("NormalPolarScaleModified", 1, max32, 2, 9); }
TEST(PlatformAccuracy, UniformHemisphere) { sweep<dist::UniformHemisphere>("UniformHemisphere", 0, max32, 1, 9); }
TEST(PlatformAccuracy, UniformHemisphereFloat) { sweep<dist::UniformHemisphereFloat>("UniformHemisphereFloat", 1, one, 1, 9); }
TEST(PlatformAccuracy, UniformHemisphereReverseFloat)
{
    // With -ffast-math the square root is x times an estimate of 1 / sqrt(x), which overflows for subnormal x.
    // There are 2^23 - 1 of those.
    sweep<dist::UniformHemisphereReverseFloat>("UniformHemisphereReverseFloat", 1, one, 1, 9, (1u << 23) - 1);
}
TEST(PlatformAccuracy, UniformSphere) { sweep<dist::UniformSphere>("UniformSphere", 0, max32, 1, 9); }
