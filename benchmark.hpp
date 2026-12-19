
#pragma once

#include <algorithm>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using Function = float (*)(uint32_t);

// Broken: attempt to skip inputs for faster preview statistics
constexpr size_t Speedup = 1;

static inline double ulp_distance(float a, float b)
{
    double difference = double(a) - double(b);
    int exp;
    std::frexp(b, &exp);

    auto ulps = std::ldexp(difference, 24 - exp);
    return std::fabs(ulps);
}

#include <cstdint>
#include <cmath>
#include <limits>
#include <bit>
#include <thread>
#include <vector>
#include <algorithm>

using Function = float (*)(uint32_t);
using FunctionFloat = float (*)(float);

struct ErrorStats {
    double mean = 0.0;
    double rms  = 0.0;
    double max  = 0.0;
};

struct AnalyseResult {
    uint64_t count = 0;

    uint64_t unique = 0;
    uint64_t exact  = 0;
    uint64_t inexact = 0;
    uint64_t infinity = 0;
    uint64_t nan = 0;
    uint64_t inexact_min = 0xffffffff;
    uint64_t inexact_max = 0x00000000;
    
    double loss = 0.0;
    double quality = 0.0;
    double exactness = 0.0;
    bool finite = false;

    ErrorStats abs_err;
    ErrorStats rel_err;
    ErrorStats ulp_err;
};

// ---- internal accumulators (per-thread) ----
struct Accumulator {
    uint64_t count = 0;
    uint64_t unique = 0;
    uint64_t exact = 0;
    uint64_t infinity = 0;
    uint64_t nan = 0;
    uint64_t inexact_min = 0xffffffff;
    uint64_t inexact_max = 0x00000000;

    double sum_abs = 0.0, sum_abs2 = 0.0;
    double sum_rel = 0.0, sum_rel2 = 0.0;
    double sum_ulp = 0.0, sum_ulp2 = 0.0;

    double sum_n_log_n = 0.0;

    uint64_t run_length = 0;
    float run_value = 0.0f;
    bool has_run = false;

    double max_abs = 0.0;
    double max_rel = 0.0;
    double max_ulp = 0.0;

    float first = 0.0f;
    float last  = 0.0f;
    bool has_value = false;
};

// ---- worker ----
template<typename Function1, typename Function2>
static void worker(
    Function1 candidate,
    Function2 reference,
    uint32_t begin,
    uint32_t end,
    Accumulator& acc
) {
    float prev = 0.0f;
    bool first = true;

    for (uint64_t i = begin; i <= end; i += Speedup) {
        uint32_t x = static_cast<uint32_t>(i);

        float ref = reference(x);
        float cand = candidate(x);

        if (!acc.has_value) {
            acc.first = cand;
            acc.has_value = true;
        }
        acc.last = cand;

        acc.count++;

        if (first || cand != prev) {
            acc.unique++;
            prev = cand;
            first = false;
        }

        if (!acc.has_run) {
            acc.run_value = cand;
            acc.run_length = 1;
            acc.has_run = true;
        } else if (cand == acc.run_value) {
            acc.run_length++;
        } else {
            // finalize previous run
            double n = (double)acc.run_length;
            acc.sum_n_log_n += n * std::log2(n);

            // start new run
            acc.run_value = cand;
            acc.run_length = 1;
        }

        if (cand == ref) {
            acc.exact++;
        } else {
            acc.inexact_min = std::min(acc.inexact_min, i);
            acc.inexact_max = std::max(acc.inexact_max, i);
        }

        if (std::isinf(cand))
        {
            acc.infinity++;
        }

        if (std::isnan(cand))
        {
            acc.nan++;
        }

        double abs_err = std::abs((double)cand - (double)ref);
        acc.sum_abs += abs_err;
        acc.sum_abs2 += abs_err * abs_err;
        acc.max_abs = std::max(acc.max_abs, abs_err);

        double rel_err = 0.0;
        if (ref != 0.0f) {
            rel_err = abs_err / std::abs((double)ref);
        }
        acc.sum_rel += rel_err;
        acc.sum_rel2 += rel_err * rel_err;
        acc.max_rel = std::max(acc.max_rel, rel_err);

        uint32_t ulp = static_cast<uint32_t>(ulp_distance(cand, ref));
        double ulp_d = static_cast<double>(ulp);

        acc.sum_ulp += ulp_d;
        acc.sum_ulp2 += ulp_d * ulp_d;
        acc.max_ulp = std::max(acc.max_ulp, ulp_d);

        if (end - i <= Speedup) break; // prevent overflow
    }

    if (acc.has_run) {
        double n = (double)acc.run_length;
        acc.sum_n_log_n += n * std::log2(n);
    }
}

template <typename Func>
double parallel_benchmark(uint64_t begin, uint64_t end, Func candidate, size_t concurrency)
{
    const uint64_t count = end - begin + 1;

    if (concurrency == 0)
            concurrency = 1; // fallback

    uint64_t chunkSize = count / concurrency;
    uint64_t remainder = count % concurrency;

    std::vector<std::thread> threads;
    std::vector<float> partialSums(concurrency, 0.0f);

    auto startTime = std::chrono::steady_clock::now();

    uint64_t current = begin;

    for (unsigned t = 0; t < concurrency; ++t)
    {
        uint64_t chunkBegin = current;
        uint64_t chunkEnd = chunkBegin + chunkSize - 1;

        if (t < remainder) {
            chunkEnd += 1; // distribute remainder
        }

        current = chunkEnd + 1;

        threads.emplace_back([&, t, chunkBegin, chunkEnd]() {
            float localDummy = 0.0f;

            for (uint64_t i = chunkBegin; i <= chunkEnd; ++i)
            {
                uint32_t x = static_cast<uint32_t>(i);
                auto value = candidate(x);
                localDummy += value;
            }

            partialSums[t] = localDummy;
        });
    }

    for (auto& th : threads) {
        th.join();
    }

    float dummy = std::accumulate(partialSums.begin(), partialSums.end(), 0.0f);
    if (dummy == 0.0f)
    {
        return 0.0;
    }

    auto endTime = std::chrono::steady_clock::now();

    std::chrono::duration<double, std::nano> duration = endTime - startTime;
    duration /= static_cast<double>(count);

    return duration.count();
}

// ---- main parallel analyse ----
template<typename Function1, typename Function2>
AnalyseResult analyse_parallel(
    std::string name,
    Function1 candidate,
    Function2 reference,
    uint32_t begin = 0,
    uint32_t end   = std::numeric_limits<uint32_t>::max())
{
    std::cout << name << std::endl;
    printf("\n");

    auto concurrency = std::thread::hardware_concurrency();
    uint32_t num_threads = std::max<uint32_t>(4u, concurrency);
    
    std::vector<std::thread> threads;
    std::vector<Accumulator> accs(num_threads);

    uint64_t total = (uint64_t)end - begin + 1;

    uint64_t start = begin;

    for (uint32_t t = 0; t < num_threads; ++t) {
        uint32_t s = static_cast<uint32_t>(start + (t + 0) * total / num_threads);
        uint32_t e = static_cast<uint32_t>(start + (t + 1) * total / num_threads);
        uint32_t size = e - s;

        if (size > 0)
        {
            threads.emplace_back(
                worker<Function1, Function2>,
                candidate,
                reference,
                s,
                e - 1,
                std::ref(accs[t])
            );
        }
    }

    for (auto& th : threads) th.join();

    // ---- reduction ----
    AnalyseResult result{};

    double sum_abs = 0.0, sum_abs2 = 0.0;
    double sum_rel = 0.0, sum_rel2 = 0.0;
    double sum_ulp = 0.0, sum_ulp2 = 0.0;

    float prev_last = 0.0f;
    bool first_block = true;

    double total_sum_n_log_n = 0.0;

    for (uint32_t t = 0; t < num_threads; ++t) {
        const auto& a = accs[t];

        result.count += a.count;
        result.exact += a.exact;

        sum_abs += a.sum_abs;
        sum_abs2 += a.sum_abs2;
        sum_rel += a.sum_rel;
        sum_rel2 += a.sum_rel2;
        sum_ulp += a.sum_ulp;
        sum_ulp2 += a.sum_ulp2;

        result.abs_err.max = std::max(result.abs_err.max, a.max_abs);
        result.rel_err.max = std::max(result.rel_err.max, a.max_rel);
        result.ulp_err.max = std::max(result.ulp_err.max, a.max_ulp);

        result.infinity += a.infinity;
        result.nan += a.nan;

        result.inexact_min = std::min(result.inexact_min, a.inexact_min);
        result.inexact_max = std::max(result.inexact_max, a.inexact_max);

        // Fix unique across boundaries
        if (a.count > 0) {
            result.unique += a.unique;

            if (!first_block && a.first == prev_last) {
                result.unique--; // adjust overlap
            }

            prev_last = a.last;
            first_block = false;
        }

        total_sum_n_log_n += a.sum_n_log_n;
    }

    result.inexact = result.count - result.exact;

    auto finalize = [&](ErrorStats& s, double sum, double sum2) {
        if (result.count == 0) return;
        s.mean = sum / static_cast<double>(result.count);
        s.rms  = std::sqrt(sum2 / static_cast<double>(result.count));
    };

    finalize(result.abs_err, sum_abs, sum_abs2);
    finalize(result.rel_err, sum_rel, sum_rel2);
    finalize(result.ulp_err, sum_ulp, sum_ulp2);

    auto performanceSerial = parallel_benchmark(begin, end, candidate, 1);
    auto performanceParallel = parallel_benchmark(begin, end, candidate, concurrency);

    double N = (double)result.count;
    double domainBits = std::log2(N);
    double entropy = domainBits - (total_sum_n_log_n / N);
    double loss = domainBits - entropy;

    // Quality: fraction of input samples producing distinct output values,
    // measuring preservation of function resolution and resistance to quantisation.
    double quality = entropy / domainBits;

    result.loss = loss;
    result.quality = 100.0 * quality;
    result.exactness = 100.0 * double(result.exact) / double(result.count);
    result.finite = result.infinity == 0 && result.nan == 0;

    printf("Count          %10" PRIu64 "  %09" PRIx64 "₁₆\n", result.count, result.count);
    printf("Exact          %10" PRIu64 "  %09" PRIx64 "₁₆      %6.2f%%\n", result.exact, result.exact, 100.0 * result.exact / result.count);
    printf("Inexact        %10" PRIu64 "  %09" PRIx64 "₁₆      %6.2f%%\n", result.inexact, result.inexact, 100.0 * result.inexact / result.count);
    printf("Unique         %10" PRIu64 "  %09" PRIx64 "₁₆      %6.2f%%\n", result.unique, result.unique, 100.0 * result.unique / result.count);
    printf("Infinity       %10" PRIu64 "  %09" PRIx64 "₁₆      %6.2f%%\n", result.infinity, result.infinity, 100.0 * result.infinity / result.count);
    printf("NaN            %10" PRIu64 "  %09" PRIx64 "₁₆      %6.2f%%\n", result.nan, result.nan, 100.0 * result.nan / result.count);
    printf("\n");
    printf("Domain         %5.2f bits\n", domainBits);
    printf("Entropy        %5.2f bits\n", entropy);
    printf("Loss           %5.2f bits\n", loss);
    printf("Quality        %5.2f%%\n", 100.0 * quality);
    printf("\n");

    printf("                  Mean         RMS          Max\n");
    printf("Absolute      %-12.9f %-12.9f %-12.9f\n",
        result.abs_err.mean,
        result.abs_err.rms,
        result.abs_err.max);

    printf("Relative      %-12.9f %-12.9f %-12.9f\n",
        result.rel_err.mean,
        result.rel_err.rms,
        result.rel_err.max);

    printf("Units (ulp)   %-12.9f %-12.9f %-12.9f\n",
        result.ulp_err.mean,
        result.ulp_err.rms,
        result.ulp_err.max);

    if (result.inexact > 0)
    {
        printf("\n");
        printf("Inexact Range %09" PRIx64 "₁₆  %09" PRIx64 "₁₆\n", result.inexact_min, result.inexact_max);
    }

    printf("\n");
    std::cout << "Duration (Serial)    " << std::fixed << std::setprecision(3) << performanceSerial << " ns" << std::endl;
    std::cout << "Duration (Parallel)  " << std::fixed << std::setprecision(3) << performanceParallel * concurrency << " ns" << std::endl;
    std::cout << "Concurrency          " << concurrency << std::endl;

    printf("\n");

    if (result.inexact == 0)
    {
        printf("The function is exact\n");
    }
    else
    {
        printf("The function is approximate with max error of %.3f ulp\n", result.ulp_err.max);
    }

    printf("------------------------------------------------------------------\n");

    return result;
}

inline AnalyseResult analyse_parallel_float(
    std::string name,
    FunctionFloat candidate,
    FunctionFloat reference)
{
    float denorm = std::numeric_limits<float>::denorm_min();
    auto floatDenomMinBits = std::bit_cast<uint32_t>(denorm);
    auto floatOneBits = std::bit_cast<uint32_t>(+1.0f);

    auto candidateWrapped = [candidate](uint32_t i)
    {
        auto f = std::bit_cast<float>(i);
        return candidate(f);
    };

    auto referenceWrapped = [reference](uint32_t i)
    {
        auto f = std::bit_cast<float>(i);
        return reference(f);
    };

    return analyse_parallel(name, candidateWrapped, referenceWrapped, floatDenomMinBits, floatOneBits);
}
