// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#pragma once

#include <algorithm>
#include <bit>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include <mmj/numerics/distribution/accuracy.hpp>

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

// ---- resolution near the ends of [0, 1) ----
//
// The whole-range entropy is dominated by the middle of the range, where every variant does
// well. These measures look at the two ends separately, where subtracting from one loses
// precision. "Head" is u near 0 and "tail" is u near 1, for u = x / 2^32.
//
// Octaves: head octave j (1 to 31) holds the inputs with u in [2^-(j+1), 2^-j), that is
// x in [2^(31-j), 2^(32-j)). Octave 31 also holds x = 0. Tail octave j is its mirror image under
// x -> ~x, so 1 - u is in (2^-(j+1), 2^-j]. Every input with u < 1/2 is in exactly one head
// octave and every other input in exactly one tail octave, so the octaves cost no extra calls.
//
// Windows: the first and last 2^k inputs, for k = 16, 20 and 24, measured in a separate exact
// pass after the main sweep.
//
// Each octave or window reports the entropy of the candidate's outputs over its inputs, and the
// entropy of the reference's outputs over the same inputs. The reference is correctly rounded,
// so its entropy is what float precision allows there. A candidate can score above the
// reference only by scattering its outputs with error, which is why the exact share is
// reported next to it. As for the whole range, entropy is counted from runs of equal
// consecutive outputs, which is exact for a monotone function. ulp errors here are not rounded.

constexpr int OctaveCount = 31;
constexpr int WindowBits[] = {16, 20, 24};

// 0 to 30 for head octaves 1 to 31, 31 to 61 for tail octaves 1 to 31.
inline int octave_index(uint32_t x)
{
    const bool tail = x >= 0x8000'0000u;
    const uint32_t d = tail ? ~x : x;   // distance from the nearest end, in [0, 2^31)
    const int j = std::clamp(32 - int(std::bit_width(d)), 1, OctaveCount);
    return (tail ? OctaveCount : 0) + (j - 1);
}

// Entropy of a sequence of outputs, counted from runs of equal consecutive values.
struct RunEntropy {
    uint64_t unique = 0;
    double n_log_n = 0.0;
    uint64_t run_length = 0;
    float run_value = 0.0f;

    void add(float v)
    {
        if (run_length != 0 && v == run_value) {
            ++run_length;
            return;
        }
        flush();
        run_value = v;
        run_length = 1;
    }

    void flush()
    {
        if (run_length == 0)
            return;
        const double n = double(run_length);
        n_log_n += n * std::log2(n);
        ++unique;
        run_length = 0;
    }

    double entropy(uint64_t count) const
    {
        if (count == 0)
            return 0.0;
        const double N = double(count);
        return std::log2(N) - n_log_n / N;
    }
};

struct ResolutionStats {
    uint64_t count = 0;
    uint64_t exact = 0;
    double max_ulp = 0.0;
    RunEntropy cand, ref;

    void add(float c, float r, double ulp)
    {
        ++count;
        if (c == r)
            ++exact;
        if (std::isfinite(c) && ulp > max_ulp)
            max_ulp = ulp;
        cand.add(c);
        ref.add(r);
    }

    void flush()
    {
        cand.flush();
        ref.flush();
    }

    // Runs split across two threads' chunks are counted twice; there are only a few such splits.
    void merge(const ResolutionStats& o)
    {
        count += o.count;
        exact += o.exact;
        max_ulp = std::max(max_ulp, o.max_ulp);
        cand.unique += o.cand.unique;
        cand.n_log_n += o.cand.n_log_n;
        ref.unique += o.ref.unique;
        ref.n_log_n += o.ref.n_log_n;
    }
};

// One octave or window, ready to print. key is the octave number j or the window bits k.
struct ResolutionSummary {
    int key = 0;
    uint64_t count = 0;
    uint64_t exact = 0;
    uint64_t unique = 0;
    double domain_bits = 0.0;
    double entropy = 0.0;
    double ref_entropy = 0.0;
    double max_ulp = 0.0;
};

inline ResolutionSummary summarise(int key, const ResolutionStats& s)
{
    ResolutionSummary r;
    r.key = key;
    r.count = s.count;
    r.exact = s.exact;
    r.unique = s.cand.unique;
    r.domain_bits = s.count ? std::log2(double(s.count)) : 0.0;
    r.entropy = s.cand.entropy(s.count);
    r.ref_entropy = s.ref.entropy(s.count);
    r.max_ulp = s.max_ulp;
    return r;
}

struct Resolution {
    std::vector<ResolutionSummary> head_windows, tail_windows;   // by k
    std::vector<ResolutionSummary> head_octaves, tail_octaves;   // by j, octaves with inputs only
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

    Resolution resolution;   // empty unless the input is 0.32 fixed point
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

    std::vector<ResolutionStats> octaves;   // 2 * OctaveCount when measuring resolution
    int octave = -1;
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

        // Infinities and NaNs are counted above and left out of the error statistics, which they would
        // make infinite.
        const bool finite = std::isfinite(cand);

        double abs_err = finite ? std::abs((double)cand - (double)ref) : 0.0;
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

        double ulp_raw = finite ? ulp_distance(cand, ref) : 0.0;
        uint32_t ulp = static_cast<uint32_t>(ulp_raw);
        double ulp_d = static_cast<double>(ulp);

        if (!acc.octaves.empty()) {
            int o = octave_index(x);
            if (o != acc.octave) {
                if (acc.octave >= 0)
                    acc.octaves[size_t(acc.octave)].flush();
                acc.octave = o;
            }
            acc.octaves[size_t(o)].add(cand, ref, ulp_raw);
        }

        acc.sum_ulp += ulp_d;
        acc.sum_ulp2 += ulp_d * ulp_d;
        acc.max_ulp = std::max(acc.max_ulp, ulp_d);

        if (end - i < Speedup) break; // prevent overflow
    }

    if (acc.has_run) {
        double n = (double)acc.run_length;
        acc.sum_n_log_n += n * std::log2(n);
    }

    if (acc.octave >= 0)
        acc.octaves[size_t(acc.octave)].flush();
}

// Exact resolution statistics over the inputs [lo, hi).
template<typename Function1, typename Function2>
ResolutionStats analyse_window(Function1 candidate, Function2 reference, uint64_t lo, uint64_t hi)
{
    ResolutionStats s;
    for (uint64_t i = lo; i < hi; ++i) {
        const uint32_t x = static_cast<uint32_t>(i);
        const float r = reference(x);
        const float c = candidate(x);
        s.add(c, r, ulp_distance(c, r));
    }
    s.flush();
    return s;
}

template<typename Function1, typename Function2>
Resolution measure_resolution(Function1 candidate, Function2 reference, uint32_t begin, uint32_t end,
                              const std::vector<Accumulator>& accs)
{
    Resolution res;
    const uint64_t first = begin, last = uint64_t(end) + 1;   // [first, last)
    for (int k : WindowBits) {
        const uint64_t size = uint64_t(1) << k;
        const uint64_t hlo = first, hhi = std::min(last, size);
        if (hlo < hhi)
            res.head_windows.push_back(summarise(k, analyse_window(candidate, reference, hlo, hhi)));
        const uint64_t tlo = std::max(first, (uint64_t(1) << 32) - size), thi = last;
        if (tlo < thi)
            res.tail_windows.push_back(summarise(k, analyse_window(candidate, reference, tlo, thi)));
    }
    for (int o = 0; o < 2 * OctaveCount; ++o) {
        ResolutionStats total;
        for (const auto& a : accs)
            if (!a.octaves.empty())
                total.merge(a.octaves[size_t(o)]);
        if (total.count == 0)
            continue;
        const int j = o % OctaveCount + 1;
        (o < OctaveCount ? res.head_octaves : res.tail_octaves).push_back(summarise(j, total));
    }
    return res;
}

inline void print_resolution(const Resolution& res)
{
    if (res.head_windows.empty() && res.tail_windows.empty() && res.head_octaves.empty() && res.tail_octaves.empty())
        return;
    printf("Ends              Inputs   Entropy  Reference  Exact     Max ulp\n");
    auto window = [](const char* end, const ResolutionSummary& w) {
        printf("%s 2^%-2d  %10" PRIu64 "  %6.2f    %6.2f   %6.2f%%  %10.3g\n", end, w.key, w.count,
               w.entropy, w.ref_entropy, 100.0 * double(w.exact) / double(w.count), w.max_ulp);
    };
    for (const auto& w : res.head_windows) window("first", w);
    for (const auto& w : res.tail_windows) window("last ", w);
    printf("\n");
    printf("Octave    Head: bits  entropy  reference   Tail: bits  entropy  reference\n");
    for (int j = 1; j <= OctaveCount; ++j) {
        auto find = [j](const std::vector<ResolutionSummary>& v) -> const ResolutionSummary* {
            for (const auto& s : v) if (s.key == j) return &s;
            return nullptr;
        };
        const ResolutionSummary* h = find(res.head_octaves);
        const ResolutionSummary* t = find(res.tail_octaves);
        if (!h && !t)
            continue;
        printf("%3d     ", j);
        if (h) printf("    %6.2f   %6.2f    %6.2f   ", h->domain_bits, h->entropy, h->ref_entropy);
        else   printf("         -        -         -   ");
        if (t) printf("     %6.2f   %6.2f    %6.2f\n", t->domain_bits, t->entropy, t->ref_entropy);
        else   printf("          -        -         -\n");
    }
    printf("\n");
}

// A JSON number, or null when it is not finite.
inline std::string json_number(double v)
{
    if (!std::isfinite(v))
        return "null";
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}

inline std::string json_resolution(const std::vector<ResolutionSummary>& v, const char* key)
{
    std::string out = "[";
    for (const auto& s : v) {
        if (out.size() > 1)
            out += ',';
        char buf[96];
        std::snprintf(buf, sizeof buf, "{\"%s\":%d,\"count\":%" PRIu64 ",\"exact\":%" PRIu64 ",\"unique\":%" PRIu64,
                      key, s.key, s.count, s.exact, s.unique);
        out += buf;
        out += ",\"domain_bits\":" + json_number(s.domain_bits);
        out += ",\"entropy_bits\":" + json_number(s.entropy);
        out += ",\"ref_entropy_bits\":" + json_number(s.ref_entropy);
        out += ",\"ulp_max\":" + json_number(s.max_ulp) + "}";
    }
    return out + "]";
}

// If the environment variable MMJ_ACCURACY_JSON names a file, appends one line of JSON with this
// analysis's statistics to it, for tools/docs/build_docs.py. Each record is one write in append
// mode, so tests running in parallel do not interleave.
inline void write_json_record(const std::string& name, uint32_t begin, uint32_t end,
                              const AnalyseResult& r, double domainBits, double entropy)
{
    const char* path = std::getenv("MMJ_ACCURACY_JSON");
    if (path == nullptr || *path == '\0')
        return;
    char line[2048];
    int n = std::snprintf(line, sizeof line,
        "{\"name\":\"%s\",\"begin\":%" PRIu32 ",\"end\":%" PRIu32 ",\"count\":%" PRIu64
        ",\"exact\":%" PRIu64 ",\"inexact\":%" PRIu64 ",\"unique\":%" PRIu64
        ",\"infinity\":%" PRIu64 ",\"nan\":%" PRIu64
        ",\"domain_bits\":%.17g,\"entropy_bits\":%.17g,\"loss_bits\":%.17g,\"quality\":%.17g,\"exactness\":%.17g"
        ",\"abs\":{\"mean\":%.17g,\"rms\":%.17g,\"max\":%.17g}"
        ",\"rel\":{\"mean\":%.17g,\"rms\":%.17g,\"max\":%.17g}"
        ",\"ulp\":{\"mean\":%.17g,\"rms\":%.17g,\"max\":%.17g}",
        name.c_str(), begin, end, r.count, r.exact, r.inexact, r.unique, r.infinity, r.nan,
        domainBits, entropy, r.loss, r.quality, r.exactness,
        r.abs_err.mean, r.abs_err.rms, r.abs_err.max,
        r.rel_err.mean, r.rel_err.rms, r.rel_err.max,
        r.ulp_err.mean, r.ulp_err.rms, r.ulp_err.max);
    if (n <= 0 || n >= int(sizeof line))
        return;
    std::string record(line, size_t(n));
    const Resolution& res = r.resolution;
    if (!res.head_windows.empty() || !res.tail_windows.empty() || !res.head_octaves.empty() || !res.tail_octaves.empty()) {
        record += ",\"ends\":{\"head\":" + json_resolution(res.head_windows, "k") +
                  ",\"tail\":" + json_resolution(res.tail_windows, "k") + "}";
        record += ",\"octaves\":{\"head\":" + json_resolution(res.head_octaves, "j") +
                  ",\"tail\":" + json_resolution(res.tail_octaves, "j") + "}";
    }
    record += "}\n";
    if (std::FILE* f = std::fopen(path, "a")) {
        std::fwrite(record.data(), 1, record.size(), f);
        std::fclose(f);
    }
}

// ---- main parallel analyse ----
template<typename Function1, typename Function2>
AnalyseResult analyse_parallel(
    std::string name,
    Function1 candidate,
    Function2 reference,
    uint32_t begin = 0,
    uint32_t end   = std::numeric_limits<uint32_t>::max(),
    bool fixed_point_input = true)   // false when x is a float's bit pattern: no head and tail measures
{
    std::cout << name << std::endl;
    printf("\n");

    auto concurrency = std::thread::hardware_concurrency();
    uint32_t num_threads = std::max<uint32_t>(4u, concurrency);
    
    std::vector<std::thread> threads;
    std::vector<Accumulator> accs(num_threads);
    if (fixed_point_input)
        for (auto& a : accs)
            a.octaves.resize(2 * OctaveCount);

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
        const uint64_t finite = result.count - result.infinity - result.nan;
        if (finite == 0) return;
        s.mean = sum / static_cast<double>(finite);
        s.rms  = std::sqrt(sum2 / static_cast<double>(finite));
    };

    finalize(result.abs_err, sum_abs, sum_abs2);
    finalize(result.rel_err, sum_rel, sum_rel2);
    finalize(result.ulp_err, sum_ulp, sum_ulp2);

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

    if (fixed_point_input) {
        result.resolution = measure_resolution(candidate, reference, begin, end, accs);
        print_resolution(result.resolution);
    }

    write_json_record(name, begin, end, result, domainBits, entropy);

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

    return analyse_parallel(name, candidateWrapped, referenceWrapped, floatDenomMinBits, floatOneBits, false);
}

// Sweeps the version A of the distribution class D against its reference: every input from begin
// to end, or every float in (0, 1] for the classes that take a float.
template <class D, mmj::numerics::distribution::Accuracy A>
AnalyseResult sweep(std::string name, uint32_t begin = 0, uint32_t end = 0xffff'ffff)
{
    using namespace mmj::numerics::distribution;
    if constexpr (std::is_same_v<InputType<D>, float>)
        return analyse_parallel_float(name, evaluate<D, A>, evaluate<D, Accuracy::Reference>);
    else
        return analyse_parallel(name, evaluate<D, A>, evaluate<D, Accuracy::Reference>, begin, end);
}
