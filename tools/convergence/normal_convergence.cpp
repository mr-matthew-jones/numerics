// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
//
// Measures every normal method on every test signal, and writes the results to stdout as JSON.
// tools/convergence/run_convergence.py builds and runs this, and draws the charts in docs/convergence.md.
//
//     mmj_numerics_convergence [sequence...]      only these of OpenQMC's sequences, such as Sobol or Lattice
//
// - errors: for each sequence, the RMS error of the mean of 2^4, 2^5, ... 2^14 samples, over 1024 randomisations,
//   with its standard error.
// - random: the same for independent random points, for scale.
// - blurred: how much error is left when an image with 16 samples per pixel is blurred, which is what blue noise
//   between pixels improves.
// - times: ns for one normal pair, in float, with each sequence and with a fast random generator.
// - points: one blue noise set after each method, and the smallest and median distance between
//   neighbours near the mode.
//
// Only the times vary between runs.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "../../tests/numerics/support/normal_methods.hpp"
#include "../../tests/numerics/support/normal_signals.hpp"

using namespace normal_methods;
using namespace normal_signals;

namespace {

constexpr int kFirst = 4, kLast = 14, kCounts = kLast - kFirst + 1, kRandomisations = 1024;

// Runs body(i) for every i below n, on all threads.
template <class Body>
void parallel_for(int n, Body body)
{
    std::atomic<int> next{0};
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < std::max(1u, std::thread::hardware_concurrency()); ++t)
        threads.emplace_back([&] {
            for (int i; (i = next++) < n;)
                body(i);
        });
    for (std::thread& t : threads)
        t.join();
}

template <class Method, class Points>
void print_errors(const char* name)
{
    using Errors = std::array<std::array<double, kCounts>, kSignals.size()>;
    std::vector<Errors> squared(kRandomisations);
    parallel_for(kRandomisations, [&](int i) {
        Points next(i);
        const View v = view(i);
        std::array<double, kSignals.size()> sum{};
        for (int n = 1, k = 0; n <= (1 << kLast); ++n)
        {
            const NormalVariates g = Method::sample(next);
            for (std::size_t s = 0; s < kSignals.size(); ++s)
                sum[s] += kSignals[s].f(double(g.x), double(g.y), v);
            if (n < (1 << (kFirst + k)))
                continue;
            for (std::size_t s = 0; s < kSignals.size(); ++s)
            {
                const double e = sum[s] / n - kSignals[s].exact(v);
                squared[std::size_t(i)][s][std::size_t(k)] = e * e;
            }
            ++k;
        }
    });
    std::printf("  \"%s\": {", name);
    for (std::size_t s = 0; s < kSignals.size(); ++s)
    {
        std::printf("%s\n   \"%s\": [", s ? "," : "", kSignals[s].name);
        for (std::size_t k = 0; k < kCounts; ++k)
        {
            double mean = 0, spread = 0;
            for (const Errors& e : squared)
                mean += e[s][k] / kRandomisations;
            for (const Errors& e : squared)
                spread += (e[s][k] - mean) * (e[s][k] - mean) / (kRandomisations - 1);
            // The standard error of the mean square, carried through the square root.
            const double rms = std::sqrt(mean);
            std::printf("%s[%.4g, %.2g]", k ? ", " : "", rms, std::sqrt(spread / kRandomisations) / (2 * rms));
        }
        std::printf("]");
    }
    std::printf("}");
}

// The RMS error left after a Gaussian blur with a standard deviation of 2 pixels, for an image of the same signal in
// every pixel. Written for each signal, as the errors are.
template <class Method, class Points>
void print_blurred(const char* name)
{
    constexpr int side = 128, samples = 16, radius = 6, images = 4;
    std::printf("  \"%s\": {", name);
    // Every image has its own view of the signals, and its own part of the sequence's 256 x 256 pixels.
    std::array<std::array<double, kSignals.size()>, images> total{};
    parallel_for(images, [&](int image) {
        const View v = view(image * 257);
        std::vector<std::array<double, kSignals.size()>> error(side * side);
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x)
            {
                Points next(x + image % 2 * side, y + image / 2 * side);
                auto& e = error[std::size_t(y * side + x)];
                for (int i = 0; i < samples; ++i)
                {
                    const NormalVariates g = Method::sample(next);
                    for (std::size_t s = 0; s < kSignals.size(); ++s)
                        e[s] += kSignals[s].f(double(g.x), double(g.y), v) / samples;
                }
                for (std::size_t s = 0; s < kSignals.size(); ++s)
                    e[s] -= kSignals[s].exact(v);
            }
        for (int y = radius; y < side - radius; ++y)
            for (int x = radius; x < side - radius; ++x)
            {
                std::array<double, kSignals.size()> sum{};
                double weight = 0;
                for (int j = -radius; j <= radius; ++j)
                    for (int i = -radius; i <= radius; ++i)
                    {
                        const double w = std::exp(-(i * i + j * j) / 8.0);
                        weight += w;
                        for (std::size_t s = 0; s < kSignals.size(); ++s)
                            sum[s] += w * error[std::size_t((y + j) * side + x + i)][s];
                    }
                for (std::size_t s = 0; s < kSignals.size(); ++s)
                    total[std::size_t(image)][s] += (sum[s] / weight) * (sum[s] / weight);
            }
    });
    for (std::size_t s = 0; s < kSignals.size(); ++s)
    {
        double mean = 0;
        for (const auto& t : total)
            mean += t[s] / (images * (side - 2 * radius) * (side - 2 * radius));
        std::printf("%s\"%s\": %.4g", s ? ", " : "", kSignals[s].name, std::sqrt(mean));
    }
    std::printf("}");
}

struct SplitMix
{
    std::uint64_t state = 1;
    std::uint64_t bits()
    {
        std::uint64_t z = state += 0x9e37'79b9'7f4a'7c15u;
        z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9u;
        z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebu;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(bits() >> 11) * 0x1p-53; }
    Pair operator()()
    {
        const std::uint64_t z = bits();
        return {static_cast<std::uint32_t>(z >> 32), static_cast<std::uint32_t>(z)};
    }
};

volatile float sink;

// The best of many short runs, which is the least disturbed by other work on the machine.
template <class Method, class Generator>
double time_ns(Generator make)
{
    constexpr int pairs = 1 << 14;
    double best = 1e9;
    for (int run = 0; run < 200; ++run)
    {
        auto next = make(run);
        float sum = 0;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < pairs; ++i)
        {
            const NormalVariates g = Method::sample(next);
            sum += g.x + g.y;
        }
        const std::chrono::duration<double, std::nano> elapsed = std::chrono::steady_clock::now() - start;
        sink = sum;
        best = std::min(best, elapsed.count() / pairs);
    }
    return best;
}

// Blue noise with a known minimum distance, by dart throwing: random points in the unit square, each kept only if
// it is at least `distance` from every point kept before, with the square's opposite edges joined.
std::vector<Pair> blue_noise(double distance)
{
    std::vector<std::array<double, 2>> kept;
    const int cells = int(1 / distance);  // at least `distance` wide, so neighbours are in the next cell
    std::vector<std::vector<std::size_t>> grid(std::size_t(cells * cells));
    SplitMix random{99};
    for (int attempt = 0; attempt < 1'000'000; ++attempt)
    {
        const std::array<double, 2> p{random.uniform(), random.uniform()};
        const int cx = int(p[0] * cells), cy = int(p[1] * cells);
        bool clear = true;
        for (int dy = -1; dy <= 1 && clear; ++dy)
            for (int dx = -1; dx <= 1 && clear; ++dx)
                for (const std::size_t k : grid[std::size_t((cy + dy + cells) % cells * cells + (cx + dx + cells) % cells)])
                {
                    double x = std::abs(p[0] - kept[k][0]), y = std::abs(p[1] - kept[k][1]);
                    x = std::min(x, 1 - x);
                    y = std::min(y, 1 - y);
                    clear = clear && x * x + y * y >= distance * distance;
                }
        if (!clear)
            continue;
        grid[std::size_t(cy * cells + cx)].push_back(kept.size());
        kept.push_back(p);
    }
    std::vector<Pair> points;
    for (const auto& p : kept)
        points.push_back({static_cast<std::uint32_t>(p[0] * 0x1p32), static_cast<std::uint32_t>(p[1] * 0x1p32)});
    return points;
}

struct Rejected {};

template <class Method>
void print_points(const char* name, const std::vector<Pair>& input)
{
    std::vector<NormalVariates> output;
    for (const Pair& p : input)
        try
        {
            // A second call means that the method rejected the point.
            output.push_back(Method::sample([&, calls = 0]() mutable { return calls++ ? throw Rejected{} : p; }));
        }
        catch (const Rejected&)
        {
        }

    // The distance to the nearest neighbour, for the points within 0.5σ of the mode, in units of the average
    // spacing there: 1 / √density.
    std::vector<double> distance;
    for (std::size_t i = 0; i < output.size(); ++i)
    {
        const double x = output[i].x, y = output[i].y, r2 = x * x + y * y;
        if (r2 > 0.25)
            continue;
        double nearest = 1e9;
        for (std::size_t j = 0; j < output.size(); ++j)
            if (j != i)
                nearest = std::min(nearest, std::hypot(double(output[j].x) - x, double(output[j].y) - y));
        distance.push_back(nearest * std::sqrt(double(output.size()) * std::exp(-r2 / 2) / (2 * std::numbers::pi)));
    }
    std::sort(distance.begin(), distance.end());
    std::printf("  \"%s\": {\"count\": %zu, \"nearest_min\": %.2f, \"nearest_median\": %.2f, \"xy\": [", name, output.size(),
                distance.front(), distance[distance.size() / 2]);
    for (std::size_t i = 0; i < output.size(); ++i)
        std::printf("%s%.3f,%.3f", i ? "," : "", double(output[i].x), double(output[i].y));
    std::printf("]}");
}

} // namespace

int main(int argc, char** argv)
{
    const auto wanted = [&](const char* name) {
        return argc < 2 || std::any_of(argv + 1, argv + argc, [&](const char* a) { return std::string_view(a) == name; });
    };
    // Calls body<Method, Points>(method name) for each method, within an object for each wanted sequence.
    const auto each = [&](auto body) {
        const char* outer = "\n";
        for_each_sequence([&](const char* sequence, auto type) {
            if (!wanted(sequence))
                return;
            std::printf("%s \"%s\": {", std::exchange(outer, ",\n"), sequence);
            const char* inner = "\n";
            for_each_method([&](const char* name, auto method) {
                std::printf("%s", std::exchange(inner, ",\n"));
                body(name, method, type);
            });
            std::printf("}");
        });
    };

    std::printf("{\n \"first_log2\": %d,\n \"randomisations\": %d,\n \"signals\": [", kFirst, kRandomisations);
    const char* favours[] = {"neither", "axis", "centre"};
    for (std::size_t s = 0; s < kSignals.size(); ++s)
        std::printf("%s\n  {\"name\": \"%s\", \"formula\": \"%s\", \"favours\": \"%s\"}", s ? "," : "", kSignals[s].name,
                    kSignals[s].formula, favours[int(kSignals[s].favours)]);

    // Before the errors, while the other cores are idle.
    std::printf("],\n \"times\": {");
    each([]<class Method, class Type>(const char* name, Method, Type) {
        std::printf("  \"%s\": %.1f", name, time_ns<Method>([](int run) { return typename Type::Type(run); }));
    });
    std::printf("},\n \"random_times\": {");
    const char* separator = "\n";
    for_each_method([&](const char* name, auto method) {
        std::printf("%s  \"%s\": %.1f", std::exchange(separator, ",\n"), name,
                    time_ns<decltype(method)>([](int run) { return SplitMix{std::uint64_t(run)}; }));
    });

    std::printf("},\n \"errors\": {");
    each([]<class Method, class Type>(const char* name, Method, Type) { print_errors<Method, typename Type::Type>(name); });
    std::printf("},\n \"random\": {\n");
    print_errors<Library<NormalMethod::InverseCdf>, Random>("errors");
    std::printf(",\n");
    print_blurred<Library<NormalMethod::InverseCdf>, Random>("blurred");
    std::printf("},\n \"blurred\": {");
    each([]<class Method, class Type>(const char* name, Method, Type) { print_blurred<Method, typename Type::Type>(name); });

    std::printf("},\n \"points\": {");
    separator = "\n";
    const std::vector<Pair> input = blue_noise(0.016);
    for_each_method([&](const char* name, auto method) {
        std::printf("%s", std::exchange(separator, ",\n"));
        print_points<decltype(method)>(name, input);
    });
    std::printf("}\n}\n");
}
