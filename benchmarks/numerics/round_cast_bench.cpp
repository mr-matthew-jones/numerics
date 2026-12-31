// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2025-2026 Matthew Jones
// round_cast and fixed_point_cast against the alternatives, on Google Benchmark.
//
// Every benchmark converts an array of random inputs and reports the time per element:
//
//   small   4096 elements: inputs and outputs stay in the L1 cache, so this is the cost of the
//           conversion itself, as in a tight loop over a small batch
//   large   4M elements (16-32 MB of input): too big for any cache, as when converting a whole
//           data set, so memory bandwidth limits every variant
//
// Inputs are uniformly random over the whole integer type, so almost every one needs rounding. For
// the limited benchmarks they are uniform over [0, 2^bits) instead.
//
// Metric names (see benchmarks/gbench.hpp):
//
//   round_cast.<variant>.<from>_to_<to>.<size>
//     cast               static_cast, rounding to nearest (the floor for any variant)
//     down, up, truncate round_down, round_up, round_truncate
//     fenv_batch_down/up fesetround once, static_cast every element, restore
//     fenv_each_down/up  fesetround and restore around every element
//   limited.<variant>.<from>b<bits>_to_<to>.<size>
//     cast, down         static_cast and round_down, on the same inputs
//     limited            round_down_limited<to, bits>
//   fixed_point.<range>.<rounding>.<from>_to_<to>.<size>
//     multiply.nearest   static_cast then multiply by 2^-N (can round up to exactly 1.0)
//     unit, full, half, split   fixed_point_cast with that FixedRange, each with the rounding
//                        down, nearest, truncate and up
//
// Before it is timed, every variant other than cast is checked against round_cast's result for
// the same inputs; a benchmark that disagrees reports an error instead of a time.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "gbench.hpp"
#include <mmj/numerics/conversion/fixed_point.hpp>
#include <mmj/numerics/conversion/round_cast.hpp>
#include "support/fenv_baseline.hpp"

using namespace mmj::numerics;
using mmj_bench::state;

namespace {

constexpr std::size_t small_n = 4096;
constexpr std::size_t large_n = std::size_t(1) << 22;

// n random values: over the whole type if bits is 0, else over [0, 2^bits).
template <class Int>
const std::vector<Int>& inputs(std::size_t n, int bits) {
    static std::map<std::pair<std::size_t, int>, std::vector<Int>> cache;
    auto& v = cache[{n, bits}];
    if (v.empty()) {
        std::mt19937_64 rng(0x5eed + n);
        v.resize(n);
        for (auto& x : v) {
            x = static_cast<Int>(rng());
            if (bits != 0) {
                x &= std::numeric_limits<Int>::max() >> (std::numeric_limits<Int>::digits - bits);
            }
        }
    }
    return v;
}

template <class T> constexpr const char* type_name();
template <> constexpr const char* type_name<std::uint32_t>() { return "u32"; }
template <> constexpr const char* type_name<std::int32_t>() { return "i32"; }
template <> constexpr const char* type_name<std::uint64_t>() { return "u64"; }
template <> constexpr const char* type_name<std::int64_t>() { return "i64"; }
template <> constexpr const char* type_name<float>() { return "f32"; }
template <> constexpr const char* type_name<double>() { return "f64"; }

// Times convert(in, out, n) over the inputs for n elements. If `expected` is given, first checks
// that convert gives exactly the same floats. For `bits`, see inputs().
template <class Float, class Int, class Convert, class Expected>
void run(state& s, std::size_t n, Convert convert, Expected expected, int bits = 0) {
    const auto& in = inputs<Int>(n, bits);
    std::vector<Float> out(n);
    if constexpr (!std::is_same_v<Expected, std::nullptr_t>) {
        std::vector<Float> want(n);
        convert(in.data(), out.data(), n);
        expected(in.data(), want.data(), n);
        if (std::memcmp(out.data(), want.data(), n * sizeof(Float)) != 0) {
            s.SkipWithError("result differs from round_cast");
            return;
        }
    }
    for (auto _ : s) {
        convert(in.data(), out.data(), n);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    mmj_bench::per_op_each(s, double(n));
}

template <class Float, class Int, class F>
auto each(F f) {
    return [f](const Int* in, Float* out, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = f(in[i]);
        }
    };
}

const char* size_name(std::size_t n) { return n == small_n ? "small" : "large"; }

template <class Float, class Int>
void register_round_cast() {
    namespace fenv = mmj_bench::fenv;
    const std::string pair = std::string(type_name<Int>()) + "_to_" + type_name<Float>();

    auto cast = each<Float, Int>([](Int x) { return static_cast<Float>(x); });
    auto down = each<Float, Int>([](Int x) { return round_down<Float>(x); });
    auto up = each<Float, Int>([](Int x) { return round_up<Float>(x); });
    auto truncate = each<Float, Int>([](Int x) { return round_truncate<Float>(x); });
    auto fenv_batch = [](fenv::Mode m) {
        return [m](const Int* in, Float* out, std::size_t n) { fenv::cast_batch(in, out, n, m); };
    };
    auto fenv_each = [](fenv::Mode m) {
        return [m](const Int* in, Float* out, std::size_t n) { fenv::cast_each(in, out, n, m); };
    };

    for (std::size_t n : {small_n, large_n}) {
        const std::string tail = "." + pair + "." + size_name(n);
        auto add = [&](const std::string& variant, auto convert, auto expected) {
            mmj_bench::reg("round_cast." + variant + tail, [n, convert, expected](state& s) {
                run<Float, Int>(s, n, convert, expected);
            });
        };
        add("cast", cast, nullptr);
        add("down", down, nullptr);
        add("up", up, nullptr);
        add("truncate", truncate, nullptr);
        add("fenv_batch_down", fenv_batch(fenv::Mode::Down), down);
        add("fenv_batch_up", fenv_batch(fenv::Mode::Up), up);
        add("fenv_each_down", fenv_each(fenv::Mode::Down), down);
        add("fenv_each_up", fenv_each(fenv::Mode::Up), up);
    }
}

template <class Float, class Int, int Bits>
void register_limited() {
    const std::string pair =
        std::string(type_name<Int>()) + "b" + std::to_string(Bits) + "_to_" + type_name<Float>();

    auto cast = each<Float, Int>([](Int x) { return static_cast<Float>(x); });
    auto down = each<Float, Int>([](Int x) { return round_down<Float>(x); });
    auto limited = each<Float, Int>([](Int x) { return round_down_limited<Float, Bits>(x); });

    for (std::size_t n : {small_n, large_n}) {
        const std::string tail = "." + pair + "." + size_name(n);
        auto add = [&](const std::string& variant, auto convert, auto expected) {
            mmj_bench::reg("limited." + variant + tail, [n, convert, expected](state& s) {
                run<Float, Int>(s, n, convert, expected, Bits);
            });
        };
        add("cast", cast, nullptr);
        add("down", down, nullptr);
        add("limited", limited, down);
    }
}

template <class Float, class Fixed>
void register_fixed_point() {
    const std::string pair = std::string(type_name<Fixed>()) + "_to_" + type_name<Float>();
    constexpr Float scale = detail::ScaleFixed<Float, Fixed>::Value;

    auto multiply = each<Float, Fixed>([](Fixed x) { return static_cast<Float>(x) * scale; });

    for (std::size_t n : {small_n, large_n}) {
        const std::string tail = "." + pair + "." + size_name(n);
        auto add = [&](const std::string& variant, auto convert) {
            mmj_bench::reg("fixed_point." + variant + tail, [n, convert](state& s) {
                run<Float, Fixed>(s, n, convert, nullptr);
            });
        };
        add("multiply.nearest", multiply);
        auto add_range = [&]<FixedRange Range>(const std::string& range) {
            auto add_rounding = [&]<RoundDirection Rounding>(const std::string& rounding) {
                add(range + "." + rounding, each<Float, Fixed>([](Fixed x) {
                    return fixed_point_cast<Float, Range, Rounding>(x);
                }));
            };
            add_rounding.template operator()<RoundDirection::Down>("down");
            add_rounding.template operator()<RoundDirection::Nearest>("nearest");
            add_rounding.template operator()<RoundDirection::Truncate>("truncate");
            add_rounding.template operator()<RoundDirection::Up>("up");
        };
        add_range.template operator()<FixedRange::Unit>("unit");
        add_range.template operator()<FixedRange::Full>("full");
        add_range.template operator()<FixedRange::Half>("half");
        add_range.template operator()<FixedRange::Split>("split");
    }
}

}  // namespace

int main(int argc, char** argv) {
    register_round_cast<float, std::uint32_t>();
    register_round_cast<float, std::int32_t>();
    register_round_cast<float, std::uint64_t>();
    register_round_cast<float, std::int64_t>();
    register_round_cast<double, std::uint64_t>();
    register_round_cast<double, std::int64_t>();
    register_limited<float, std::uint32_t, 24>();
    register_limited<float, std::uint32_t, 31>();
    register_limited<float, std::uint64_t, 31>();
    register_limited<float, std::uint64_t, 32>();
    register_limited<double, std::uint64_t, 31>();
    register_limited<double, std::uint64_t, 53>();
    register_fixed_point<float, std::uint32_t>();
    register_fixed_point<double, std::uint64_t>();

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
        return 1;
    }
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
