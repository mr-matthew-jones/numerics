// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2027 Matthew Jones
// The price of a stock option, and why the structure of the random numbers matters.
//
// A call option is the right to buy a share at a fixed price, the strike, on a fixed day. It pays
// the difference if the share is then worth more, and nothing otherwise. In the Black-Scholes
// model the share's price on that day is lognormal, so the option is worth the average payoff
// over many lognormal prices, discounted for the interest until then.
//
// The program works out that average twice, from the same number of prices:
//
//   - Independent: every price comes from its own random number.
//   - Stratified: the range of the random numbers is cut into as many equal slices as there are
//     prices, and each slice gives one number, at a random place inside it.
//
// LognormalSampler turns each number into one price, and a larger number into a larger price. So
// evenly spread numbers give evenly spread prices, with no gaps or clumps, and the error is
// over a hundred times smaller. A method that rejects some of its numbers, or that mixes several of
// them into one result, would lose some of that.
#include <mmj/numerics/sampling/lognormal.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using mmj::numerics::sampling::LognormalSampler;

constexpr double price_now = 100, strike = 105, interest = 0.05, volatility = 0.2, years = 1;

// The discounted average payoff of 2^16 prices, whose random numbers come from `next`.
constexpr int log2_count = 16;
double option_price(auto&& next) {
    // The logarithm of the final price is normal, with this mean and standard deviation.
    const double mean = std::log(price_now) + (interest - volatility * volatility / 2) * years;
    const double stddev = volatility * std::sqrt(years);
    const LognormalSampler<> final_price{float(mean), float(stddev)};

    std::vector<float> prices(std::size_t(1) << log2_count);
    final_price.sample(prices, next);                            // all of them at once

    double payoff = 0;
    for (float p : prices)
        payoff += std::max(p - strike, 0.0);
    return std::exp(-interest * years) * payoff / double(prices.size());
}

// The known answer: the Black-Scholes formula.
double black_scholes() {
    const auto cdf = [](double z) { return std::erfc(-z / std::sqrt(2.0)) / 2; };
    const double s = volatility * std::sqrt(years);
    const double d = (std::log(price_now / strike) + interest * years) / s;
    return price_now * cdf(d + s / 2) - strike * std::exp(-interest * years) * cdf(d - s / 2);
}

int main() {
    std::mt19937 rng(42);

    const double independent = option_price(rng);

    // The slice number goes in the top 16 bits, and a random place inside it in the other 16.
    std::uint32_t slice = 0;
    const double stratified = option_price([&] {
        return (slice++ << (32 - log2_count)) | static_cast<std::uint32_t>(rng() >> log2_count);
    });

    const double expected = black_scholes();
    std::printf("Black-Scholes formula: %.5f\n", expected);
    std::printf("independent numbers:   %.5f, error %.5f\n", independent, std::abs(independent - expected));
    std::printf("stratified numbers:    %.5f, error %.5f\n", stratified, std::abs(stratified - expected));

    // The standard error is about 0.05 for independent numbers. (This example is also a test.)
    const bool ok = std::abs(independent - expected) < 0.25 && std::abs(stratified - expected) < 0.002;
    if (!ok)
        std::printf("wrong: too far from the formula\n");
    return ok ? 0 : 1;
}
