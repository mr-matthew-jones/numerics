// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2027 Matthew Jones
// Choosing the next word, as a language model does, with the Gumbel-max trick.
//
// A language model gives every word in its vocabulary a score, and the next word is drawn at
// random with probability proportional to exp(score / temperature). A low temperature makes the
// best word more certain, and a high one evens out the odds.
//
// The usual way needs the sum of all the weights, a running total and a search. The Gumbel-max
// trick needs none of them: add an independent standard Gumbel variate to each score / temperature,
// and take the word with the largest sum. It wins with exactly the right probability.
//
// The scores are used as they are, without exp(), so large ones cannot overflow. It takes one pass,
// which can be split between threads, because a maximum can be taken in parts.
//
// There is a bonus: the k largest sums are a draw of k different words, without replacement.
#include <mmj/numerics/sampling/gumbel.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <initializer_list>
#include <functional>
#include <random>
#include <utility>

using mmj::numerics::sampling::GumbelSampler;

// "The cat sat on the ..."
constexpr std::array<const char*, 5> words{"mat", "sofa", "roof", "keyboard", "moon"};
constexpr std::array<float, 5> scores{3.0f, 2.5f, 1.5f, 1.0f, -1.0f};

// The index of a random word.
std::size_t next_word(float temperature, auto& next) {
    std::size_t best = 0;
    float best_key = -INFINITY;
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const float key = scores[i] / temperature + GumbelSampler::canonical(next);
        if (key > best_key) {
            best_key = key;
            best = i;
        }
    }
    return best;
}

int main() {
    std::mt19937 rng(42);
    const int n = 200'000;
    bool ok = true;

    for (float temperature : {0.5f, 1.0f, 2.0f}) {
        std::array<int, words.size()> count{};
        for (int i = 0; i < n; ++i)
            ++count[next_word(temperature, rng)];

        // The known answer: exp(score / temperature), divided by the sum over all the words.
        double total = 0;
        for (float s : scores)
            total += std::exp(s / temperature);
        std::printf("temperature %.1f:", temperature);
        for (std::size_t i = 0; i < words.size(); ++i) {
            const double expected = std::exp(scores[i] / temperature) / total;
            const double drawn = double(count[i]) / n;
            std::printf("  %s %.1f%% (%.1f%%)", words[i], 100 * drawn, 100 * expected);
            ok &= std::abs(drawn - expected) < 5 * std::sqrt(expected * (1 - expected) / n);
        }
        std::printf("\n");
    }

    // Three different words: sort by the sums and keep the first three.
    std::array<std::pair<float, const char*>, words.size()> keys;
    for (std::size_t i = 0; i < words.size(); ++i)
        keys[i] = {scores[i] + GumbelSampler::canonical(rng), words[i]};
    std::ranges::partial_sort(keys, keys.begin() + 3, std::greater{});
    std::printf("three different words: %s, %s, %s\n", keys[0].second, keys[1].second, keys[2].second);

    std::printf("%s\n", ok ? "every word as often as expected" : "wrong: the odds are off");
    return ok ? 0 : 1;                               // this example is also a test
}
