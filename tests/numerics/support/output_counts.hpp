// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// Counts how many inputs of a function give each float, to measure the entropy of its output. It is exact for any
// function, including one that comes back to a value later, and any number of threads can add to it.
#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

class OutputCounts {
public:
    // Adds values from one thread. Equal neighbours are added together, which avoids most of the atomic operations.
    class Adder {
    public:
        explicit Adder(OutputCounts& counts) : counts_(counts) {}
        Adder(const Adder&) = delete;
        Adder& operator=(const Adder&) = delete;
        ~Adder() { flush(); }

        void add(float value)
        {
            const std::uint32_t k = key(value);
            if (k != key_) {
                flush();
                key_ = k;
            }
            ++length_;
        }

    private:
        void flush()
        {
            if (length_ != 0)
                counts_.at(key_).fetch_add(length_, std::memory_order_relaxed);
            length_ = 0;
        }

        OutputCounts& counts_;
        std::uint32_t key_ = 0, length_ = 0;
    };

    struct Summary {
        std::uint64_t count = 0;      // all values added
        std::uint64_t distinct = 0;   // different values among them
        double entropy = 0.0;         // of the values, in bits
    };

    // Call this when every Adder is gone.
    Summary summarise() const
    {
        Summary s;
        double n_log_n = 0.0;
        for (const auto& block : blocks_)
            if (block)
                for (std::size_t i = 0; i < kBlock; ++i)
                    if (const std::uint32_t n = block[i].load(std::memory_order_relaxed); n != 0) {
                        s.count += n;
                        ++s.distinct;
                        n_log_n += double(n) * std::log2(double(n));
                    }
        if (s.count != 0)
            s.entropy = std::log2(double(s.count)) - n_log_n / double(s.count);
        return s;
    }

private:
    // One block of counters, 32 MB, for each sign and exponent that occurs.
    static constexpr std::size_t kBlock = std::size_t{1} << 23, kBlocks = 512;

    // The bits of the value, with -0 as 0 and every NaN as the same one.
    static std::uint32_t key(float value)
    {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(value), magnitude = bits & 0x7fff'ffffu;
        return magnitude == 0 ? 0 : magnitude > 0x7f80'0000u ? 0x7fc0'0000u : bits;
    }

    std::atomic<std::uint32_t>& at(std::uint32_t k)
    {
        const std::size_t b = k / kBlock;
        std::call_once(made_[b], [&] { blocks_[b] = std::make_unique<std::atomic<std::uint32_t>[]>(kBlock); });
        return blocks_[b][k % kBlock];
    }

    std::unique_ptr<std::atomic<std::uint32_t>[]> blocks_[kBlocks];
    std::once_flag made_[kBlocks];
};
