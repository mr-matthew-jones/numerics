// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
#include <gtest/gtest.h>
#include <cmath>

#include "../support/accuracy_analysis.hpp"
#include "../support/std_exponential.hpp"
#include <mmj/numerics/conversion/round_cast.hpp>
#include <mmj/numerics/conversion/fixed_point.hpp>
#include <mmj/numerics/distribution/exponential.hpp>

using namespace mmj::numerics;

TEST(Exponential, Standard)
{
    sweep<distribution::Exponential, distribution::Accuracy::Standard>("Exponential Standard");
}

// std::exponential_distribution, for comparison. Its accuracy is not ours to test, so this only records it.
TEST(Exponential, Language)
{
    analyse_parallel("Exponential Language", std_exponential, distribution::Exponential::reference);
}

TEST(Exponential, Accurate)
{
    auto result = sweep<distribution::Exponential, distribution::Accuracy::Accurate>("Exponential Accurate");

    EXPECT_GT(result.quality, 79.0);
    EXPECT_GT(result.exactness, 73.0);
    EXPECT_LE(result.loss, 6.5);
    EXPECT_LE(result.ulp_err.mean, 0.3);
    EXPECT_LE(result.ulp_err.rms, 0.6);
    EXPECT_LE(result.ulp_err.max, 1.0);
    EXPECT_TRUE(result.finite);
}
