#include <gtest/gtest.h>
#include <cmath>

#include "../support/accuracy_analysis.hpp"
#include "numerics/conversion/round_cast.hpp"
#include "numerics/conversion/fixed_point.hpp"
#include "numerics/distribution/exponential.hpp"

using namespace mmj::numerics;

TEST(Exponential, Standard)
{
    analyse_parallel("Exponential Standard", distribution::exponential::standard, distribution::exponential::reference);
}

TEST(Exponential, Accurate)
{
    auto result = analyse_parallel("Exponential Accurate", distribution::exponential::accurate, distribution::exponential::reference);

    EXPECT_GT(result.quality, 79.0);
    EXPECT_GT(result.exactness, 73.0);
    EXPECT_LE(result.loss, 6.5);
    EXPECT_LE(result.ulp_err.mean, 0.3);
    EXPECT_LE(result.ulp_err.rms, 0.6);
    EXPECT_LE(result.ulp_err.max, 2.0);
    EXPECT_TRUE(result.finite);
}
