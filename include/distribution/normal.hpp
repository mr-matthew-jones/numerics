//
// Created by Matthew Jones on 06/09/2026.
//

#pragma once

#include "../../include/round_cast.hpp"
#include "../../include/fixed_point.hpp"

using namespace mmj; // TODO: remove

// Normal Distribution Polar Method via Marsaglia-Bray
//
// This class returns the radius scale factor to map from
// a point in the unit disc to a normal distribution in the plane.
class NormalPolar
{
public:
    static float standard(uint32_t input)
    {
        auto f = fixed_point_cast<float, range::unit, RoundDirection::Nearest>(input);
        return std::sqrt(-2.0 * std::log(f) / f);
    }

    static float accurate(uint32_t input)
    {
        auto x = fixed_point_cast<float, range::split, RoundDirection::Nearest>(input);
        if (x >= 0.0)
            return std::sqrt(-2.0 * std::log(x) / x);

        float f = x + 1.0;
        return std::sqrt(-2.0 * std::log1p(x) / f);
    }

    static float reference(uint32_t input)
    {
        auto f = fixed_point_cast<double, range::unit, RoundDirection::Nearest>(input);
        return std::sqrt(-2.0 * std::log(f) / f);
    }
};

// Normal Distribution Polar Method via Modified Marsaglia-Bray
//
// This is a modified version that reverses the mapping so that the
// origin is unchanged and the unit circle is mapped to infinite. This preserves
// low-discrepancy or blue noise structure over most of the probability distribution,
// particularly near the origin.
//
// https://observablehq.com/d/477023cce85ca3ee
//
// This class returns the radius scale factor to map from
// a point in the unit disc to a normal distribution in the plane.
class NormalPolarModified
{
public:
    static float standard(uint32_t input)
    {
        auto f = fixed_point_cast<float, range::unit, RoundDirection::Nearest>(input);
        return std::sqrt(-2.0 * std::log(1.0f - f) / f);
    }

    static float accurate(uint32_t input)
    {
        auto x = fixed_point_cast<float, range::split, RoundDirection::Nearest>(input);
        if (x >= 0.0)
            return std::sqrt(-2.0 * std::log1p(-x) / x);

        float f = x + 1.0;
        return std::sqrt(-2.0 * std::log(-x) / f);
    }

    static float reference(uint32_t input)
    {
        auto f = fixed_point_cast<double, range::unit, RoundDirection::Nearest>(input);
        return std::sqrt(-2.0 * std::log(1.0 - f) / f);
    }
};
