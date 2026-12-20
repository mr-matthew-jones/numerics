//
// Created by Matthew Jones on 06/09/2026.
//

#pragma once

#include "numerics/round_cast.hpp"
#include "numerics/fixed_point.hpp"

namespace mmj::numerics::distribution {

// Normal Distribution Polar Method via Marsaglia-Bray
//
// This class returns the radius scale factor to map from
// a point in the unit disc to a normal distribution in the plane.
class normal_polar
{
public:
    static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, fixed_range::unit, round_direction::nearest>(x);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u) / u));
    }

    static float accurate(uint32_t x)
    {
        auto s = fixed_point_cast<float, fixed_range::split, round_direction::nearest>(x);
        if (s >= 0.0)
            return static_cast<float>(std::sqrt(-2.0 * std::log(s) / s));

        float u = static_cast<float>(s + 1.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log1p(s) / u));
    }

    static float reference(uint32_t x)
    {
        auto u = fixed_point_cast<double, fixed_range::unit, round_direction::nearest>(x);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u) / u));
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
// a point in the unit disc to the corresponding point
// in the normal distribution in the plane.
class normal_polar_modified
{
public:
    static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, fixed_range::unit, round_direction::nearest>(x);
        return static_cast<float>(std::sqrt(-2.0 * std::log(1.0f - u) / u));
    }

    static float accurate(uint32_t x)
    {
        auto s = fixed_point_cast<float, fixed_range::split, round_direction::nearest>(x);
        if (s >= 0.0)
            return static_cast<float>(std::sqrt(-2.0 * std::log1p(-s) / s));

        float u = static_cast<float>(s + 1.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log(-s) / u));
    }

    static float reference(uint32_t x)
    {
        auto u = fixed_point_cast<double, fixed_range::unit, round_direction::nearest>(x);
        return static_cast<float>(std::sqrt(-2.0 * std::log(1.0 - u) / u));
    }
};

} // namespace mmj::numerics::distribution
