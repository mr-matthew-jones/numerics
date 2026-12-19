//
// Created by Matthew Jones on 06/09/2026.
//

#pragma once

#include "numerics/round_cast.hpp"
#include "numerics/fixed_point.hpp"

namespace mmj::numerics::distribution {

class exponential
{
public:
    static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, fixed_range::unit, round_direction::down>(x);
        return -std::log(1.0f - u);
    }

    static float accurate(uint32_t x)
    {
        auto s = fixed_point_cast<float, fixed_range::split, round_direction::nearest>(x);
        if (s >= 0.0)
            return -std::log1p(-s);
        else
            return -std::log(-s);
    }

    static float reference(uint32_t x)
    {
        auto u = fixed_point_cast<double, fixed_range::unit, round_direction::nearest>(x);
        return static_cast<float>(-std::log(1.0 - u));
    }
};

} // namespace mmj::numerics::distribution
