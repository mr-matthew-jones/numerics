//
// Created by Matthew Jones on 06/09/2026.
//

#pragma once

#include "../../include/round_cast.hpp"
#include "../../include/fixed_point.hpp"

using namespace mmj; // TODO: remove

class Exponential
{
public:
    static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, range::unit, RoundDirection::Down>(x);
        return -std::log(1.0f - u);
    }

    static float accurate(uint32_t x)
    {
        auto s = fixed_point_cast<float, range::split, RoundDirection::Nearest>(x);
        if (s >= 0.0)
            return -std::log1p(-s);
        else
            return -std::log(-s);
    }

    static float reference(uint32_t x)
    {
        auto u = fixed_point_cast<double, range::unit, RoundDirection::Nearest>(x);
        return static_cast<float>(-std::log(1.0 - u));
    }
};
