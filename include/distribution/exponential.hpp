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
    static float standard(uint32_t input)
    {
        auto f = fixed_point_cast<float, range::unit, RoundDirection::Down>(input);
        return -std::log(1.0f - f);
    }

    static float accurate(uint32_t input)
    {
        auto f = fixed_point_cast<float, range::split, RoundDirection::Nearest>(input);
        if (f >= 0.0)
            return -std::log1p(-f);
        else
            return -std::log(-f);
    }

    static float reference(uint32_t input)
    {
        auto f = fixed_point_cast<double, range::unit, RoundDirection::Nearest>(input);
        return -std::log(1.0 - f);
    }
};
