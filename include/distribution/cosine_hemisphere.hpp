//
// Created by Matthew Jones on 06/09/2026.
//

#pragma once

#include "../../include/round_cast.hpp"
#include "../../include/fixed_point.hpp"

using namespace mmj; // TODO: remove

class CosineHemisphere
{
public:
    static float standard(uint32_t input)
    {
        auto f = fixed_point_cast<float>(input);
        return std::sqrt(1.0f - f);
    }

    static float improved(uint32_t input)
    {
        auto f = fixed_point_cast<float>(~input);
        return std::sqrt(f);
    }

    static float accurate(uint32_t input)
    {
        uint64_t x = (1ull << 32) - input;
        auto f = float(x) * 0x1.0p-32f;
        return std::sqrt(f);
    }

    static float reference(uint32_t input)
    {
        auto f = fixed_point_cast<double>(input);
        return std::sqrt(1.0 - f);
    }
};

