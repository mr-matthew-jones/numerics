//
// Created by Matthew Jones on 06/09/2026.
//

#pragma once

#include "../../include/round_cast.hpp"
#include "../../include/fixed_point.hpp"

using namespace mmj; // TODO: remove

class UniformHemisphere
{
public:
    static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, range::unit, RoundDirection::Nearest>(x);
        return std::sqrt(1.0f - u * u);
    }

    static float improved(uint32_t x)
    {
        uint32_t xc = ~x;
        auto uc = fixed_point_cast<float, range::unit, RoundDirection::Nearest>(xc);
        return std::sqrt(uc * (2.0 - uc));
    }

    static float accurate(uint32_t x)
    {
        auto u = uint64_t(x);
        auto p = UINT64_MAX - u * u;

        auto f = float(p) * 0x1p-64;

        float t = std::sqrt(f);
        return t;
    }

    static float reference(uint32_t x)
    {
        auto u = fixed_point_cast<double>(x);
        return std::sqrt(1.0 - u * u);
    }
};

class UniformHemisphereFloat
{
public:
    static float standard(float x)
    {
        return std::sqrt(1.0f - x * x);
    }

    static float accurate(float x)
    {
        return std::sqrt((1.0f + x) * (1.0f - x));
    }

    static float reference(float x)
    {
        double f = x;
        return std::sqrt(1.0 - f * f);
    }
};

class UniformHemisphereReverseFloat
{
public:
    static float standard(float x)
    {
        float f = 1.0f - x;
        return std::sqrt(1.0f - f * f);
    }

    static float accurate(float x)
    {
        return std::sqrt(x * (2.0f - x));
    }

    static float reference(float x)
    {
        double f = x;
        return std::sqrt(f * (2.0 - f));
    }
};
