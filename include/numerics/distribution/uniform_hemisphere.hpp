//
// Created by Matthew Jones on 06/09/2026.
//

#pragma once

#include "numerics/round_cast.hpp"
#include "numerics/fixed_point.hpp"

using namespace mmj::numerics; // TODO: remove

class UniformHemisphere
{
public:
    static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float, fixed_range::unit, round_direction::nearest>(x);
        return std::sqrt(1.0f - u * u);
    }

    static float improved(uint32_t x)
    {
        uint32_t xc = ~x;
        auto uc = fixed_point_cast<float, fixed_range::unit, round_direction::nearest>(xc);
        return static_cast<float>(std::sqrt(uc * (2.0 - uc)));
    }

    static float accurate(uint32_t x)
    {
        auto u = uint64_t(x);
        auto p = UINT64_MAX - u * u;

        auto f = float(p) * 0x1p-64;

        float t = static_cast<float>(std::sqrt(f));
        return t;
    }

    static float reference(uint32_t x)
    {
        auto u = fixed_point_cast<double>(x);
        return static_cast<float>(std::sqrt(1.0 - u * u));
    }
};

class UniformHemisphereFloat
{
public:
    static float standard(float u)
    {
        return std::sqrt(1.0f - u * u);
    }

    static float accurate(float u)
    {
        return std::sqrt((1.0f + u) * (1.0f - u));
    }

    static float reference(float u)
    {
        double ud = u;
        return static_cast<float>(std::sqrt(1.0 - ud * ud));
    }
};

class UniformHemisphereReverseFloat
{
public:
    static float standard(float u)
    {
        float uc = 1.0f - u;
        return std::sqrt(1.0f - uc * uc);
    }

    static float accurate(float u)
    {
        return std::sqrt(u * (2.0f - u));
    }

    static float reference(float u)
    {
        double ud = u;
        return static_cast<float>(std::sqrt(ud * (2.0 - ud)));
    }
};
