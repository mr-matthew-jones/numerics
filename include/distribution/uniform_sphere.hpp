//
// Created by Matthew Jones on 06/09/2026.
//

#pragma once

#include "../../include/round_cast.hpp"
#include "../../include/fixed_point.hpp"

using namespace mmj; // TODO: remove

inline float sqr(float x) { return x * x; }
inline double sqr(double x) { return x * x; }

class UniformSphere
{
public:
    static float standard(uint32_t input)
    {
        auto f = fixed_point_cast<float>(input);
        auto cosTheta = 1.0f - 2.0f * f;
        auto sinTheta = std::sqrt(1.0f - sqr(cosTheta));
        return sinTheta;
    }

    static float improved(uint32_t input)
    {
        auto f = fixed_point_cast<float, range::split>(input);
        f = std::abs(f);
        float t = 2.0f * std::sqrt(f * (1.0f - f));
        return t;
    }

    static float accurate(uint32_t u)
    {
        auto i = int32_t(u - 0x80000000);
        auto s = int64_t(i);

        auto v = int64_t(1ull << 62) - s * s;
        auto f = float(v) * 0x1p-62;

        float t = std::sqrt(f);
        return t;
    }

    static float reference(uint32_t input)
    {
        auto f = fixed_point_cast<double>(input);
        auto cosTheta = 1.0 - 2.0 * f;
        auto sinTheta = std::sqrt(1.0 - sqr(cosTheta));
        return sinTheta;
    }
};
