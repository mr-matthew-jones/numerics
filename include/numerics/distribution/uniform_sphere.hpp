//
// Created by Matthew Jones on 06/09/2026.
//

#pragma once

#include "numerics/round_cast.hpp"
#include "numerics/fixed_point.hpp"

namespace mmj::numerics::distribution {

namespace detail {
inline float sqr(float x) { return x * x; }
inline double sqr(double x) { return x * x; }
} // namespace detail

class uniform_sphere
{
public:
    static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float>(x);
        auto cos = 1.0f - 2.0f * u;
        auto sin = std::sqrt(1.0f - detail::sqr(cos));
        return sin;
    }

    static float improved(uint32_t x)
    {
        auto s = fixed_point_cast<float, fixed_range::split>(x);
        auto a = std::abs(s);
        float sin = 2.0f * std::sqrt(a * (1.0f - a));
        return sin;
    }

    static float accurate(uint32_t x)
    {
        auto i = int32_t(x - 0x80000000);
        auto s = int64_t(i);

        auto v = int64_t(1ull << 62) - s * s;
        auto f = float(v) * 0x1p-62;

        float t = static_cast<float>(std::sqrt(f));
        return t;
    }

    static float reference(uint32_t x)
    {
        auto u = fixed_point_cast<double>(x);
        auto cos = 1.0 - 2.0 * u;
        auto sin = std::sqrt(1.0 - detail::sqr(cos));
        return static_cast<float>(sin);
    }
};

} // namespace mmj::numerics::distribution
