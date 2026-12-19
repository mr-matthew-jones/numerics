//
// Created by Matthew Jones on 06/09/2026.
//

#pragma once

#include "numerics/round_cast.hpp"
#include "numerics/fixed_point.hpp"

namespace mmj::numerics::distribution {

class cosine_hemisphere
{
public:
    static float standard(uint32_t x)
    {
        auto u = fixed_point_cast<float>(x);
        return std::sqrt(1.0f - u);
    }

    static float improved(uint32_t x)
    {
        uint32_t xc = ~x;
        auto uc = fixed_point_cast<float>(xc);
        return std::sqrt(uc);
    }

    static float accurate(uint32_t x)
    {
        uint64_t xc = (1ull << 32) - x;
        auto uc = float(xc) * 0x1.0p-32f;
        return std::sqrt(uc);
    }

    static float reference(uint32_t x)
    {
        auto u = fixed_point_cast<double>(x);
        return static_cast<float>(std::sqrt(1.0 - u));
    }
};

} // namespace mmj::numerics::distribution
