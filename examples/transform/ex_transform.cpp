// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2027 Matthew Jones
#include <mmj/numerics/transform/cosine_hemisphere.hpp>
#include <mmj/numerics/transform/exponential.hpp>
#include <mmj/numerics/transform/gumbel.hpp>
#include <mmj/numerics/transform/lognormal.hpp>
#include <mmj/numerics/transform/normal.hpp>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
using namespace mmj::numerics::transform;

int main() {
    // A transform is the distribution alone, without a generator: one 32-bit value x in, which
    // stands for u = x / 2^32, and one variate of the standard distribution out.
    std::printf("     u   normal  lognormal  exponential  Gumbel  cos(theta)\n");
    for (std::uint32_t x : {0x2000'0000u, 0x8000'0000u, 0xe000'0000u})
        std::printf("%6.3f  %7.3f  %9.3f  %11.3f  %6.3f  %10.3f\n", x / 4294967296.0,
                    Normal::transform(x), Lognormal::transform(x), Exponential::transform(x),
                    Gumbel::transform(x), CosineHemisphere::transform(x));

    // transform() is the recommended version. The others can be called by name: the textbook
    // formula, and a reference in double.
    const std::uint32_t x = 123;                     // near the end of the range, the hard part
    std::printf("exponential of %u: standard %.9g, transform %.9g, reference %.9g\n", x,
                Exponential::standard(x), Exponential::transform(x), Exponential::reference(x));
}
