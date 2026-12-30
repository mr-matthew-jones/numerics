// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// Compiled once for each platform, with MMJ_PLATFORM set to its name. See platform_kernels.hpp.
#include "platform_kernels.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <iterator>
#include <limits>
#include <random>
#include <type_traits>

#define MMJ_JOIN2(a, b) a##b
#define MMJ_JOIN(a, b) MMJ_JOIN2(a, b)

// Give the library a different namespace in each platform. Otherwise the linker could merge an inline function
// from two platforms and keep either one. The standard headers are included above, before this.
#define mmj MMJ_JOIN(mmj_, MMJ_PLATFORM)

#include <mmj/numerics/transform/accuracy.hpp>
#include <mmj/numerics/transform/cosine_hemisphere.hpp>
#include <mmj/numerics/transform/exponential.hpp>
#include <mmj/numerics/transform/gumbel.hpp>
#include <mmj/numerics/transform/lognormal.hpp>
#include <mmj/numerics/transform/normal.hpp>
#include <mmj/numerics/transform/normal_polar_scale.hpp>
#include <mmj/numerics/transform/uniform_hemisphere.hpp>
#include <mmj/numerics/transform/uniform_sphere.hpp>
#include "fixed_input.hpp"
#include "std_exponential.hpp"

namespace {

using namespace mmj::numerics::transform;

template <class D, Accuracy A>
void evaluate_block(std::uint32_t first, std::size_t n, float* out)
{
    for (std::size_t i = 0; i < n; ++i)
        out[i] = evaluate<D, A>(fixed_input<InputType<D>>(first + static_cast<std::uint32_t>(i)));
}

void std_exponential_block(std::uint32_t first, std::size_t n, float* out)
{
    for (std::size_t i = 0; i < n; ++i)
        out[i] = std_exponential(first + static_cast<std::uint32_t>(i));
}

#define MMJ_KERNEL(D, A) PlatformKernel{#D, to_string(Accuracy::A), evaluate_block<D, Accuracy::A>}

constexpr PlatformKernel kernels[] = {
    MMJ_KERNEL(CosineHemisphere, Standard),
    MMJ_KERNEL(CosineHemisphere, Improved),
    MMJ_KERNEL(CosineHemisphere, Accurate),
    MMJ_KERNEL(Exponential, Standard),
    MMJ_KERNEL(Exponential, Accurate),
    PlatformKernel{"Exponential", "language", std_exponential_block},
    MMJ_KERNEL(Gumbel, Standard),
    MMJ_KERNEL(Gumbel, Accurate),
    MMJ_KERNEL(Lognormal, Standard),
    MMJ_KERNEL(Lognormal, Improved),
    MMJ_KERNEL(Lognormal, Accurate),
    MMJ_KERNEL(Normal, Standard),
    MMJ_KERNEL(Normal, Improved),
    MMJ_KERNEL(Normal, Accurate),
    MMJ_KERNEL(NormalF, Standard),
    MMJ_KERNEL(NormalF, Accurate),
    MMJ_KERNEL(NormalPolarScaleClassical, Standard),
    MMJ_KERNEL(NormalPolarScaleClassical, Accurate),
    MMJ_KERNEL(NormalPolarScaleModified, Standard),
    MMJ_KERNEL(NormalPolarScaleModified, Accurate),
    MMJ_KERNEL(UniformHemisphere, Standard),
    MMJ_KERNEL(UniformHemisphere, Improved),
    MMJ_KERNEL(UniformHemisphere, Accurate),
    MMJ_KERNEL(UniformHemisphereF, Standard),
    MMJ_KERNEL(UniformHemisphereF, Accurate),
    MMJ_KERNEL(UniformHemisphereComplementF, Standard),
    MMJ_KERNEL(UniformHemisphereComplementF, Accurate),
    MMJ_KERNEL(UniformSphere, Standard),
    MMJ_KERNEL(UniformSphere, Improved),
    MMJ_KERNEL(UniformSphere, Accurate),
};

} // namespace

PlatformKernels MMJ_JOIN(platform_kernels_, MMJ_PLATFORM)()
{
    return {std::begin(kernels), std::end(kernels)};
}
