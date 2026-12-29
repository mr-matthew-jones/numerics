// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// Every function that can be called from CUDA, in kernels of one input and one output each.
//
// This file is compiled in two ways. Neither needs a GPU:
//   - to an object file, with warnings as errors, which checks that the functions compile for a GPU;
//   - to PTX, which tools/cuda/ptx_to_cpp.py translates to C++ for accuracy_test.cpp to run on the CPU. The kernels
//     under MMJ_COMPILE_ONLY are left out there.
#include <array>
#include <cstdint>

#include <mmj/numerics/conversion/fixed_point.hpp>
#include <mmj/numerics/conversion/round_cast.hpp>
#include <mmj/numerics/distribution/accuracy.hpp>
#include <mmj/numerics/distribution/cosine_hemisphere.hpp>
#include <mmj/numerics/distribution/exponential.hpp>
#include <mmj/numerics/distribution/normal.hpp>
#include <mmj/numerics/distribution/normal_polar_scale.hpp>
#include <mmj/numerics/distribution/uniform_hemisphere.hpp>
#include <mmj/numerics/distribution/uniform_sphere.hpp>
#include <mmj/numerics/sampling/directions.hpp>
#include <mmj/numerics/sampling/normal_distribution.hpp>

#include "generator.hpp"

using namespace mmj::numerics;
using namespace mmj::numerics::distribution;
using namespace mmj::numerics::sampling;

#define KERNEL(name, ...)                                                                          \
    extern "C" __global__ void kernel_##name(const std::uint32_t* in, float* out, std::uint32_t n) \
    {                                                                                              \
        const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;                             \
        if (i < n)                                                                                 \
        {                                                                                          \
            const std::uint32_t x = in[i];                                                         \
            out[i] = __VA_ARGS__;                                                                  \
        }                                                                                          \
    }

// The names are matched with the CPU versions in accuracy_test.cpp.
KERNEL(round_down, round_down<float>(x))
KERNEL(round_up, round_up<float>(x))
KERNEL(round_up_signed, round_up<float>(static_cast<std::int32_t>(x)))
KERNEL(round_up_u64, round_up<float>(std::uint64_t{x} * x))
KERNEL(round_truncate_s64, round_truncate<float>(static_cast<std::int64_t>(std::uint64_t{x} * 0x9e37'79b9'7f4a'7c15u)))
KERNEL(round_down_limited, round_down_limited<float, 31>(x >> 1))
KERNEL(fixed_point_unit, fixed_point_cast<float>(x))
KERNEL(fixed_point_full, fixed_point_cast<float, FixedRange::Full>(x))
KERNEL(fixed_point_half, fixed_point_cast<float, FixedRange::Half>(x))
KERNEL(fixed_point_split, fixed_point_cast<float, FixedRange::Split>(x))

KERNEL(CosineHemisphere, CosineHemisphere::accurate(x))
KERNEL(Exponential, Exponential::accurate(x))
KERNEL(Normal_improved, Normal::improved(x))
KERNEL(Normal_accurate, Normal::accurate(x))
KERNEL(NormalF_accurate, NormalF::accurate(static_cast<float>(x) * 0x1p-32f))
KERNEL(NormalPolarScaleClassical, NormalPolarScaleClassical::accurate(x))
KERNEL(NormalPolarScaleModified, NormalPolarScaleModified::accurate(x))
KERNEL(UniformHemisphere, UniformHemisphere::accurate(x))
KERNEL(UniformSphere, UniformSphere::accurate(x))

using InverseCdfF = NormalDistributionSampler<NormalMethod::InverseCdf, float>;
using PolarClassicalF = NormalDistributionSampler<NormalMethod::PolarClassical, float>;
using PolarModifiedF = NormalDistributionSampler<NormalMethod::PolarModified, float>;
using PolarModified = NormalDistributionSampler<NormalMethod::PolarModified>;

KERNEL(CosineHemisphereSampler_x, CosineHemisphereSampler::sample(Generator{x}).x)
KERNEL(CosineHemisphereSampler_z, CosineHemisphereSampler::sample(Generator{x}).z)
KERNEL(UniformHemisphereSampler_x, UniformHemisphereSampler::sample(Generator{x}).x)
KERNEL(UniformSphereSampler_z, UniformSphereSampler::sample(Generator{x}).z)
KERNEL(InverseCdf_float_y, InverseCdfF::sample(Generator{x}).y)
KERNEL(PolarClassical_float_x, PolarClassicalF::sample(Generator{x}).x)
KERNEL(PolarModified_float_x, PolarModifiedF::sample(Generator{x}).x)
KERNEL(PolarModified_double_x, PolarModified::sample(Generator{x}).x)

#ifdef MMJ_COMPILE_ONLY
#define VERSIONS(D)                                                                                \
    KERNEL(D##_standard, D::standard(x))                                                           \
    KERNEL(D##_transform, D::transform(x))                                                         \
    KERNEL(D##_reference, D::reference(x))
VERSIONS(CosineHemisphere)
VERSIONS(Exponential)
VERSIONS(Normal)
VERSIONS(NormalPolarScaleClassical)
VERSIONS(NormalPolarScaleModified)
VERSIONS(UniformHemisphere)
VERSIONS(UniformSphere)
KERNEL(CosineHemisphere_improved, CosineHemisphere::improved(x))
KERNEL(UniformHemisphere_improved, UniformHemisphere::improved(x))
KERNEL(UniformSphere_improved, UniformSphere::improved(x))

#define VERSIONS_F(D)                                                                              \
    KERNEL(D##_standard, D::standard(static_cast<float>(x) * 0x1p-32f))                            \
    KERNEL(D##_transform, D::transform(static_cast<float>(x) * 0x1p-32f))                          \
    KERNEL(D##_reference, D::reference(static_cast<float>(x) * 0x1p-32f))
VERSIONS_F(NormalF)
VERSIONS_F(UniformHemisphereF)
VERSIONS_F(UniformHemisphereComplementF)
KERNEL(UniformHemisphereF_accurate, UniformHemisphereF::accurate(static_cast<float>(x) * 0x1p-32f))
KERNEL(UniformHemisphereComplementF_accurate, UniformHemisphereComplementF::accurate(static_cast<float>(x) * 0x1p-32f))

// The concentric map calls the general sine and cosine, which use a table that the translator does not handle.
KERNEL(ConcentricModified_float, NormalDistributionSampler<NormalMethod::ConcentricModified, float>::sample(Generator{x}).x)
KERNEL(ConcentricModified_double, NormalDistributionSampler<NormalMethod::ConcentricModified>::sample(Generator{x}).x)
KERNEL(ConcentricClassical_float, NormalDistributionSampler<NormalMethod::ConcentricClassical, float>::sample(Generator{x}).x)
KERNEL(ConcentricClassical_double, NormalDistributionSampler<NormalMethod::ConcentricClassical>::sample(Generator{x}).x)
KERNEL(InverseCdf_array, NormalDistributionSampler<>::sample<3>(Generator{x})[2])
KERNEL(evaluate_accurate, evaluate<Exponential, Accuracy::Accurate>(x))
#endif
