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
#include <mmj/numerics/transform/accuracy.hpp>
#include <mmj/numerics/transform/cosine_hemisphere.hpp>
#include <mmj/numerics/transform/exponential.hpp>
#include <mmj/numerics/transform/gumbel.hpp>
#include <mmj/numerics/transform/lognormal.hpp>
#include <mmj/numerics/transform/normal.hpp>
#include <mmj/numerics/transform/normal_polar_scale.hpp>
#include <mmj/numerics/transform/uniform_hemisphere.hpp>
#include <mmj/numerics/transform/uniform_sphere.hpp>
#include <mmj/numerics/sampling/exponential.hpp>
#include <mmj/numerics/sampling/gumbel.hpp>
#include <mmj/numerics/sampling/lognormal.hpp>
#include <mmj/numerics/sampling/normal.hpp>
#include <mmj/numerics/sampling/sphere.hpp>
#include <mmj/numerics/sampling/weibull.hpp>

#include "generator.hpp"

using namespace mmj::numerics;
using namespace mmj::numerics::transform;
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
KERNEL(Gumbel, Gumbel::accurate(x))
KERNEL(Lognormal_improved, Lognormal::improved(x))
KERNEL(Lognormal_accurate, Lognormal::accurate(x))
KERNEL(Normal_improved, Normal::improved(x))
KERNEL(Normal_accurate, Normal::accurate(x))
KERNEL(NormalF_accurate, NormalF::accurate(static_cast<float>(x) * 0x1p-32f))
KERNEL(NormalPolarScaleClassical, NormalPolarScaleClassical::accurate(x))
KERNEL(NormalPolarScaleModified, NormalPolarScaleModified::accurate(x))
KERNEL(UniformHemisphere, UniformHemisphere::accurate(x))
KERNEL(UniformSphere, UniformSphere::accurate(x))

using InverseCDFF = NormalSampler2D<NormalMethod::InverseCDF, float>;
using PolarClassicalF = NormalSampler2D<NormalMethod::PolarClassical, float>;
using PolarModifiedF = NormalSampler2D<NormalMethod::PolarModified, float>;
using PolarModified = NormalSampler2D<NormalMethod::PolarModified>;

KERNEL(CosineHemisphereSampler_x, CosineHemisphereSampler::sample(Generator{x}).x)
KERNEL(CosineHemisphereSampler_z, CosineHemisphereSampler::sample(Generator{x}).z)
KERNEL(UniformHemisphereSampler_x, UniformHemisphereSampler::sample(Generator{x}).x)
KERNEL(UniformSphereSampler_z, UniformSphereSampler::sample(Generator{x}).z)
KERNEL(InverseCDF_float_y, InverseCDFF::canonical(Generator{x}).y)
KERNEL(PolarClassical_float_x, PolarClassicalF::canonical(Generator{x}).x)
KERNEL(PolarModified_float_x, PolarModifiedF::canonical(Generator{x}).x)
KERNEL(PolarModified_double_x, PolarModified::canonical(Generator{x}).x)
KERNEL(Normal_params_y, (InverseCDFF{100.0f, 2.0f}(Generator{x}).y))
KERNEL(NormalSampler, NormalSampler<float>::canonical(Generator{x}))
KERNEL(NormalSampler_params, (NormalSampler<float>{100.0f, 2.0f}(Generator{x})))
KERNEL(NormalSampler3D_z, NormalSampler3D<float>::canonical(Generator{x}).z)
KERNEL(NormalSampler3D_params_y, (NormalSampler3D<float>{100.0f, 2.0f}(Generator{x}).y))
KERNEL(NormalSampler2D_covariance_y, (InverseCDFF{{0.0f, 100.0f}, Covariance2D{4.0f, 2.0f, 10.0f}}(Generator{x}).y))
KERNEL(NormalSampler3D_covariance_z, (NormalSampler3D<float>{{0.0f, 0.0f, 200.0f}, Covariance3D{4.0f, 2.0f, -6.0f, 10.0f, 9.0f, 50.0f}}(Generator{x}).z))
KERNEL(NormalSampler2D_matrix_y, (InverseCDFF{{0.0f, 100.0f}, LinearTransform2D{1.5f, -2.0f, 3.0f, 0.5f}}(Generator{x}).y))
KERNEL(NormalSampler3D_matrix_z, (NormalSampler3D<float>{{0.0f, 0.0f, 100.0f}, LinearTransform3D{1.5f, -2.0f, 0.25f, 3.0f, 0.5f, -1.0f, -0.75f, 1.25f, 2.0f}}(Generator{x}).z))
KERNEL(GumbelSampler, (GumbelSampler{100.0f, 2.0f}(Generator{x})))
KERNEL(GumbelSampler_params, GumbelSampler{}(Generator{x}, GumbelParams{100.0f, 2.0f}))
KERNEL(LognormalSampler, (LognormalSampler<float>{-1.0f, 0.5f}(Generator{x})))
KERNEL(LognormalSampler_double, (LognormalSampler<>{-1.0f, 0.5f}(Generator{x})))
KERNEL(LognormalSampler_params, LognormalSampler<>{}(Generator{x}, LognormalParams{-1.0f, 0.5f}))
// Only in float: the power in double calls a function of NVIDIA's library, which ptx_to_cpp.py does not translate.
KERNEL(WeibullSampler, (WeibullSampler<float>{1.5f, 4.0f}(Generator{x})))
KERNEL(WeibullSampler_params, WeibullSampler<float>{}(Generator{x}, WeibullParams{1.5f, 4.0f}))
KERNEL(ExponentialSampler, ExponentialSampler{4.0f}(Generator{x}))
KERNEL(ExponentialSampler_params, ExponentialSampler{}(Generator{x}, ExponentialParams{4.0f}))

#ifdef MMJ_COMPILE_ONLY
#define VERSIONS(D)                                                                                \
    KERNEL(D##_standard, D::standard(x))                                                           \
    KERNEL(D##_transform, D::transform(x))                                                         \
    KERNEL(D##_reference, D::reference(x))
VERSIONS(CosineHemisphere)
VERSIONS(Exponential)
VERSIONS(Gumbel)
VERSIONS(Lognormal)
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
KERNEL(ConcentricModified_float, NormalSampler2D<NormalMethod::ConcentricModified, float>::canonical(Generator{x}).x)
KERNEL(ConcentricModified_double, NormalSampler2D<NormalMethod::ConcentricModified>::canonical(Generator{x}).x)
KERNEL(ConcentricClassical_float, NormalSampler2D<NormalMethod::ConcentricClassical, float>::canonical(Generator{x}).x)
KERNEL(ConcentricClassical_double, NormalSampler2D<NormalMethod::ConcentricClassical>::canonical(Generator{x}).x)
KERNEL(InverseCDF_array, NormalSampler2D<>{}.sample<3>(Generator{x})[2].y)
KERNEL(NormalSampler3D_array, NormalSampler3D<>{}.sample<3>(Generator{x})[2].z)
KERNEL(evaluate_accurate, evaluate<Exponential, Accuracy::Accurate>(x))
#endif
