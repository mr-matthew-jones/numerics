// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// Runs the instructions that nvcc generated for a GPU, translated to C++ by tools/cuda/ptx_to_cpp.py, and checks their
// accuracy. This is not a test on a GPU: see that file for what can differ.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

#include <mmj/numerics/conversion/fixed_point.hpp>
#include <mmj/numerics/conversion/round_cast.hpp>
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

namespace {

// ---- What the translated code uses ----------------------------------------------------------------

/// A register holds the bits of a value of any type, as in PTX.
template <class T>
T get(std::uint64_t r)
{
    T v;
    std::memcpy(&v, &r, sizeof v);
    return v;
}

template <class T>
void put(std::uint64_t& r, T v)
{
    r = 0;
    std::memcpy(&r, &v, sizeof v);
}

template <class T, class Bits>
T from_bits(Bits bits)
{
    return std::bit_cast<T>(bits);
}

/// Shifts in PTX may be by the width of the type or more, which is undefined in C++.
template <class T>
T shift_left(T v, std::uint32_t by)
{
    return by >= 8 * sizeof(T) ? T(0) : static_cast<T>(v << by);
}

template <class T>
T shift_right(T v, std::uint32_t by)
{
    return static_cast<T>(v >> std::min<std::uint32_t>(by, 8 * sizeof(T) - 1));   // enough here: only used in range
}

/// These give a result with the low 32 bits clear, which the code then refines.
double clear_low(double v) { return std::bit_cast<double>(std::bit_cast<std::uint64_t>(v) & 0xffff'ffff'0000'0000u); }
[[maybe_unused]] double rcp_approx(double v) { return clear_low(1.0 / v); }
[[maybe_unused]] double rsqrt_approx(double v) { return clear_low(1.0 / std::sqrt(v)); }

/// In float they are the end result, so they are correctly rounded.
[[maybe_unused]] float rcp_approx(float v) { return 1.0f / v; }
[[maybe_unused]] float ex2_approx(float v) { return static_cast<float>(std::exp2(static_cast<double>(v))); }

/// Clamped to [0, 1]. A NaN gives 0.
[[maybe_unused]] float saturate(float v) { return v > 0.0f ? std::min(v, 1.0f) : 0.0f; }

/// a b + c, rounded down.
[[maybe_unused]] float fma_down(float a, float b, float c)
{
    const float nearest = std::fma(a, b, c);
    const bool above = std::fma(double{a}, double{b}, double{c} - double{nearest}) < 0.0;
    return above ? std::nextafter(nearest, -INFINITY) : nearest;
}

struct PtxKernel
{
    const char* name;
    float (*run)(std::uint32_t);
};

#include "ptx_kernels.inc"

// ---- The checks -------------------------------------------------------------------------------------

using namespace mmj::numerics;
using namespace mmj::numerics::transform;
using namespace mmj::numerics::sampling;

/// Position in the sequence of all floats, so that a difference is an error in ulp.
std::int64_t position(float v)
{
    const auto bits = std::bit_cast<std::int32_t>(v);
    return bits < 0 ? -std::int64_t{bits & 0x7fff'ffff} : bits;
}

struct Expected
{
    float (*value)(std::uint32_t); ///< What the kernel should return.
    std::int64_t max_ulp;          ///< The largest error allowed.
};

template <NormalMethod Method, class Real>
using Sampler = NormalSampler2D<Method, Real>;

const std::map<std::string, Expected> expected = {
    // Conversions are exact, so the GPU must give the same float as the CPU.
    {"round_down", {[](std::uint32_t x) { return round_down<float>(x); }, 0}},
    {"round_up", {[](std::uint32_t x) { return round_up<float>(x); }, 0}},
    {"round_up_signed", {[](std::uint32_t x) { return round_up<float>(static_cast<std::int32_t>(x)); }, 0}},
    {"round_up_u64", {[](std::uint32_t x) { return round_up<float>(std::uint64_t{x} * x); }, 0}},
    {"round_truncate_s64",
     {[](std::uint32_t x) { return round_truncate<float>(static_cast<std::int64_t>(std::uint64_t{x} * 0x9e37'79b9'7f4a'7c15u)); }, 0}},
    {"round_down_limited", {[](std::uint32_t x) { return round_down_limited<float, 31>(x >> 1); }, 0}},
    {"fixed_point_unit", {[](std::uint32_t x) { return fixed_point_cast<float>(x); }, 0}},
    {"fixed_point_full", {[](std::uint32_t x) { return fixed_point_cast<float, FixedRange::Full>(x); }, 0}},
    {"fixed_point_half", {[](std::uint32_t x) { return fixed_point_cast<float, FixedRange::Half>(x); }, 0}},
    {"fixed_point_split", {[](std::uint32_t x) { return fixed_point_cast<float, FixedRange::Split>(x); }, 0}},
    // Transforms, against the double-precision reference on the CPU.
    {"CosineHemisphere", {CosineHemisphere::reference, 1}},
    {"Exponential", {Exponential::reference, 1}},
    {"Gumbel", {Gumbel::reference, 4}},
    {"Lognormal_improved", {Lognormal::reference, 23}},
    {"Lognormal_accurate", {Lognormal::reference, 1}},
    {"Normal_improved", {Normal::reference, 6}},
    {"Normal_accurate", {Normal::reference, 1}},
    {"NormalF_accurate", {[](std::uint32_t x) { return NormalF::reference(static_cast<float>(x) * 0x1p-32f); }, 2}},
    {"NormalPolarScaleClassical", {NormalPolarScaleClassical::reference, 2}},
    {"NormalPolarScaleModified", {[](std::uint32_t x) { return x == 0 ? std::sqrt(2.0f) : NormalPolarScaleModified::reference(x); }, 2}},
    {"UniformHemisphere", {UniformHemisphere::reference, 1}},
    {"UniformSphere", {UniformSphere::reference, 1}},
    // Samplers, against the CPU's own result, in double where there is a choice.
    {"CosineHemisphereSampler_x", {[](std::uint32_t x) { return CosineHemisphereSampler::sample(Generator{x}).x; }, 0}},
    {"CosineHemisphereSampler_z", {[](std::uint32_t x) { return CosineHemisphereSampler::sample(Generator{x}).z; }, 0}},
    {"UniformHemisphereSampler_x", {[](std::uint32_t x) { return UniformHemisphereSampler::sample(Generator{x}).x; }, 0}},
    {"UniformSphereSampler_z", {[](std::uint32_t x) { return UniformSphereSampler::sample(Generator{x}).z; }, 0}},
    {"InverseCDF_float_y", {[](std::uint32_t x) { return Sampler<NormalMethod::InverseCDF, double>::canonical(Generator{x}).y; }, 6}},
    {"PolarClassical_float_x", {[](std::uint32_t x) { return Sampler<NormalMethod::PolarClassical, double>::canonical(Generator{x}).x; }, 4}},
    {"PolarModified_float_x", {[](std::uint32_t x) { return Sampler<NormalMethod::PolarModified, double>::canonical(Generator{x}).x; }, 4}},
    {"PolarModified_double_x", {[](std::uint32_t x) { return Sampler<NormalMethod::PolarModified, double>::canonical(Generator{x}).x; }, 1}},
    {"Normal_params_y", {[](std::uint32_t x) { return Sampler<NormalMethod::InverseCDF, double>{100.0f, 2.0f}(Generator{x}).y; }, 2}},
    {"NormalSampler", {[](std::uint32_t x) { return NormalSampler<>::canonical(Generator{x}); }, 6}},
    {"NormalSampler_params", {[](std::uint32_t x) { return NormalSampler<>{100.0f, 2.0f}(Generator{x}); }, 2}},
    {"NormalSampler3D_z", {[](std::uint32_t x) { return NormalSampler3D<>::canonical(Generator{x}).z; }, 6}},
    {"NormalSampler3D_params_y", {[](std::uint32_t x) { return NormalSampler3D<>{100.0f, 2.0f}(Generator{x}).y; }, 2}},
    // The means keep the results away from 0, where the terms cancel and an error of 1 ulp in one of them is many.
    {"NormalSampler2D_covariance_y",
     {[](std::uint32_t x) { return NormalSampler2D<>{{0.0f, 100.0f}, Covariance2D{4.0f, 2.0f, 10.0f}}(Generator{x}).y; }, 2}},
    {"NormalSampler3D_covariance_z",
     {[](std::uint32_t x) {
          return NormalSampler3D<>{{0.0f, 0.0f, 200.0f}, Covariance3D{4.0f, 2.0f, -6.0f, 10.0f, 9.0f, 50.0f}}(Generator{x}).z;
      }, 3}},
    {"NormalSampler2D_matrix_y",
     {[](std::uint32_t x) { return NormalSampler2D<>{{0.0f, 100.0f}, LinearTransform2D{1.5f, -2.0f, 3.0f, 0.5f}}(Generator{x}).y; }, 2}},
    {"NormalSampler3D_matrix_z",
     {[](std::uint32_t x) {
          return NormalSampler3D<>{{0.0f, 0.0f, 100.0f}, LinearTransform3D{1.5f, -2.0f, 0.25f, 3.0f, 0.5f, -1.0f, -0.75f, 1.25f, 2.0f}}(Generator{x}).z;
      }, 3}},
    {"GumbelSampler", {[](std::uint32_t x) { return GumbelSampler{100.0f, 2.0f}(Generator{x}); }, 1}},
    {"GumbelSampler_params", {[](std::uint32_t x) { return GumbelSampler{100.0f, 2.0f}(Generator{x}); }, 1}},
    {"LognormalSampler", {[](std::uint32_t x) { return LognormalSampler<>{-1.0f, 0.5f}(Generator{x}); }, 12}},
    {"LognormalSampler_double", {[](std::uint32_t x) { return LognormalSampler<>{-1.0f, 0.5f}(Generator{x}); }, 1}},
    {"LognormalSampler_params", {[](std::uint32_t x) { return LognormalSampler<>{-1.0f, 0.5f}(Generator{x}); }, 1}},
    {"WeibullSampler", {[](std::uint32_t x) { return WeibullSampler<>{1.5f, 4.0f}(Generator{x}); }, 9}},
    {"WeibullSampler_params", {[](std::uint32_t x) { return WeibullSampler<>{1.5f, 4.0f}(Generator{x}); }, 9}},
    {"ExponentialSampler", {[](std::uint32_t x) { return ExponentialSampler{4.0f}(Generator{x}); }, 1}},
    {"ExponentialSampler_params", {[](std::uint32_t x) { return ExponentialSampler{4.0f}(Generator{x}); }, 1}},
};

class CudaPtx : public testing::TestWithParam<PtxKernel>
{
};

/// About a million inputs spread over the range, and the first and last 4096.
TEST_P(CudaPtx, Accuracy)
{
    const auto& [name, run] = GetParam();
    const auto it = expected.find(name);
    ASSERT_NE(it, expected.end()) << "no expected result for " << name;
    const auto& [value, max_ulp] = it->second;

    std::int64_t worst = 0;
    std::uint32_t worst_input = 0;
    const auto check = [&](std::uint32_t x) {
        const float got = run(x), want = value(x);
        const std::int64_t error = std::isnan(got) ? INT64_MAX : std::abs(position(got) - position(want));
        if (error > worst)
        {
            worst = error;
            worst_input = x;
        }
    };
    for (std::uint32_t i = 0; i < 4096; ++i)
    {
        check(i);
        check(~i);
    }
    for (std::uint64_t x = 0; x < std::uint64_t{1} << 32; x += 4093)
        check(static_cast<std::uint32_t>(x));
    RecordProperty("max_ulp", std::to_string(worst));
    EXPECT_LE(worst, max_ulp) << "at input " << worst_input << ": " << run(worst_input) << " instead of " << value(worst_input);
}

INSTANTIATE_TEST_SUITE_P(, CudaPtx, testing::ValuesIn(ptx_kernels),
                         [](const auto& kernel) { return std::string(kernel.param.name); });

/// Every expected result has a kernel, so that none is dropped unnoticed.
TEST(CudaPtxKernels, Complete) { EXPECT_EQ(std::size(ptx_kernels), expected.size()); }

} // namespace
