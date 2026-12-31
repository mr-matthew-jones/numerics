// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// The samplers built for one platform, as loops over given pairs of 32-bit samples. The counterpart of
// platform_kernels.hpp for the samplers: each platform compiles sampler_kernels.cpp with its own flags.
#pragma once

#include <cstddef>
#include <cstdint>

struct SamplePair {
    std::uint32_t a, b;
};

// What a kernel computes, which decides the exact result it is compared with.
enum class SamplerResult {
    CosineHemisphere,
    UniformHemisphere,
    UniformSphere,
    PolarClassical,
    PolarModified,
    InverseCDF,
    Exponential,   // two variates, one from each value
    Lognormal,     // the same
    Weibull,       // the same, with the shape of sampler_versions.hpp
    Gumbel,        // the same
    StdGumbel,     // libstdc++'s std::extreme_value_distribution: the same with 1 - u for u
    StdLognormal,  // libstdc++'s std::lognormal_distribution: the exponentials of StdNormal
    ConcentricClassical,
    ConcentricModified,
    StdNormal,   // libstdc++'s std::normal_distribution: PolarClassical with x and y the other way round
};

struct SamplerKernel {
    const char* name;   // as in the benchmarks, such as "NormalSampler2D.Modified.accurate.batch"
    SamplerResult result;
    // Fills out with n results, one for each pair, or with 3D points from the same 2n values in turn. Each pair must be inside the disc, and not its centre.
    void (*evaluate)(const SamplePair* pairs, std::size_t n, float* out);
};

struct SamplerKernels {
    const SamplerKernel* begin;
    const SamplerKernel* end;
};
