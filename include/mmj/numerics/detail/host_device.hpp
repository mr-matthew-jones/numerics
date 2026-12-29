// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// detail/host_device.hpp
/// @file
/// @brief What the headers need to be callable from CUDA kernels.
#pragma once

/// Marks a function that can be called from both CPU and GPU code. Empty unless the file is compiled as CUDA.
///
/// Some of these functions call small constexpr functions of the standard library, such as std::min and
/// std::bit_cast. nvcc allows that in GPU code only with `--expt-relaxed-constexpr`, which linking
/// `mmj::numerics` in CMake adds.
#if defined(__CUDACC__)
#define MMJ_NUMERICS_HD __host__ __device__
#else
#define MMJ_NUMERICS_HD
#endif
