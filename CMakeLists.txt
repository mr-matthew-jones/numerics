# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2025-2026 Matthew Jones
# mmj::numerics: accurate sampling of statistical distributions, built on integer to floating-point conversion.
#
#   cmake --preset asan     && cmake --build --preset asan     && ctest --preset asan
#   cmake --preset release  && cmake --build --preset release  && ctest --preset release
#   ctest --preset accuracy   (after the release build: the long accuracy sweeps)
#   cmake --preset bench    && cmake --build --preset bench      (the benchmarks; see benchmarks/README.md)
#
# Header-only library:
#   mmj::numerics         the conversion, transform and sampling headers
#                         (include/mmj/numerics/; #include <mmj/numerics/conversion/round_cast.hpp>)
#
# Options (all prefixed, so they never set or read another library's):
#   MMJ_NUMERICS_BUILD_TESTS                   build the tests. Default: ON when this is the
#                                              top-level project, OFF when an application adds it
#   MMJ_NUMERICS_BUILD_BENCHMARKS              build the benchmarks (benchmarks/), on Google
#                                              Benchmark, which it downloads (default OFF)
#   MMJ_NUMERICS_BUILD_DOCS                    add the mmj_numerics_docs target: the Doxygen API
#                                              reference with the doxygen-awesome-css theme, which
#                                              it downloads, and the results page beside it
#                                              (default OFF)
#   MMJ_NUMERICS_SANITIZE=address,undefined | thread    sanitizers for tests (the presets set this)
#   MMJ_NUMERICS_TEST_OPENQMC                  also build the convergence test, on OpenQMC's Sobol
#                                              sequence, which it downloads (default OFF)
#   MMJ_NUMERICS_TEST_CUDA                     also test the headers as CUDA code, with nvcc. It needs the
#                                              CUDA compiler but no GPU: see tests/numerics/cuda/
#                                              (default OFF)
#   MMJ_NUMERICS_BUILD_GPU_BENCHMARKS          build the GPU benchmark, with nvcc: see
#                                              tools/bench/run_gpu_benchmarks.py (default OFF)
#   MMJ_NUMERICS_WARNINGS_AS_ERRORS            treat compiler warnings as errors (default ON)
#
# Every target is named mmj_numerics or mmj_numerics_*, because CMake target names are global
# across a whole build.
#
# Test labels:
#   unit       fast tests of the public API, edge cases and exact rounding (seconds)
#   example    the programs in examples/, which pass when they exit with 0 (seconds)
#   accuracy   exhaustive sweeps of all 2^32 inputs for each transform, reporting ulp error
#              and checking stated limits (minutes; run in Release only)
cmake_minimum_required(VERSION 3.21)
project(mmj_numerics
        DESCRIPTION "Numerics: accurate sampling of statistical distributions for CPU and GPU (CUDA), built on integer to floating-point conversion (Apache-2.0 WITH LLVM-exception)"
        LANGUAGES CXX)

# The headers need C++20. Tests build as C++20 unless CMAKE_CXX_STANDARD is given, e.g.
# -DCMAKE_CXX_STANDARD=23 for a C++23 run.
if(NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(MMJ_NUMERICS_SANITIZE "" CACHE STRING "Sanitizers for tests, e.g. address,undefined or thread")
option(MMJ_NUMERICS_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in the tests" ON)
# Tests: on by default only when this is the top-level project, so that an application that adds
# the library does not build them or download GoogleTest.
option(MMJ_NUMERICS_BUILD_TESTS "Build the tests (downloads GoogleTest)" ${PROJECT_IS_TOP_LEVEL})
# OpenQMC: a dependency of one test, and never of the library. Off by default, so that the other tests
# do not download it.
# It also adds the target mmj_numerics_convergence, for tools/convergence/.
option(MMJ_NUMERICS_TEST_OPENQMC "Build the convergence test (downloads OpenQMC)" OFF)
# CUDA: off by default, so that nothing looks for the CUDA compiler.
option(MMJ_NUMERICS_TEST_CUDA "Test the headers as CUDA code, on the CPU (needs nvcc, but no GPU)" OFF)
# Benchmarks, on Google Benchmark: off by default, so that using the library never pulls it in.
option(MMJ_NUMERICS_BUILD_BENCHMARKS
       "Build the benchmarks (downloads Google Benchmark if not installed)" OFF)
option(MMJ_NUMERICS_BUILD_GPU_BENCHMARKS "Build the GPU benchmark (needs nvcc)" OFF)
# API reference, on Doxygen: off by default.
option(MMJ_NUMERICS_BUILD_DOCS
       "Add the mmj_numerics_docs target (Doxygen API reference; downloads doxygen-awesome-css)" OFF)

# ---- Library -----------------------------------------------------------------

add_library(mmj_numerics INTERFACE)
add_library(mmj::numerics ALIAS mmj_numerics)
target_include_directories(mmj_numerics INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(mmj_numerics INTERFACE cxx_std_20)
# Lets CUDA kernels call constexpr functions of the standard library, such as std::min. Nothing changes for C++ files.
target_compile_options(mmj_numerics INTERFACE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>)

# ---- Benchmarks (opt-in) -----------------------------------------------------

if(MMJ_NUMERICS_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()
if(MMJ_NUMERICS_BUILD_GPU_BENCHMARKS)
    include(benchmarks/numerics/cuda/bench.cmake)
endif()

# ---- API reference (opt-in) --------------------------------------------------
# cmake --build <dir> --target mmj_numerics_docs writes <dir>/docs/html/index.html, with the
# interactive results page (docs/index.html) beside it as results.html. Doxygen warnings are errors.

if(MMJ_NUMERICS_BUILD_DOCS)
    find_package(Doxygen 1.9 REQUIRED)
    include(FetchContent)
    FetchContent_Declare(doxygen_awesome
        GIT_REPOSITORY https://github.com/jothepro/doxygen-awesome-css.git
        GIT_TAG 46483f1e5a70ffb9ecd3b82d0a1cd1b24edf13da)   # v2.5.0
    FetchContent_MakeAvailable(doxygen_awesome)
    set(MMJ_DOXYGEN_AWESOME ${doxygen_awesome_SOURCE_DIR})
    set(MMJ_DOCS_OUT ${CMAKE_CURRENT_BINARY_DIR}/docs)
    set(MMJ_DOCS_RESULTS ${MMJ_DOCS_OUT}/results.html)
    configure_file(docs/index.html ${MMJ_DOCS_RESULTS} COPYONLY)
    configure_file(docs/Doxyfile.in ${MMJ_DOCS_OUT}/Doxyfile @ONLY)
    add_custom_target(mmj_numerics_docs
        COMMAND Doxygen::doxygen ${MMJ_DOCS_OUT}/Doxyfile
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Building the API reference in ${MMJ_DOCS_OUT}/html"
        VERBATIM)
endif()

# ---- Tests -------------------------------------------------------------------

if(NOT MMJ_NUMERICS_BUILD_TESTS)
    return()
endif()
enable_testing()

set(MMJ_SAN_FLAGS "")
if(MSVC)
    # /permissive- and /Zc:__cplusplus: standard conformance and a truthful __cplusplus.
    # /utf-8: the sources contain UTF-8 (box drawing in comments, subscripts in reports).
    # _CRT_SECURE_NO_WARNINGS: standard functions such as fopen are not deprecated.
    set(MMJ_WARNINGS /W4 /permissive- /Zc:__cplusplus /utf-8 /D_CRT_SECURE_NO_WARNINGS)
    if(MMJ_NUMERICS_WARNINGS_AS_ERRORS)
        list(APPEND MMJ_WARNINGS /WX)
    endif()
    if(MMJ_NUMERICS_SANITIZE)
        # MSVC has AddressSanitizer only (no UBSan, no TSan).
        set(MMJ_SAN_FLAGS /fsanitize=address)
    endif()
else()
    set(MMJ_WARNINGS -Wall -Wextra -Wpedantic)
    if(MMJ_NUMERICS_WARNINGS_AS_ERRORS)
        list(APPEND MMJ_WARNINGS -Werror)
    endif()
    if(MMJ_NUMERICS_SANITIZE)
        set(MMJ_SAN_FLAGS -fsanitize=${MMJ_NUMERICS_SANITIZE} -fno-omit-frame-pointer
            -fno-sanitize-recover=all)
    endif()
endif()

# GoogleTest, pinned to a release and checked against its SHA-256. For offline builds, point
# FETCHCONTENT_SOURCE_DIR_GOOGLETEST at a local copy of the same release.
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)  # extracted files get the extraction time
endif()
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)  # MSVC: the same runtime library as the tests
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_Declare(googletest
    URL https://github.com/google/googletest/releases/download/v1.17.0/googletest-1.17.0.tar.gz
    URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)
if(MMJ_SAN_FLAGS)
    foreach(t gtest gtest_main)
        target_compile_options(${t} PRIVATE ${MMJ_SAN_FLAGS})
    endforeach()
endif()

# mmj_numerics_gtest(<name> SOURCES <file>... [LIBS ...] [LABELS ...] [BUILD_ONLY])
#   A GoogleTest program: each of its tests becomes a CTest test named <name>.<Suite>.<Test>.
#   The target is mmj_numerics_<name>; the program file is <name>. With BUILD_ONLY, CTest doesn't run it.
function(mmj_numerics_gtest name)
    cmake_parse_arguments(T "BUILD_ONLY" "" "SOURCES;LIBS;LABELS" ${ARGN})
    set(target mmj_numerics_${name})
    add_executable(${target} ${T_SOURCES})
    set_target_properties(${target} PROPERTIES OUTPUT_NAME ${name})
    target_link_libraries(${target} PRIVATE mmj::numerics GTest::gtest_main ${T_LIBS})
    target_compile_options(${target} PRIVATE ${MMJ_WARNINGS})
    if(MMJ_SAN_FLAGS)
        target_compile_options(${target} PRIVATE ${MMJ_SAN_FLAGS})
        if(NOT MSVC)
            target_link_options(${target} PRIVATE ${MMJ_SAN_FLAGS})
        endif()
    endif()
    if(T_BUILD_ONLY)
        return()
    endif()
    # PRE_TEST: the tests are listed when CTest runs, so a build never runs a test program.
    gtest_discover_tests(${target}
        TEST_PREFIX "${name}."
        TEST_LIST ${name}_TESTS
        DISCOVERY_MODE PRE_TEST
        DISCOVERY_TIMEOUT 60)
    # Labels for every discovered test. CTest reads this file after the one that lists them.
    set(props ${CMAKE_CURRENT_BINARY_DIR}/${name}_properties.cmake)
    file(WRITE ${props} "foreach(t IN LISTS ${name}_TESTS)\n"
        "  set_tests_properties(\"\${t}\" PROPERTIES LABELS \"${T_LABELS}\" TIMEOUT 3600)\n"
        "endforeach()\n")
    set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES ${props})
endfunction()

# mmj_numerics_example(<name> <source>)
#   A plain program: one CTest test, <name>, that passes when it exits with 0. The target is mmj_numerics_<name>.
function(mmj_numerics_example name source)
    set(target mmj_numerics_${name})
    add_executable(${target} ${source})
    set_target_properties(${target} PROPERTIES OUTPUT_NAME ${name})
    target_link_libraries(${target} PRIVATE mmj::numerics)
    target_compile_options(${target} PRIVATE ${MMJ_WARNINGS})
    if(MMJ_SAN_FLAGS)
        target_compile_options(${target} PRIVATE ${MMJ_SAN_FLAGS})
        if(NOT MSVC)
            target_link_options(${target} PRIVATE ${MMJ_SAN_FLAGS})
        endif()
    endif()
    add_test(NAME ${name} COMMAND ${target})
    set_tests_properties(${name} PROPERTIES LABELS example)
endfunction()

set(TS ${CMAKE_CURRENT_SOURCE_DIR}/tests/numerics)
set(EX ${CMAKE_CURRENT_SOURCE_DIR}/examples)

# Fast tests: the public API, edge cases, and exact agreement with the reference rounding.
mmj_numerics_gtest(round_cast.round_cast_test SOURCES ${TS}/conversion/round_cast_test.cpp LABELS unit)
mmj_numerics_gtest(round_cast.boundaries_test SOURCES ${TS}/conversion/round_cast_boundaries_test.cpp LABELS unit)
mmj_numerics_gtest(fixed_point.fixed_point_test SOURCES ${TS}/conversion/fixed_point_test.cpp LABELS unit)
mmj_numerics_gtest(transform.endpoints_test SOURCES ${TS}/transform/endpoints_test.cpp LABELS unit)
mmj_numerics_gtest(transform.std_exponential_test SOURCES ${TS}/transform/std_exponential_test.cpp LABELS unit)
mmj_numerics_gtest(sampling.normal_test SOURCES ${TS}/sampling/normal_test.cpp LABELS unit)
mmj_numerics_gtest(sampling.params_test SOURCES ${TS}/sampling/params_test.cpp LABELS unit)
mmj_numerics_gtest(sampling.sphere_test SOURCES ${TS}/sampling/sphere_test.cpp LABELS unit)

# Examples: short ones for each part of the API (ex_*), and tutorials that check their own answers.
foreach(e ex_normal ex_points ex_variates ex_directions ex_sources
          pi cloud sky_light next_word option_price wind_power splat)
    mmj_numerics_example(sampling.${e} ${EX}/sampling/${e}.cpp)
endforeach()
mmj_numerics_example(transform.ex_transform ${EX}/transform/ex_transform.cpp)

# Every header compiles alone, so they can be included in any order. Each has a source file of its own, which includes it twice.
file(GLOB_RECURSE headers CONFIGURE_DEPENDS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mmj/*.hpp)
set(header_sources "")
foreach(header IN LISTS headers)
    string(REPLACE "/" "_" source ${header})
    set(source ${CMAKE_CURRENT_BINARY_DIR}/headers/${source}.cpp)
    file(CONFIGURE OUTPUT ${source} CONTENT "#include <${header}>\n#include <${header}>\n")
    list(APPEND header_sources ${source})
endforeach()
add_library(mmj_numerics_headers OBJECT ${header_sources})
target_link_libraries(mmj_numerics_headers PRIVATE mmj::numerics)
target_compile_options(mmj_numerics_headers PRIVATE ${MMJ_WARNINGS})
# mmj/numerics.hpp includes all the public ones.
add_test(NAME headers.complete COMMAND ${CMAKE_COMMAND} -DINCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include
    -P ${TS}/headers/complete.cmake)
set_tests_properties(headers.complete PROPERTIES LABELS unit)

# How fast each normal method converges on a low-discrepancy sequence. OpenQMC (Apache-2.0) is used as
# plain headers: SOURCE_SUBDIR names a directory without a CMakeLists.txt, so its own build, which needs a
# newer CMake and adds an uninstall target, is not run. For offline builds, point
# FETCHCONTENT_SOURCE_DIR_OPENQMC at a local copy of the same release.
if(MMJ_NUMERICS_TEST_OPENQMC)
    FetchContent_Declare(openqmc
        GIT_REPOSITORY https://github.com/AcademySoftwareFoundation/openqmc.git
        GIT_TAG 72617f52751d53a4ca49f60fd0cb4f5946236f2f   # v0.7.1
        SOURCE_SUBDIR include/oqmc)
    FetchContent_MakeAvailable(openqmc)
    mmj_numerics_gtest(sampling.convergence_test SOURCES ${TS}/sampling/convergence_test.cpp LABELS unit)
    target_include_directories(mmj_numerics_sampling.convergence_test SYSTEM PRIVATE ${openqmc_SOURCE_DIR}/include)
    # The full comparison, whose results are docs/convergence.md. Built on request, by
    # tools/convergence/run_convergence.py.
    find_package(Threads REQUIRED)
    add_executable(mmj_numerics_convergence EXCLUDE_FROM_ALL tools/convergence/normal_convergence.cpp)
    target_link_libraries(mmj_numerics_convergence PRIVATE mmj::numerics Threads::Threads)
    target_include_directories(mmj_numerics_convergence SYSTEM PRIVATE ${openqmc_SOURCE_DIR}/include)
endif()

# The two forms of the conversions in transform/detail/conversion.hpp agree, also when vectorised.
mmj_numerics_gtest(transform.conversion_test SOURCES ${TS}/transform/conversion_test.cpp LABELS unit)
include(cmake/platforms.cmake)

# A test program compiled for a platform crashes on a processor without it, even before main(), so it can't skip its own
# tests. This sets MMJ_PLATFORM_<name>_TEST_OPTIONS to BUILD_ONLY for each platform that this machine can't run.
include(CheckCXXSourceRuns)
foreach(platform IN LISTS MMJ_PLATFORMS)
    set(MMJ_PLATFORM_${platform}_TEST_OPTIONS "")
    if(NOT CMAKE_CROSSCOMPILING OR CMAKE_CROSSCOMPILING_EMULATOR)
        string(REGEX REPLACE "_fast$" "" isa ${platform})
        check_cxx_source_runs("int main() { return ${MMJ_PLATFORM_${platform}_CPU} ? 0 : 1; }" MMJ_NUMERICS_CAN_RUN_${isa})
        if(NOT MMJ_NUMERICS_CAN_RUN_${isa})
            message(STATUS "Tests compiled for ${platform} are built but not run: this processor can't run them")
            set(MMJ_PLATFORM_${platform}_TEST_OPTIONS BUILD_ONLY)
        endif()
    endif()
endforeach()

foreach(platform x86_64_fast avx2_fast)
    if(platform IN_LIST MMJ_PLATFORMS)
        set(test transform.conversion_${platform}_test)
        mmj_numerics_gtest(${test} SOURCES ${TS}/transform/conversion_test.cpp LABELS unit
            ${MMJ_PLATFORM_${platform}_TEST_OPTIONS})
        target_compile_options(mmj_numerics_${test} PRIVATE ${MMJ_PLATFORM_${platform}_FLAGS})
        target_compile_definitions(mmj_numerics_${test} PRIVATE
            "MMJ_TEST_VECTOR_SUPPORTED=${MMJ_PLATFORM_${platform}_CPU}")
    endif()
endforeach()

# The batch forms of the samplers give the same results as one sample at a time, also when vectorised.
foreach(batch normal_batch variate_batch)
    mmj_numerics_gtest(sampling.${batch}_test SOURCES ${TS}/sampling/${batch}_test.cpp LABELS unit)
    foreach(platform IN LISTS MMJ_PLATFORMS)
        if(NOT platform STREQUAL "x86_64" AND NOT platform STREQUAL "arm64")
            set(test sampling.${batch}_${platform}_test)
            mmj_numerics_gtest(${test}
                SOURCES ${TS}/sampling/${batch}_test.cpp
                LIBS ${MMJ_PLATFORM_LIBS}
                LABELS unit
                ${MMJ_PLATFORM_${platform}_TEST_OPTIONS})
            target_compile_options(mmj_numerics_${test} PRIVATE ${MMJ_PLATFORM_${platform}_FLAGS})
            target_compile_definitions(mmj_numerics_${test} PRIVATE
                "MMJ_TEST_PLATFORM_SUPPORTED=${MMJ_PLATFORM_${platform}_CPU}")
        endif()
    endforeach()
endforeach()

if(MMJ_NUMERICS_TEST_CUDA)
    include(tests/numerics/cuda/tests.cmake)
endif()

# Accuracy sweeps: every 32-bit input for each transform, against a double-precision
# reference. Minutes in Release; far too slow in Debug or under sanitizers.
mmj_numerics_gtest(transform.accuracy
    SOURCES
        ${TS}/transform/cosine_hemisphere.cpp
        ${TS}/transform/exponential.cpp
        ${TS}/transform/gumbel.cpp
        ${TS}/transform/lognormal.cpp
        ${TS}/transform/normal.cpp
        ${TS}/transform/normal_polar_scale.cpp
        ${TS}/transform/uniform_hemisphere.cpp
        ${TS}/transform/uniform_sphere.cpp
    LABELS accuracy)

# The entropy of each output, for the results page. Built on request, by tools/docs/run_entropy.py.
find_package(Threads REQUIRED)
add_executable(mmj_numerics_entropy EXCLUDE_FROM_ALL tools/docs/entropy.cpp)
target_link_libraries(mmj_numerics_entropy PRIVATE mmj::numerics Threads::Threads)
target_compile_options(mmj_numerics_entropy PRIVATE ${MMJ_WARNINGS})

# The same functions on each platform, in loops that can be vectorised. See cmake/platforms.cmake.
if(MMJ_PLATFORMS)
    set(kernels "")
    set(list "")
    foreach(platform IN LISTS MMJ_PLATFORMS)
        set(object mmj_numerics_kernels_${platform})
        add_library(${object} OBJECT ${TS}/support/platform_kernels.cpp)
        target_link_libraries(${object} PRIVATE mmj::numerics)
        target_compile_options(${object} PRIVATE ${MMJ_WARNINGS} ${MMJ_PLATFORM_${platform}_FLAGS})
        target_compile_definitions(${object} PRIVATE MMJ_PLATFORM=${platform})
        list(APPEND kernels $<TARGET_OBJECTS:${object}>)
        string(APPEND list " X(${platform}, ${MMJ_PLATFORM_${platform}_CPU})")
    endforeach()
    file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/platforms/platform_list.hpp @ONLY
        CONTENT "// Written by CMakeLists.txt.\n#define MMJ_PLATFORM_LIST(X)@list@\n")
    mmj_numerics_gtest(transform.platform_accuracy
        SOURCES ${TS}/transform/platform_accuracy.cpp ${kernels}
        LIBS ${MMJ_PLATFORM_LIBS}
        LABELS accuracy)
    target_include_directories(mmj_numerics_transform.platform_accuracy PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/platforms)

    # The samplers in the same way, on random points.
    set(kernels "")
    foreach(platform IN LISTS MMJ_PLATFORMS)
        set(object mmj_numerics_sampler_kernels_${platform})
        add_library(${object} OBJECT ${TS}/support/sampler_kernels.cpp)
        target_link_libraries(${object} PRIVATE mmj::numerics)
        target_include_directories(${object} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks)
        target_compile_options(${object} PRIVATE ${MMJ_WARNINGS} ${MMJ_PLATFORM_${platform}_FLAGS})
        target_compile_definitions(${object} PRIVATE MMJ_PLATFORM=${platform})
        list(APPEND kernels $<TARGET_OBJECTS:${object}>)
    endforeach()
    mmj_numerics_gtest(sampling.platform_accuracy
        SOURCES ${TS}/sampling/platform_accuracy.cpp ${kernels}
        LIBS ${MMJ_PLATFORM_LIBS}
        LABELS accuracy)
    target_include_directories(mmj_numerics_sampling.platform_accuracy PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/platforms)
endif()
