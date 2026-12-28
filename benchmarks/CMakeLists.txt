# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2025-2026 Matthew Jones
# Benchmarks, on Google Benchmark. Only added with -DMMJ_NUMERICS_BUILD_BENCHMARKS=ON, so
# projects that use the library never download or build Google Benchmark.
#
#   cmake --preset bench && cmake --build --preset bench
#   python3 tools/bench/run_benchmarks.py      # build, run, and update benchmarks/results/
#
# Google Benchmark comes from an installed package (find_package(benchmark)) when there is one,
# else it is downloaded at configure time, pinned to one release.
#
# Target                             Program             Source
#   mmj_numerics_round_cast_bench    round_cast_bench    benchmarks/numerics/round_cast_bench.cpp
#   mmj_numerics_distribution_bench  distribution_bench  benchmarks/numerics/distribution_bench.cpp
#   mmj_numerics_sampler_bench       sampler_bench       benchmarks/numerics/sampler_bench.cpp
#   mmj_numerics_distribution_bench_<platform> and mmj_numerics_sampler_bench_<platform>
#                                    the same sources, for each platform in cmake/platforms.cmake

set(MMJ_GOOGLE_BENCHMARK_TAG v1.9.5)
set(MMJ_GOOGLE_BENCHMARK_COMMIT 192ef10025eb2c4cdd392bc502f0c852196baa48)  # = v1.9.5

find_package(benchmark 1.8 CONFIG QUIET)
if(benchmark_FOUND)
    message(STATUS "Google Benchmark ${benchmark_VERSION}: installed package")
else()
    message(STATUS "Google Benchmark ${MMJ_GOOGLE_BENCHMARK_TAG}: downloading")
    include(FetchContent)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_INSTALL_DOCS OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(mmj_google_benchmark
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG ${MMJ_GOOGLE_BENCHMARK_COMMIT}
        GIT_SHALLOW FALSE)
    FetchContent_MakeAvailable(mmj_google_benchmark)
endif()

if(MSVC)
    set(MMJ_BENCH_WARNINGS /W4 /permissive- /Zc:__cplusplus /utf-8)
    set(MMJ_FENV_FLAGS /fp:strict)
else()
    set(MMJ_BENCH_WARNINGS -Wall -Wextra)
    set(MMJ_FENV_FLAGS -frounding-math)
endif()

# mmj_numerics_bench(<name> SOURCES <file>... LIBS ...)
#   The target is mmj_numerics_<name>; the program file is <name>.
function(mmj_numerics_bench name)
    cmake_parse_arguments(B "" "" "SOURCES;LIBS" ${ARGN})
    set(target mmj_numerics_${name})
    add_executable(${target} ${B_SOURCES})
    set_target_properties(${target} PROPERTIES OUTPUT_NAME ${name})
    target_link_libraries(${target} PRIVATE ${B_LIBS} benchmark::benchmark)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(${target} PRIVATE ${MMJ_BENCH_WARNINGS})
endfunction()

set(BM ${CMAKE_CURRENT_SOURCE_DIR}/numerics)

mmj_numerics_bench(round_cast_bench
    SOURCES ${BM}/round_cast_bench.cpp ${BM}/support/fenv_baseline.cpp
    LIBS mmj::numerics)
target_include_directories(mmj_numerics_round_cast_bench PRIVATE ${BM})
# The fesetround baseline must honour the changed rounding mode; only its own file gets the flag.
set_source_files_properties(${BM}/support/fenv_baseline.cpp PROPERTIES COMPILE_OPTIONS "${MMJ_FENV_FLAGS}")

mmj_numerics_bench(distribution_bench
    SOURCES ${BM}/distribution_bench.cpp
    LIBS mmj::numerics)
find_package(Threads REQUIRED)
target_link_libraries(mmj_numerics_distribution_bench PRIVATE Threads::Threads)
target_include_directories(mmj_numerics_distribution_bench PRIVATE ${PROJECT_SOURCE_DIR}/tests)

mmj_numerics_bench(sampler_bench
    SOURCES ${BM}/sampler_bench.cpp
    LIBS mmj::numerics)

# The distributions and samplers again, on each of the other platforms. x86_64 is what the programs above are
# built for.
include(${PROJECT_SOURCE_DIR}/cmake/platforms.cmake)
set(MMJ_PLATFORM_BENCHES "")
foreach(platform IN LISTS MMJ_PLATFORMS)
    if(NOT platform STREQUAL "x86_64")
        foreach(kind distribution sampler)
            set(bench ${kind}_bench_${platform})
            mmj_numerics_bench(${bench}
                SOURCES ${BM}/${kind}_bench.cpp
                LIBS mmj::numerics Threads::Threads ${MMJ_PLATFORM_LIBS})
            target_compile_options(mmj_numerics_${bench} PRIVATE ${MMJ_PLATFORM_${platform}_FLAGS})
            target_compile_definitions(mmj_numerics_${bench} PRIVATE
                MMJ_BENCH_PLATFORM="${platform}" "MMJ_BENCH_PLATFORM_SUPPORTED=${MMJ_PLATFORM_${platform}_CPU}")
            target_include_directories(mmj_numerics_${bench} PRIVATE ${PROJECT_SOURCE_DIR}/tests)
            list(APPEND MMJ_PLATFORM_BENCHES mmj_numerics_${bench})
        endforeach()
    endif()
endforeach()

find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
    add_custom_target(mmj_numerics_benchmarks
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/bench/run_benchmarks.py
                --binaries $<TARGET_FILE_DIR:mmj_numerics_round_cast_bench>
        DEPENDS mmj_numerics_round_cast_bench mmj_numerics_distribution_bench mmj_numerics_sampler_bench
                ${MMJ_PLATFORM_BENCHES}
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        USES_TERMINAL
        COMMENT "Running the benchmarks and updating benchmarks/results/")
endif()
