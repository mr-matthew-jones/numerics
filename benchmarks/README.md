# Benchmarks

The benchmark results are recorded in `benchmarks/results/metrics.json` and shown as tables in
[results/RESULTS.md](results/RESULTS.md). Those are for GCC. The results for Clang are in `metrics-clang.json` and
[results/RESULTS-clang.md](results/RESULTS-clang.md). All of these files are generated, so none is edited by hand.

## Running them

The benchmarks are [Google Benchmark](https://github.com/google/benchmark) programs. They are
built only when CMake is configured with `-DMMJ_NUMERICS_BUILD_BENCHMARKS=ON`. The option is off by
default, so a project using the library never downloads Google Benchmark. If Google Benchmark is
installed, the build uses that package. Otherwise it downloads it at configure time, pinned to one
release (see `benchmarks/CMakeLists.txt`).

```sh
python3 tools/bench/run_benchmarks.py                   # build in build/bench, run all, update results/
python3 tools/bench/run_benchmarks.py --benchmark_filter='\.small$'   # rerun some, keep the rest
python3 tools/bench/run_benchmarks.py --cxx clang++     # with Clang, in build/bench-clang++
python3 tools/bench/run_benchmarks.py --tables-only     # rewrite the tables from the recorded metrics
```

You can also use `cmake --build <dir> --target mmj_numerics_benchmarks` from a CMake build configured
with `-DMMJ_NUMERICS_BUILD_BENCHMARKS=ON`. A full run takes about 10 minutes. Every argument starting
with `--benchmark_` is passed on to each benchmark program. With a filter, only the metrics
measured are replaced. A run never changes another compiler's results. To compare two compilers, time both on the
same machine.

### On a GPU

On Linux or Windows, with an NVIDIA GPU, the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads), CMake 3.24 or later,
Python 3.9 or later and a C++20 compiler that the toolkit supports. Macs have no CUDA.

```sh
python3 tools/bench/run_gpu_benchmarks.py      # build in build/gpu, run, and rebuild the results page
git add benchmarks/results/gpu-*.json docs/index.html
git commit -m "Add GPU results"
```

On Windows, use the "x64 Native Tools Command Prompt" of Visual Studio, with `python` instead of `python3`. `--nvcc` and `--cxx`
choose the compilers. The first GPU is used; set `CUDA_VISIBLE_DEVICES` to choose another.

The results go in `results/gpu-<model>.json`, so each GPU keeps its own. The results page then has nvcc in its compiler
switch, and a choice of GPU. [`numerics/cuda/gpu_bench.cu`](numerics/cuda/gpu_bench.cu) says what is timed. In short, a time is
that of the whole GPU divided by the number of results, with inputs in mixed order, once as arithmetic alone and once with each
result written to memory. The accuracy is measured for every input, against the reference computed on the CPU, so that part keeps
every CPU core busy for some minutes. Alongside the library's functions it measures CUDA's inverse normal functions, and a
candidate for a faster one on GPUs ([`integer_normal.hpp`](numerics/cuda/integer_normal.hpp)).

`--dry-run` needs nvcc but no GPU. It runs a few inputs on the CPU with made-up timings and records nothing. CI does that.

### One program at a time

Each program also runs on its own, with the usual Google Benchmark options:

```sh
cmake --preset bench && cmake --build --preset bench    # = Release, -DMMJ_NUMERICS_BUILD_BENCHMARKS=ON
build/bench/benchmarks/round_cast_bench --benchmark_filter='u64_to_f32\.small'
```

| Benchmark | Target | Source | Measures |
| --- | --- | --- | --- |
| `round_cast` | `mmj_numerics_round_cast_bench` | `numerics/round_cast_bench.cpp` | `round_down`, `round_up` and `round_truncate`, next to plain `static_cast` and to `fesetround` plus `static_cast`, for six integer-to-float pairings. `round_down_limited` next to `round_down`, on inputs below its limit. |
| `fixed_point` | The same target | The same source | `fixed_point_cast` for every range and rounding direction, next to `static_cast` times 2<sup>-N</sup>. |
| `distribution` | `mmj_numerics_transform_bench` | `numerics/transform_bench.cpp` | Each distribution's `standard`, `improved` and `accurate` functions next to its double-precision `reference`, and `std::exponential_distribution` next to `Exponential`, on one thread and on all threads. |
| `transform_<platform>`, `sampler_<platform>` | `mmj_numerics_transform_bench_<platform>`, `mmj_numerics_sampler_bench_<platform>` | The same sources | The same functions on another platform: `x86_64_fast`, `avx2`, `avx2_fast`, `avx512` or `avx512_fast`, or on 64-bit Arm `arm64` or `arm64_fast`. With GCC or Clang. |
| `sampler` | `mmj_numerics_sampler_bench` | `numerics/sampler_bench.cpp` | Each class in `mmj/numerics/sampling/`: the whole sample with a live generator, and the mapping alone, each in `standard`, `accurate` and `reference` versions. The matching distributions of the C++ standard library are the baselines. |

### What is compared

Every benchmark converts an array of random integers and reports the time per element. Each one
runs at two sizes:

- **small** is 4096 elements. The inputs and outputs stay in the L1 cache, so this measures the
  conversion itself.
- **large** is 4M elements. That is too big for any cache, so memory bandwidth limits every variant.

The variants are:

- **`static_cast`** rounds to nearest. It is the floor that no directed rounding can beat.
- **`fesetround` once per batch** sets the rounding mode, converts the whole array with
  `static_cast`, and restores the mode. This is the best case for changing the floating-point
  environment.
- **`fesetround` per element** sets and restores the mode around each conversion. This is the cost
  for code that converts one value at a time among other floating-point work. Leaving the mode
  changed there would affect that other work.

The `fesetround` baselines are built in their own file (`numerics/support/fenv_baseline.cpp`),
with `-frounding-math` or `/fp:strict`, so that the compiler honours the changed mode. Before any
`fesetround` variant is timed, its output is checked against `round_down` or `round_up` on the same
inputs. A mismatch is reported as an error instead of a time.

`round_down_limited` is timed next to `round_down` and `static_cast` on inputs below its limit, and
its output is checked against `round_down` in the same way.

### Transforms

The transforms are written for stratified inputs, such as a jittered grid or a
low-discrepancy sequence. Each output depends only on its one input, with no extra random bits, so
the strata carry through. The benchmark feeds them the same way: one input from each of n equal
strata over the whole input range, then shuffled so no variant gains from
a predictable branch pattern. The normal polar classes leave out zero, and `NormalF` leaves out 0 and 1. The
`*F` classes get the same inputs as `float` values in [0, 1], rounded beforehand. The results say so. Sizes are **small** and **large** as above on one thread, plus
**parallel**, which splits the large array across every hardware thread and reports wall-clock
time per sample.

The functions and the samplers are also timed on other **platforms**. A platform is an instruction set (x86-64,
AVX2, AVX-512 or Arm with NEON), with or without `-ffast-math`, and `cmake/platforms.cmake` has the flags for each. `-ffast-math`
lets the compiler vectorise the logarithm, with a less accurate vector version, so it changes both speed and
accuracy. The test `transform.platform_accuracy` measures the accuracy on the same platforms.
`transform_bench` and `sampler_bench` are plain x86-64. Each other platform has its own program, which times the small size
only. A program for a platform that the processor lacks does not run, and its earlier results are kept.

**Arm** has not been measured yet. On a 64-bit Arm machine, `run_benchmarks.py` runs only the `arm64`
platforms and keeps the x86-64 results. Emulated timings mean nothing, so run it on real hardware.

`Exponential` has one more version, **`language`**: `std::exponential_distribution<float>`, what C++ itself provides.
It is given a generator that returns the chosen input (`tests/numerics/support/std_exponential.hpp`), so it is timed on the
same inputs as the others. Its algorithm belongs to the standard library, so its results hold for the
compiler and library they were measured with. On the results page, the `language` time of the normal samplers is
`std::normal_distribution<float>`, described below.

These benchmarks replace the serial and parallel timings that the accuracy tests used to print.

### Samplers

A sampler draws points, two 32-bit values each, until one lands inside the unit disc, then maps that point to
its result. The mapping is timed in three versions, named as in the transform classes:

- **`accurate`** is the library's sampler. For the normal pairs it is the one that works in `float`.
- **`standard`** is the textbook formula in `float`, from the squared radius rounded to `float`.
- **`reference`** is the formula in `double`, rounded once to `float`. For the normal pairs it is the
  library's sampler in `double`, which is the default.

The other versions are in `numerics/support/sampler_versions.hpp`. They are for comparison and are not
part of the library. Each version is timed in up to three ways, so that the parts can be told apart:

- **`sample`** is the whole cost, including the generator and the rejected candidates.
- **`transform`** is the mapping alone, on disc points drawn beforehand.
- **`batch`** is the whole cost again, but with one call that fills all 1024 results. The
  directions do not have it. Of the normal, lognormal and Weibull samplers, the `accurate` and `reference` versions are timed, and of
  `ExponentialSampler` the `accurate` one.
- `NormalSampler`, and the `InverseCDF` and `Concentric` methods of `NormalSampler2D`, reject nothing, and are timed only as `sample`
  and `batch`, in `float` (`accurate`) and `double` (`reference`).
- `NormalSampler3D` is timed in the same way. So are samplers with a covariance: `NormalSampler3D.Covariance`, and
  `NormalSampler2D.Covariance`, which uses `InverseCDF`. These three hide their parameters from the compiler, so the times include the branch
  that skips the matrix when there is no covariance.
- **`DiscSampler`** has no mapping, so its `sample` is the generator and the rejection, which every
  other sampler shares. **`generator`** is two calls of the generator, one point.

`ExponentialSampler` makes one variate from each value. Its `standard` and `reference` versions are those of the class `Exponential`. `GumbelSampler` is timed in the same way, with those of `Gumbel`.
`LognormalSampler` does too. As for `NormalSampler`, `accurate` is the library's sampler in `float` and `reference` the one in `double`,
and `standard` is that of the class `Lognormal`.
The same goes for `WeibullSampler`, whose `standard` is the power of `Exponential::standard`. It is timed with a shape of 1.5, and so is
`std::weibull_distribution<float>`, because with a shape of 1 the power does nothing.

The time is per point, direction or variate, on one thread, in batches of 1024 that
stay in the L1 cache. The generator is SplitMix64, called once for each 32-bit value, and it runs live. Replaying a short array of
stored values would let the branch predictor learn which candidates are rejected, and `sample` would
look faster than it is. With AVX-512, Clang 18 computes the two values of a point with
one vector multiplication, which is slow on this processor. That adds about 3 ns to each `sample` that rejects points, and comes from the
generator, not the samplers. `std::normal_distribution<float>` takes its bits from the same generator and is
timed for two variates, to match a pair, as `triple` for three, to match `NormalSampler3D`, and as `single` for one, to match `NormalSampler`. `std::exponential_distribution<float>`,
`std::lognormal_distribution<float>`, `std::weibull_distribution<float>` and `std::extreme_value_distribution<float>` are timed for one, too.

With `-ffast-math`, GCC 13 does not vectorise the benchmark's loop of single `accurate` draws from `ExponentialSampler` on
plain x86-64 or AVX-512, so it takes 7.7 ns and 5.5 ns there, against 2.3 ns and 0.8 ns for the batch form. It does vectorise
a simple loop such as `for (float& v : out) v = exponential(next);` on plain x86-64.

The results page shows the largest error of each sampler below its time. For the normal
pairs it calls the `accurate` and `reference` versions `float` and `double`, after the sampler's `Real`. The errors come from the
test `sampling.platform_accuracy`. It compares every way of sampling timed here, `reference` included, with a separate calculation
in `long double`, on 2²⁶ random points. For `InverseCDF`, `NormalSampler`, `NormalSampler3D`, `LognormalSampler` and `GumbelSampler`, it compares with the `reference` of
`Normal`, `Lognormal` or `Gumbel`. The samplers with a covariance are timed but not in that test.

## Writing a benchmark

`gbench.hpp` holds the conventions, which are shared with scalable-containers:

- Register a benchmark under its metric name with `mmj_bench::reg("round_cast.down.u64_to_f32.small", f)`.
  The measurement repeats, 5 times by default, and a `min` aggregate is added. The results take the
  best repetition, since noise on a shared machine only ever adds time.
- Report one value. Use `mmj_bench::per_op_each(state, ops)` for a time per operation, in
  nanoseconds unless the benchmark sets `->Unit(...)`. Use `mmj_bench::value(state, x, "pct")` for
  anything that isn't a time.
