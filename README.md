# Numerics

A header-only C++20 library for CPU and GPU (CUDA): efficient and accurate sampling of statistical
distributions, built on integer to floating-point conversions with controlled rounding.

Sampling code usually starts with random or quasi-random bits and ends with a float: a number in
[0, 1), a normal variate, a direction on a hemisphere. The textbook formulas for that lose
precision, most of all near the ends of the range, and a careless conversion can return exactly 1.0
where the code expects less. This library provides those steps with the rounding under control and
the error measured. It has three layers, each built on the one before and usable on its own:

- **Conversion:** integers and fixed-point samples to `float` or `double`, with a chosen rounding
  direction.
- **Transforms:** one uniform sample to the value a sampler needs, such as an exponential
  variate or the cosine for a cosine-weighted hemisphere. Each has a textbook version and a more
  accurate one, compared with a `double` reference over every input.
- **Sampling:** a random number generator, such as `std::mt19937`, to a finished sample, such as a normal variate
  with a given mean and standard deviation, or a direction on the hemisphere or sphere.

The transforms and sampling functions suit stratified and low-discrepancy input: each output is
a fixed function of the input it uses, with no extra random bits, so the structure of the input
carries through.

Everything is header-only C++20 in namespace `mmj::numerics` and depends only on the standard
library. It is a sister library to [Scalable Containers](https://github.com/mr-matthew-jones/scalable-containers).

## Supported platforms

| Platform | Compilers | Tested |
|---|---|---|
| CPU, x86-64, Linux | Clang 16 and later, GCC 11 and later | Clang 18 in CI. GCC 11, 13 and 14 and Clang 16 passed the unit tests on 29 December 2026, outside CI. |
| CPU, x86-64, Windows | MSVC and clang-cl from Visual Studio 2022 | MSVC 19.44 and clang-cl passed the unit tests on 29 December 2026. They are not in the regular CI. |
| CPU, 64-bit Arm | GCC 13, through nvcc | The main unit tests, on Linux in CI |
| GPU, NVIDIA (CUDA) | nvcc 13.5 | Compiled in CI, with most of the generated GPU instructions run on a CPU. **Not yet run on a real GPU.** |

[CUDA](#cuda) says which functions can be called from kernels.

## Documentation

The documentation is online at
[mr-matthew-jones.github.io/numerics](https://mr-matthew-jones.github.io/numerics/):
the [reference](https://mr-matthew-jones.github.io/numerics/), the
[API reference](https://mr-matthew-jones.github.io/numerics/api/) for every class and function, the
[benchmark results](https://mr-matthew-jones.github.io/numerics/#benchmarks), the
[accuracy of each transform](https://mr-matthew-jones.github.io/numerics/#transforms), and the guides to
[rounding and conversion](https://mr-matthew-jones.github.io/numerics/conversion.html),
[transforms](https://mr-matthew-jones.github.io/numerics/transforms.html) and
[how fast normal sampling converges](https://mr-matthew-jones.github.io/numerics/convergence.html).
The same pages are in this repository, under [docs](docs).

> **Status:** pre-release. The API may still change before the first tagged release.

## Example

```cpp
#include <cstdint>
#include <random>
#include <mmj/numerics/conversion/fixed_point.hpp>
#include <mmj/numerics/transform/exponential.hpp>
#include <mmj/numerics/sampling/normal.hpp>
#include <mmj/numerics/sampling/sphere.hpp>

using namespace mmj::numerics;

std::mt19937 rng;
auto bits = [&] { return static_cast<std::uint32_t>(rng()); };

float u = fixed_point_cast<float>(bits());                    // [0, 1): rounds down, so never 1.0f
float x = transform::Exponential::transform(bits());       // exponential variate, rate 1
float n = sampling::NormalSampler<>{5.0f, 2.0f}(rng);         // normal variate, mean 5 and stddev 2
auto  d = sampling::CosineHemisphereSampler::sample(rng);     // unit vector d.x, d.y, d.z
```

## What's included

`#include <mmj/numerics.hpp>` includes everything below. To compile less, include only the headers you use. They work alone and in any order.

| Headers | Contents | Guide |
|---|---|---|
| `mmj/numerics/conversion/` | `round_cast`: integer to float, rounding down, up, toward zero or to nearest. `fixed_point_cast`: a fixed-point sample to a float in [0, 1) or a range centred on zero. | [Rounding and conversion](docs/conversion.md) |
| `mmj/numerics/transform/` | One uniform sample to one value: cosine and uniform hemisphere, uniform sphere, exponential, Gumbel, lognormal, and normal by the inverse CDF and the polar method. | [Transforms](docs/transforms.md) |
| `mmj/numerics/sampling/` | Normal variates with any mean and standard deviation, by a choice of methods, and as 2D and 3D points with an optional covariance or matrix, exponential variates with any rate, lognormal, Weibull and Gumbel variates, and directions on the hemisphere and sphere, from any source of random 32-bit values. | [Sampling from a random number generator](docs/sampling.md), [How fast normal sampling converges](docs/convergence.md) |

## Tutorials

Short, complete programs that solve a well-known problem with one or more of the samplers, each about a page long and
commented as a walkthrough. Each checks its own answer, so they also run as tests.

| Tutorial | Samplers | What it shows |
|---|---|---|
| [Pi by throwing darts](examples/sampling/pi.cpp) | `DiscSampler` | counts how many random points it takes to hit the disc; the error shrinks with the square root of the count |
| [Light through a cloud](examples/sampling/cloud.cpp) | `CosineHemisphereSampler`, `ExponentialSampler`, `UniformSphereSampler` | follows photons as they enter, fly and scatter |
| [Sky light](examples/sampling/sky_light.cpp) | `UniformHemisphereSampler`, `CosineHemisphereSampler` | how much of the sky a balloon hides, and why importance sampling needs fewer samples |
| [The next word](examples/sampling/next_word.cpp) | `GumbelSampler` | a weighted random choice, as in a language model, by the Gumbel-max trick |
| [The price of an option](examples/sampling/option_price.cpp) | `LognormalSampler` | stratified random numbers give an error over a hundred times smaller |
| [Wind power](examples/sampling/wind_power.cpp) | `WeibullSampler` | the mean power of the wind is far more than the power at its mean speed |
| [Points from a Gaussian splat](examples/sampling/splat.cpp) | `NormalSampler3D` | a stretched and rotated 3D normal distribution, from the matrix of its axes |

The `ex_*.cpp` files in [examples](examples) are shorter, and show how to call each part of the API.

## Building and testing

The library is header-only. To use it from CMake, add this repository and link `mmj::numerics`.
The tests, benchmarks and docs are not built in that case unless you ask for them, and every option
and target is prefixed (`MMJ_NUMERICS_*`, `mmj_numerics_*`), so they can't clash with your own.

```sh
cmake --preset release && cmake --build --preset release && ctest --preset release
cmake --preset asan    && cmake --build --preset asan    && ctest --preset asan
ctest --preset accuracy    # after the release build: exhaustive sweeps, several minutes
```

The tests use GoogleTest, which CMake downloads at configure time. Unit tests (label `unit`) take
under a second. The examples (label `example`) run as tests too, and pass when they exit with 0. The accuracy sweeps (label `accuracy`) try every 32-bit input for each
transform, so they run in Release builds only.

## CUDA

The conversions, the transforms and the single-sample form of the samplers can also be called from CUDA kernels,
compiled with nvcc. CI compiles them with nvcc 13.5 and tests them on the CPU, on x86-64 and Arm, including the
instructions generated for the GPU. They have not been run or timed on a GPU yet:
[benchmarks/README.md](benchmarks/README.md#on-a-gpu) has the steps. See
[tests/numerics/cuda](tests/numerics/cuda/README.md) for how to use and test them.

## Documentation and results

The [reference page](https://mr-matthew-jones.github.io/numerics/) has the timings and the accuracy of every
function: mean, RMS and maximum ulp error, exactness, infinities and NaNs. It is served from
[docs/index.html](docs/index.html), which is built by
`tools/docs/build_docs.py` from `benchmarks/results/metrics.json`, `docs/data/accuracy.json` and `docs/data/entropy.json`,
and the files for Clang beside them. A switch at the top chooses the compiler. See
its "How measured" tab for how to rebuild them.

The [API reference](https://mr-matthew-jones.github.io/numerics/api/) is built with Doxygen and the doxygen-awesome-css theme, with the results page
beside it: configure with `-DMMJ_NUMERICS_BUILD_DOCS=ON` and build the `mmj_numerics_docs`
target, which writes `<build>/docs/html/index.html`. Comments in the headers use only
Javadoc-style commands and Markdown, so MrDocs can read them too. `.github/workflows/pages.yml` publishes the
website, with the API reference under `api/`, on every push to main.

## Licence

Apache License v2.0 with LLVM Exceptions. See [LICENSE.txt](LICENSE.txt).

Copyright © 2025–2027 Matthew Jones
