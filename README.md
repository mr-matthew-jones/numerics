# Numerics

Integer-to-float conversion with an explicit rounding direction, and fixed-point to float
conversion, for C++20.

A plain `static_cast<float>(x)` from a wide integer rounds to nearest. Sometimes you need a
guaranteed bound instead: a float no greater than `x` (round down), no less than `x` (round up), or
toward zero. Changing the floating-point environment with `fesetround` to get that is slow and
affects unrelated code. `round_cast` gets the same result with a few integer operations before an
ordinary cast, and doesn't touch the floating-point environment.

`fixed_point_cast` builds on it. It maps an unsigned 0.N fixed-point value, such as a 32-bit random
or quasi-random sample, to a float in one of four ranges, with the same choice of rounding.

Everything is header-only C++20 in namespace `mmj::numerics` and depends only on the standard
library. CI tests it with Clang 18. It has also passed its tests with GCC 11 and later, Clang 16
and later, and MSVC and clang-cl from Visual Studio 2022. It is a sister library to
[Scalable Containers](https://github.com/mr-matthew-jones/scalable-containers).

> **Status:** pre-release. The API may still change before the first tagged release.

## Example

```cpp
#include <cstdint>
#include "numerics/fixed_point.hpp"   // includes round_cast.hpp

using namespace mmj::numerics;

std::uint64_t n = 0x1234'5678'9abc'def1;

float lo = round_cast<float, round_direction::down>(n);   // lo <= n
float hi = round_cast<float, round_direction::up>(n);     // hi >= n, and hi is lo or the next float up
float d  = round_down<float>(n);                          // the same as lo, by name

std::uint32_t bits = 0xffff'ffffu;
float u = fixed_point_cast<float>(bits);                  // [0, 1): rounds down, so never 1.0f
float s = fixed_point_cast<float, fixed_range::split, round_direction::nearest>(bits);  // [-0.5, 0.5)
```

## What's included

| Header | Contents |
|---|---|
| `numerics/round_cast.hpp` | `round_down`, `round_up`, `round_truncate`, `round_nearest`, and `round_cast<Float, round_direction>` as a single entry point. These cover every signed and unsigned integer type from 8 to 64 bits, to `float` or `double`. |
| `numerics/fixed_point.hpp` | `fixed_point_cast<Float, fixed_range, round_direction>`. The ranges are `unit` [0, 1), `full` [-1, 1), `half` [-0.5, 0.5) and `split` [-0.5, 0.5), the last wrapped at 0.5 so that precision is highest near both ends of the original interval. |
| `numerics/distribution/*.hpp` | Experimental. Sample transforms from a 32-bit input (cosine and uniform hemisphere, uniform sphere, exponential, normal by the polar method), each with standard and more accurate variants. See [docs/distributions.md](docs/distributions.md). These are not yet part of the planned first release. |

The rounding is exact. The tests compare every function with a slow reference implementation for
all 16 integer and float pairings, exhaustively for 8 and 16-bit inputs.

## Building and testing

The library is header-only. To use it from CMake, add this repository and link `mmj::numerics`.

```sh
cmake --preset release && cmake --build --preset release && ctest --preset release
cmake --preset asan    && cmake --build --preset asan    && ctest --preset asan
ctest --preset accuracy    # after the release build: exhaustive sweeps, several minutes
```

The tests use GoogleTest, which CMake downloads at configure time. Unit tests (label `unit`) take
under a second. The accuracy sweeps (label `accuracy`) try every 32-bit input for each
distribution, so they run in Release builds only.

## Documentation and results

[docs/index.html](docs/index.html) is the reference page, with the timings and the accuracy of every
function: mean, RMS and maximum ulp error, exactness, infinities and NaNs. It is built by
`tools/docs/build_docs.py` from `benchmarks/results/metrics.json` and `docs/data/accuracy.json`; see
its "How measured" tab for how to rebuild them.

The API reference is built with Doxygen and the doxygen-awesome-css theme, with the results page
beside it: configure with `-DMMJ_BUILD_DOCS=ON` and build the `docs` target, which writes
`<build>/docs/html/index.html`. Comments in the headers use only Javadoc-style commands and
Markdown, so MrDocs can read them too.

## Licence

Apache License v2.0 with LLVM Exceptions. See [LICENSE.txt](LICENSE.txt).
