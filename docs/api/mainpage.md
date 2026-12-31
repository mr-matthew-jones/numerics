# Numerics {#mainpage}

A header-only C++20 library for CPU and GPU (CUDA), in namespace `mmj::numerics`, depending only on the standard library.

**Supported platforms:** x86-64 and 64-bit Arm CPUs, and NVIDIA GPUs with CUDA. The GPU code is tested on a CPU, but has not
run on a real GPU yet. The [README](https://github.com/mr-matthew-jones/numerics#supported-platforms)
lists the compilers and what is tested.

- **round_cast** (`mmj/numerics/conversion/round_cast.hpp`): integer to `float` or `double`,
  rounding down, up, to nearest or towards zero, by working on the integer bits. It neither reads
  nor changes the floating-point environment, and it costs about the same as a `static_cast`.
- **fixed_point_cast** (`mmj/numerics/conversion/fixed_point.hpp`): an unsigned fixed-point sample to
  a float in [0, 1), [−1, 1), [−½, ½) or [0, ½) \| [−½, 0), with one rounding, so the unit range never returns 1.0.
- **Transforms** (`mmj/numerics/transform/*.hpp`, namespace `mmj::numerics::transform`):
  one uniform sample to the value a sampler needs, such as cos θ for a cosine-weighted hemisphere
  or an exponential variate. Call `transform`, which forwards to the recommended version. Each class
  also has a `standard`, sometimes an `improved`, and an `accurate` version by name, measured against
  a `double` `reference` over every input.
- **Sampling** (`mmj/numerics/sampling/*.hpp`, namespace `mmj::numerics::sampling`): any source of random
  32-bit values, such as `std::mt19937`, to normal, exponential, lognormal, Weibull or Gumbel variates, or normal 2D and 3D points, with parameters as in the C++ standard library, or to a direction on the hemisphere or sphere.

`mmj/numerics.hpp` includes all of them. To compile less, include only the headers you use.

The transforms are designed for stratified and low-discrepancy input. Each output is
a fixed function of its one input, with no extra random bits.

## Guides

The [Numerics website](https://mr-matthew-jones.github.io/numerics/) has guides to
[rounding and conversion](https://mr-matthew-jones.github.io/numerics/conversion.html),
[transforms](https://mr-matthew-jones.github.io/numerics/transforms.html) and
[how fast normal sampling converges](https://mr-matthew-jones.github.io/numerics/convergence.html).

## Results

[Accuracy and timing results](results.html) is an interactive page with the timings of every
function and the full statistics of every accuracy sweep: mean, RMS and maximum ulp error,
exactness, entropy, infinities and NaNs. Each class's documentation links to its own section.

## Example

```cpp
#include <mmj/numerics/conversion/round_cast.hpp>
#include <mmj/numerics/transform/exponential.hpp>
using namespace mmj::numerics;

std::uint64_t n = 0x1234'5678'9abc'def1;
float lo = round_down<float>(n);   // largest float <= n
float hi = round_up<float>(n);     // smallest float >= n

std::uint32_t bits = 0x8000'0000;  // one stratified sample
float x = transform::Exponential::transform(bits);
```

---

Copyright © 2025–2027 Matthew Jones
