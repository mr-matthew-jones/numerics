# Accuracy

[Numerics home](https://mr-matthew-jones.github.io/numerics/) · [Transforms](transforms.md)

This page describes how the versions of each transform are tested, and gives the results.
It also compares `Exponential` with the C++ standard library.

## Contents

- [How accuracy is measured](#how-accuracy-is-measured)
  - [Platforms and `-ffast-math`](#platforms-and--ffast-math)
- [Compared with the C++ standard library](#compared-with-the-c-standard-library)

## How accuracy is measured

The accuracy tests in `tests/numerics/transform/` evaluate each version for every one of the
2<sup>32</sup> inputs and compare it with `reference`. They run in Release builds with
`ctest --preset accuracy` and take several minutes. For each version they report:

- **Exact:** the share of inputs whose result equals the reference bit for bit.
- **Unique:** the number of distinct output values.
- **Entropy and loss:** the Shannon entropy of the output in bits, treating each input as equally
  likely, and how far it falls short of the 32 bits of the input. A version that merges many
  inputs into one output loses entropy, even if each output is close to the reference. It is measured
  by counting how often each value occurs over all inputs. `tools/docs/run_entropy.py` measures `reference` too.
- **Quality:** entropy as a percentage of the input's 32 bits.
- **Errors:** absolute, relative, and ulp error against the reference (mean, root mean square and
  maximum). The ulp error of each sample is rounded down to a whole number before it is
  accumulated.

Neighbouring inputs often round to the same float, so even a correctly rounded result loses some
entropy. The aim is to keep the loss small, not to reach zero. So the figure to compare is how much less entropy a
version has than `reference`. Errors can also scatter outputs and add entropy, so more entropy does not mean more accuracy.

These are the results of one run of the accuracy sweeps (GCC 13.3, Release build, x86-64).
Entropy is out of the 32 bits of the input, and the gap to the reference is worked out before rounding. Error statistics leave out infinite results. Maximum
ulp errors are whole numbers rounded down, as described above, so a maximum of 1 means an error
below 2 ulp.

| Version | Inputs | Exact | Distinct outputs | Entropy (bits) | Lost beyond the reference (bits) | Mean ulp | Max ulp |
|---|---|---:|---:|---:|---:|---:|---:|
| `CosineHemisphere::standard` | all | 59.1% | 12,582,912 | 23.5 | 0.6 | 3.56 | 125,829,120 |
| `CosineHemisphere::improved` | all | 73.0% | 46,137,344 | 24.0 | < 0.1 | 0.29 | 8,388,608 |
| `CosineHemisphere::accurate` | all | 86.8% | 46,137,344 | 24.0 | < 0.1 | 0.13 | 1 |
| `UniformHemisphere::standard` | all | 70.5% | 9,267,494 | 22.6 | 0.5 | 2.00 | 16,711,551 |
| `UniformHemisphere::improved` | all | 91.0% | 41,951,217 | 23.2 | < 0.1 | 0.11 | 11,863,283 |
| `UniformHemisphere::accurate` | all | 86.6% | 41,945,939 | 23.1 | < 0.1 | 0.13 | 1 |
| `UniformHemisphereF::standard` | all, rounded | 76.7% | 9,267,494 | 22.6 | < 0.1 | 0.49 | 512 |
| `UniformHemisphereF::accurate` | all, rounded | 78.7% | 9,373,506 | 22.6 | < 0.1 | 0.21 | 1 |
| `UniformHemisphereComplementF::standard` | all, rounded | 69.8% | 9,250,812 | 22.6 | 0.6 | 2.01 | 16,711,551 |
| `UniformHemisphereComplementF::accurate` | all, rounded | 78.7% | 41,872,898 | 23.1 | < 0.1 | 0.21 | 1 |
| `UniformSphere::standard` | all | 55.5% | 9,250,812 | 22.5 | 0.7 | 4.42 | 125,829,120 |
| `UniformSphere::improved` | all | 72.3% | 37,679,747 | 23.1 | < 0.1 | 0.28 | 2 |
| `UniformSphere::accurate` | all | 86.6% | 37,752,841 | 23.1 | < 0.1 | 0.13 | 1 |
| `Exponential::standard` | all | 22.9% | 16,777,216 | 23.9 | 1.8 | 4.70 | 16,646,144 |
| `Exponential::accurate` | all | 78.4% | 110,270,077 | 25.7 | < 0.1 | 0.22 | 1 |
| `Gumbel::standard` | all | 34.3% | 33,955,732 | 24.6 | 1.9 | 5.43 | 16,709,657 |
| `Gumbel::accurate` | all | 59.7% | 153,829,417 | 26.1 | 0.4 | 0.42 | 3 |
| `Lognormal::standard` | all | 42.4% | 27,547,491 | 24.4 | 1.1 | 1.50 | 15,186,223 |
| `Lognormal::improved` | all | 64.4% | 39,605,424 | 25.0 | 0.6 | 0.50 | 23 |
| `Lognormal::accurate` | all | 99.3% | 83,236,298 | 25.5 | < 0.1 | 0.01 | 1 |
| `Normal::standard` | all | 25.3% | 28,635,380 | 24.5 | 2.0 | 5.74 | 16,755,988 |
| `Normal::improved` | all | 57.0% | 134,731,230 | 25.9 | 0.6 | 0.46 | 6 |
| `Normal::accurate` | all | 99.1% | 175,556,548 | 26.5 | < 0.1 | 0.01 | 1 |
| `NormalF::standard` | all, rounded, except 0 and 1 | 38.1% | 28,635,378 | 24.5 | 0.3 | 0.81 | 6 |
| `NormalF::accurate` | all, rounded, except 0 and 1 | 99.1% | 37,901,302 | 24.7 | < 0.1 | 0.01 | 1 |
| `NormalPolarScaleClassical::standard` | all except zero | 58.1% | 60,381,181 | 24.8 | 0.8 | 2.09 | 16,711,552 |
| `NormalPolarScaleClassical::accurate` | all except zero | 71.5% | 97,636,390 | 25.4 | 0.2 | 0.29 | 2 |
| `NormalPolarScaleModified::standard` | all except zero | 59.0% | 7,611,564 | 22.6 | 0.2 | 2.14 | 11,863,283 |
| `NormalPolarScaleModified::accurate` | all except zero | 77.2% | 14,291,380 | 22.7 | < 0.1 | 0.23 | 2 |

The very large maximum errors of the `standard` versions are where the reference is close to zero,
at the rim or the poles, and the standard formula returns zero or a value many times too large.

Two cases need care when reading the table:

- The classes with a `float` input get x · 2⁻³² rounded to `float`, for every 32-bit x. That is what a sampler would
  pass: the inputs are uniform, and a float that several x round to counts once for each. It leaves out the floats
  that never arise this way, such as those between 0 and 2⁻³². For the `accurate` versions, a separate test covers
  every float in (0, 1]. `NormalF` leaves out x = 0 and the last 128 x, which round to 0 and 1, where the result is
  infinite.
- The polar normal classes return a scale factor, not the sample itself. For small u the scale
  factor of `NormalPolarScaleModified` is close to √2 and changes slowly, so many inputs round to the
  same float even when every result is correctly rounded. The sample itself, √u times the scale
  factor, keeps the resolution.

### Platforms and `-ffast-math`

The table above is for x86-64 without `-ffast-math`. That flag lets compilers vectorise the square roots and
logarithms, with less accurate versions of them, so it changes the results as much as an instruction set does.
Each instruction set is therefore measured with and without it, as two platforms, for speed and for accuracy:
`x86_64`, `x86_64_fast`, `avx2`, `avx2_fast`, `avx512` and `avx512_fast`. The flags for each are in
`cmake/platforms.cmake`, and the test is `transform.platform_accuracy`.

These are the mean and maximum ulp errors of the `accurate` versions, over every input (GCC 13.3, glibc 2.39):

| Class | Default | x86-64, `-ffast-math` | AVX2, `-ffast-math` | AVX-512, `-ffast-math` |
|---|---:|---:|---:|---:|
| `CosineHemisphere` | 0.13, 1 | 0.45, 4 | 0.44, 3 | 0.30, 2 |
| `UniformHemisphere` | 0.13, 1 | 0.13, 1 | 0.13, 1 | 0.32, 2 |
| `UniformHemisphereF` | 0.21, 1 | 0.51, 4 | 0.50, 4 | 0.36, 2 |
| `UniformHemisphereComplementF` | 0.21, 1 | 0.51, 4 | 0.50, 4 | 0.36, 2 |
| `UniformSphere` | 0.13, 1 | 0.13, 1 | 0.13, 1 | 0.32, 2 |
| `Exponential` | 0.22, 1 | 0.71, 4 | 0.71, 4 | 0.71, 4 |
| `Gumbel` | 0.42, 3 | 0.45, 3 | 0.41, 3 | 0.40, 3 |
| `Lognormal` | 0.01, 1 | 0.01, 1 | 0.01, 1 | 0.01, 1 |
| `Normal` | 0.01, 1 | 0.01, 1 | 0.01, 1 | 0.01, 1 |
| `NormalF` | 0.01, 1 | 0.01, 1 | 0.01, 1 | 0.01, 1 |
| `NormalPolarScaleClassical` | 0.29, 2 | 0.75, 7 | 0.74, 6 | 0.62, 6 |
| `NormalPolarScaleModified` | 0.23, 2 | 0.68, 5 | 0.67, 5 | 0.57, 4 |

- Without `-ffast-math`, the `accurate` versions give the same errors on all three instruction sets, except
  `Gumbel`: its mean falls from 0.42 to 0.38 ulp with AVX2 and AVX-512, where the polynomials use fused multiply-adds.
- With it, they still have no large errors anywhere in the range. The large errors of the `standard` versions come
  from the formula, so they stay.
- `Normal::accurate`, `NormalF::accurate` and `Lognormal::accurate` give the same errors on every platform, because they work in `double` and
  round once at the end. A plain loop over them is about as fast with `-ffast-math` as without: 4.3 ns against 4.8 ns for `Normal` on x86-64. For many values at once,
  `NormalSampler2D` has a batch form that is written to vectorise.
- `UniformHemisphereComplementF::accurate` is not finite with `-ffast-math` on x86-64 and AVX2 for the 4,194,303
  smallest subnormal inputs, below about 6 × 10⁻³⁹. There the compiler computes √x from an estimate of 1/√x, which
  overflows. Integers scaled to [0, 1] never give inputs that small, so the results do not include them.
- The errors depend on the compiler and its maths library, so measure them for yours.
- When GCC links a program with `-ffast-math`, the program may also treat subnormal numbers as zero. The figures do
  not include that, because the flag was given only to the compiler.

The [results page](index.html#transforms) has every version, with the timings, for GCC and for Clang.

## Compared with the C++ standard library

`std::exponential_distribution<float>` is measured beside `Exponential` as the version `language`. The C++
standard does not fix the algorithm, so this is about GCC's standard library, libstdc++ 13. It computes −ln(1 − u) in `float`, the same
formula as `Exponential::standard`, with u rounded to nearest instead of down. Over all 2³² inputs, with GCC 13.3:

| | `language` | `standard` | `accurate` |
|---|---:|---:|---:|
| Equal to `reference` | 34.70% | 22.85% | 78.38% |
| Mean error, ulp | 4.08 | 4.70 | 0.22 |
| Largest error, ulp | 16,646,144 | 16,646,144 | 1 |
| Largest output | 16.64 | 16.64 | 22.18 |
| Nonzero inputs that give 0 | 128 | 128 | 0 |

- **Speed.** With GCC the three take about the same time. With Clang 18 and GCC 13's library, `language` takes 60 ns
  or more against 4 ns, but not because of the logarithm of the random value. On every draw, `std::generate_canonical`
  also works out how many random bits the generator gives per call, as log(max − min + 1) / log(2) in `long double`. Both
  logarithms are of constants, the same for every draw. GCC evaluates them once, when it compiles. Clang computes them
  again on each draw, though Clang 23 can move them out of a loop.
- **GCC 16's library** no longer has those logarithms, and `language` takes about 4 ns with Clang 23. The table above is the same for it.
  It differs only for the last 128 inputs, which round to 1: it discards them and draws again, where GCC 13's uses the float below 1.
  [How measured](index.html#method) has the times.
- **Structured samples.** The C++ classes take a generator, not a number, so a stratified or low-discrepancy sample
  has to be wrapped in one. `std::normal_distribution` in libstdc++ also rejects samples and keeps a spare result between calls.

---

Previous: [Sampling from a random number generator](sampling.md) · Next: [Prior art, and what is new here](prior-art.md)

Copyright © 2025–2027 Matthew Jones
