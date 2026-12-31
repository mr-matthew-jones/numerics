# Transforms

[Numerics home](https://mr-matthew-jones.github.io/numerics/)

The headers in `include/mmj/numerics/transform/` turn one uniformly distributed sample into the
value that a sampling routine needs: the cosine of the polar angle for a cosine-weighted
hemisphere, the radius of a point on the unit sphere, an exponential variate, and so on. Each
transform comes in several versions. They differ only in how much precision they keep. The
`accurate` versions are designed to keep the most.

The input is usually a 32-bit unsigned integer `x`. It is read as a 0.32 fixed-point number, so
it stands for the uniform value u = x · 2⁻³² in [0, 1) (see [Terms](#terms)). This is the natural
output of a random number generator, a low-discrepancy sequence or a blue-noise table. A few classes
take a `float` in [0, 1] instead. The conversions underneath are described in
[Rounding and conversion](conversion.md).

The transforms are designed for stratified and quasi-random input. Every version is a fixed
function of its one input. None of them draws an extra random bit, so the structure of a
stratified or low-discrepancy sample set carries through to the output.

## Contents

The rest of this page covers the basics:

- [Terms](#terms)
- [Quick reference](#quick-reference)
- [Selecting a version by template argument](#selecting-a-version-by-template-argument)
- [Known limitations](#known-limitations)

The details are on pages of their own:

- [Distributions and direction](quantiles.md): the density, distribution and quantile function behind each transform, and which end of the range each one reaches.
- [Keeping precision](precision.md): where the textbook formulas lose precision, and the five techniques that keep it.
- [The transforms one by one](transform-classes.md): the hemispheres, sphere, exponential, Gumbel, normal and lognormal classes, with code and a comparison of the versions of each.
- [Sampling from a random number generator](sampling.md): finished normal, exponential, lognormal, Weibull and Gumbel variates and directions.
- [Covariance and the related matrices](covariance.md): which matrix to give the 2D and 3D normal samplers, and what each one means.
- [Accuracy](accuracy.md): how it is measured, the results for every version and platform, and a comparison with the C++ standard library.
- [Prior art, and what is new here](prior-art.md): how this relates to published work, and further reading.

## Terms

The guide uses these terms throughout. The last three are the independent ideas that the
transforms combine: the direction, which end of the interval is included, and where precision is
concentrated.

| Term | Meaning |
|---|---|
| **Input step** | 2⁻³², the spacing between neighbouring values of u. |
| **Float spacing** | The distance between neighbouring `float` values: 2⁻²⁴ just below 1, much finer near 0. |
| **u** | The input as fixed point, x · 2⁻³², in [0, 1). |
| **Complement, ū** | 1 − u, computed exactly as (2³² − x) · 2⁻³², in (0, 1]. |
| **Bitwise complement, `~x`** | 2³² − 1 − x, which as fixed point is ū − 2⁻³², in [0, 1). See [technique 1](precision.md#1-take-the-complement-in-integer-arithmetic). |
| **Forward and reversed** | The direction: a forward transform uses Q(u), a reversed one Q(ū). See [Forward and reversed quantiles](quantiles.md#forward-and-reversed-quantiles). |
| **Endpoint convention** | Which end of the unit interval is included: [0, 1) or (0, 1]. See [Endpoint convention](quantiles.md#endpoint-convention). |
| **Split representation, s** | `FixedRange::Split`: s = u below ½ and s = −ū from ½, in [0, ½) \| [−½, 0). See [technique 4](precision.md#4-the-split-representation-with-log1p). |

In formulas ū and 1 − u are equal. In the description of a version's method, ū means the exact
value and 1 − u means a subtraction in floating point, which rounds.

## Quick reference

All classes are in namespace `mmj::numerics::transform`. Each one has static member functions
with the same signature:

| Function | What it is |
|---|---|
| `transform` | The one to call by default. It forwards to the recommended version, currently `accurate`. |
| `standard` | The textbook formula, evaluated in `float`. This is the baseline. |
| `improved` | A cheaper method that recovers most of the lost precision (only some classes have it). |
| `accurate` | Keeps precision across the whole range. Currently the recommended version. |
| `reference` | The same formula evaluated in `double` and rounded to `float`. The tests compare every version with it. It is not meant for production use. |

`transform` always gives the recommended function for the current release of the library. No function
is guaranteed to return the same results in every release, including the versions called by name.

An `F` at the end of a class name means that its input is a `float`. Every class returns a `float`.

| Class | Header | Input | Returns |
|---|---|---|---|
| `CosineHemisphere` | `cosine_hemisphere.hpp` | `uint32_t` | cos θ = √ū, the z component of a cosine-weighted direction on the hemisphere |
| `UniformHemisphere` | `uniform_hemisphere.hpp` | `uint32_t` | sin θ = √(1 − u²), the distance from the axis of a uniformly distributed direction with z = u |
| `UniformHemisphereF` | `uniform_hemisphere.hpp` | `float` u | √(1 − u²) |
| `UniformHemisphereComplementF` | `uniform_hemisphere.hpp` | `float` u | √(1 − ū²) = √(u(2 − u)) with ū = 1 − u, the same with z = ū, so the caller supplies the complement |
| `UniformSphere` | `uniform_sphere.hpp` | `uint32_t` | sin θ = √(1 − z²), the distance from the axis of a uniformly distributed point on the sphere with z = 1 − 2u |
| `Exponential` | `exponential.hpp` | `uint32_t` | −ln ū, an exponential variate with rate 1 |
| `Normal` | `normal.hpp` | `uint32_t` | Φ⁻¹(u), a standard normal variate |
| `NormalF` | `normal.hpp` | `float` u | Φ⁻¹(u), for a u that is already a `float`. Prefer `Normal` if you have the random bits: they keep the tail precise |
| `Gumbel` | `gumbel.hpp` | `uint32_t` | −ln(−ln u), a standard Gumbel variate |
| `Lognormal` | `lognormal.hpp` | `uint32_t` | exp(Φ⁻¹(u)), a standard lognormal variate |
| `NormalPolarScaleClassical` | `normal_polar_scale.hpp` | `uint32_t` | √(−2 ln u / u), the radius scale factor of the Marsaglia polar method, which maps a point of the unit disc with squared radius u to a normal variate in the plane |
| `NormalPolarScaleModified` | `normal_polar_scale.hpp` | `uint32_t` | √(−2 ln ū / u), the same with the opposite direction, so that the origin stays at the origin |

## Selecting a version by template argument

To use one version, call it by name, such as `NormalPolarScaleClassical::accurate(x)`. Code that runs over several
versions, such as a test or a benchmark, can select them with `transform/accuracy.hpp` instead:

```cpp
#include <mmj/numerics/transform/accuracy.hpp>

float y = evaluate<NormalPolarScaleClassical, Accuracy::Accurate>(x);  // NormalPolarScaleClassical::accurate(x)

static_assert(!HasAccuracy<NormalPolarScaleClassical, Accuracy::Improved>);  // not all classes have all versions

for_each_accuracy<UniformSphere>([&]<Accuracy A>(AccuracyConstant<A>) {
    run(to_string(A), evaluate<UniformSphere, A>);             // each version the class has
});
```

`Accuracy` is `Standard`, `Improved`, `Accurate` or `Reference`. It works with any class that has static
functions of those names, so your own classes can use it too. Asking for a version that a class does
not have is a compile error.

## Known limitations

- `NormalPolarScaleClassical::accurate(0)` and `NormalPolarScaleClassical::standard(0)` return infinity, because u = 0 has
  no finite image under the classical polar method. Exclude x = 0, or handle it, when using that class.
  `NormalPolarScaleModified::accurate(0)` returns the limit, √2. `NormalPolarScaleModified::standard(0)` and
  `NormalPolarScaleModified::reference(0)` return NaN, because they compute 0/0 there, so the accuracy
  tests of both classes cover all inputs except zero.
- `NormalPolarScaleClassical::standard` and `NormalPolarScaleModified::standard` round u to nearest, so the last 128
  inputs, 0xffffff80 and above, give u = 1. There the classical one returns 0 and the modified one
  infinity. They are baselines only.
- The 32-bit `accurate` versions use only integers, some of them 64-bit, and `float`, except that `Normal::accurate`
  and `Lognormal::accurate` use `double`; their `improved` versions do not. `NormalF::accurate` uses `double` too, and `NormalF::standard` does not. Some baselines
  compute part of the formula in `double`: `standard` in the polar normal classes, and
  `UniformHemisphere::improved`. On hardware where `double` is slow or unavailable, such as most
  GPUs, timing and accuracy will differ from the figures here.
- Without AVX-512, `UniformHemisphere::accurate` and `UniformSphere::accurate` are not vectorised,
  because they convert a 62- or 63-bit integer. They take about as long there as `reference`, which is.
- The `improved` versions of `CosineHemisphere` and `UniformHemisphere` use the bitwise
  complement `~x`, so they are one input step away from the reference. They are valid samplers,
  but part of their reported error comes from that offset.

---

Next: [Distributions and direction](quantiles.md)

Copyright © 2025–2027 Matthew Jones
