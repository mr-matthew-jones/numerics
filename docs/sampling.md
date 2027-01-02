# Sampling from a random number generator

[Numerics home](https://mr-matthew-jones.github.io/numerics/) · [Transforms](transforms.md)

The headers in `include/mmj/numerics/sampling/` are a layer above the transform classes. They
take a [random source](#random-sources), such as `std::mt19937` or a low-discrepancy
sequence, and return a finished sample: normal, exponential, lognormal, Weibull or Gumbel variates, or a direction. The transform classes
always give the standard form of a distribution, such as mean 0 and standard deviation 1. The samplers add the parameters.

`NormalSampler`, `NormalSampler2D`, `NormalSampler3D`, `ExponentialSampler`, `LognormalSampler`, `WeibullSampler` and `GumbelSampler` are objects that hold their [parameters](#parameters). Call one with a generator to draw
from it, as in `normal(next)`, or call the static `canonical(next)` for the standard distribution. The other samplers have no
parameters, only a static `sample(next)`.

The same seven also have `sample<Size>(next)`, which returns a `std::array` of `Size` results, and `sample(out, next)`, which fills a span. A result
of `NormalSampler2D` is a 2D point, one of `NormalSampler3D` a 3D point, and one of the others a `float`.

Symbols such as u and ū are explained under [Terms](transforms.md#terms). The matrices that the 2D and 3D normal samplers take are explained in
[Covariance and the related matrices](covariance.md).

## Contents

- [Random sources](#random-sources)
- [Parameters](#parameters)
- [Normal variates](#normal-variates)
- [Exponential variates](#exponential-variates)
- [Lognormal variates](#lognormal-variates)
- [Weibull variates](#weibull-variates)
- [Gumbel variates](#gumbel-variates)
- [The unit disc](#the-unit-disc)
- [Example](#example)
- [Tutorials](#tutorials)
- [Precision of the disc methods](#precision-of-the-disc-methods)

## Random sources

`next` is anything that returns one random `uint32_t` each time it is called with no arguments, as the engines of the C++ standard library do. An engine
can be passed as it is, and so can a function or a lambda:

```cpp
std::mt19937 rng;
float a = normal(rng);

auto next = [&] { return sequence.next(); };   // returns std::uint32_t
float b = normal(next);
```

The result has to be an unsigned integer of at least 32 bits. Of a wider one, such as that of `std::mt19937_64`, the low 32 bits are used.

**Too few random bits would give wrong results without a warning,** so the concept `RandomSource` rejects the sources that it can recognise:

- **`std::rand`** returns an `int` with at most 31 random bits, and only 15 with MSVC. It does not compile.
- **Engines that do not cover 32 bits,** such as `std::minstd_rand`, do not compile either. Wrap them in the standard library's adapter:
  `std::independent_bits_engine<std::minstd_rand, 32, std::uint32_t>`.

**For 2D points,** such as those of a low-discrepancy or blue-noise sequence, return x and then y. The disc, the directions and `NormalSampler2D`
call `next` twice for each point, so a new sample always starts with a new point. `NormalSampler3D` calls it three times, for x, y and then z. This adapter does it for a sequence that gives whole points:

```cpp
auto next = [&, p = std::array<std::uint32_t, 2>{}, second = false]() mutable {
    second = !second;
    if (second)
        p = sequence.next_point();
    return second ? p[0] : p[1];
};
```

Keep one such `next` for all the samples, and pass it by name, so that it is not copied halfway through a point.

## Parameters

The parameters work as they do in the standard library's distributions:

```cpp
NormalSampler<> normal{5.0f, 2.0f};                   // mean 5, standard deviation 2
float a = normal(next);
float b = normal(next, {0.0f, 3.0f});                 // other parameters, for this call only
float z = NormalSampler<>::canonical(next);           // mean 0, standard deviation 1; needs no object

NormalSampler2D<> normal2d{5.0f, 2.0f};               // the same, as 2D points
NormalVariates p = normal2d(next);                      // p.x, p.y
NormalSampler3D<> normal3d{5.0f, 2.0f};               // and as 3D points
NormalVariates3D q = normal3d(next);                  // q.x, q.y, q.z

ExponentialSampler exponential{0.5f};        // rate 0.5, so mean 2
float e = exponential(next);
float s = ExponentialSampler::canonical(next);        // rate 1
```

| Sampler | Parameters | Defaults | Each variate is | Like |
|---|---|---|---|---|
| `NormalSampler` | `mean()`, `stddev()` | 0, 1 | mean + stddev · z | `std::normal_distribution<float>` |
| `NormalSampler2D`, `NormalSampler3D` | `mean()`, `cholesky_factor()` | 0, the identity | mean + stddev · z, or mean + L · z [with a covariance](#with-a-covariance) or [any matrix](#from-any-matrix) | `std::normal_distribution<float>`, for each coordinate |
| `ExponentialSampler` | `lambda()` | 1 | z · (1/λ), with 1/λ worked out once | `std::exponential_distribution<float>` |
| `LognormalSampler` | `mean()`, `stddev()`, of the logarithm | 0, 1 | exp(mean + stddev · z), for the normal z | `std::lognormal_distribution<float>` |
| `WeibullSampler` | `shape()`, `scale()` | 1, 1 | scale · z^(1/shape), for the exponential z, with 1/shape worked out once | `std::weibull_distribution<float>` |
| `GumbelSampler` | `location()`, `scale()` | 0, 1 | location + scale · z | `std::extreme_value_distribution<float>` |

- **z is the canonical variate,** the one that the transform layer gives, in `float`. `canonical(next)` returns z, and so does a sampler
  with the default parameters. For the lognormal, z is the normal variate before it is rounded, and the canonical variate is exp(z).
- **`canonical` never uses the parameters,** even when it is called on an object, as in `normal.canonical(next)`. Every other way to
  draw needs an object and uses them.
- **The cost** is one multiplication for each variate, and one addition for the normal, lognormal and Gumbel ones. No sample needs a division, except where
  an exponential rate or a Weibull shape is given for one call.
- **Unlike the standard classes,** a sampler keeps nothing but its parameters between calls. So it has no `reset()`, and threads can share
  one object.

## Normal variates

There are three classes:

| Class | Returns | Method |
|---|---|---|
| `NormalSampler<Real>` | One `float` from each number | The inverse of the distribution function |
| `NormalSampler2D<Method, Real>` | `NormalVariates`, a 2D point | A choice of five |
| `NormalSampler3D<Real>` | `NormalVariates3D`, a 3D point | The inverse of the distribution function |

**`NormalSampler` is the one to start with.** Each variate depends on one number only, so nothing is rejected or wasted, and structured
samples keep their structure:

```cpp
NormalSampler<> normal{5.0f, 2.0f};
float n = normal(next);
```

**`NormalSampler2D`** gives points of the 2D normal distribution, with independent x and y. The polar methods are there because they make two
variates at once, from a point of a disc. A class that returned one of them would have to throw the other away, or store it as
`std::normal_distribution` does:

```cpp
NormalSampler2D<NormalMethod::PolarModified, float> polar{5.0f, 2.0f};
NormalVariates g = polar(next);    // g.x, g.y
auto six = polar.sample<6>(next);  // six points, as a std::array<NormalVariates, 6>
```

Its default method is the inverse distribution function too, which gives the same variates as two calls of `NormalSampler`.

`Method` chooses how they are made. Every method has the same distribution, takes the same generator and returns the same
type, so changing it is a one-word change:

| `NormalMethod` | Use it for | Input points drawn per result | Tail reaches |
|---|---|---|---|
| `InverseCDF`, the default | Any generator, and the best choice for a structured one | 1 | 6.34σ, each variate |
| `PolarModified` | Independent random numbers, or a longer tail | 1.27 on average | 9.15σ, the radius |
| `PolarClassical` | The same: the textbook polar method | 1.27 on average | 9.27σ, the radius |
| `ConcentricModified` | Structured points, when you want them to pass through the disc | 1 | 6.56σ, the radius |
| `ConcentricClassical` | Comparison with `ConcentricModified` | 1 | 9.42σ, the radius |

- **With independent random numbers,** the quality is the same, so choose by speed.
- **With structured points,** `InverseCDF` has the least error on average, and the `Polar` methods lose much of the benefit.
  See [How fast normal sampling converges](convergence.md) for the measurements and charts.
- **Which input drives which output:** with `InverseCDF`, x depends only on the first number and y only on the
  second. The other methods mix the two. The structure of a point is kept within each result,
  and not across them. For a sequence with three dimensions, use `NormalSampler3D`, and with more, `Normal` on each.

`Real` is the type of the arithmetic, `double` by default. With `float`, only integers and `float` are used.

**For many points, use a batch.** `sample(out, next)` of `NormalSampler2D` fills a span of
`NormalVariates`. It gives the same points as drawing them one at a time, from the same calls to
`next`, but it works on up to 256 at a time in separate loops. That avoids mispredicted
branches, and lets the compiler vectorise each step where it can. The logarithm needs
`-ffast-math` for that, and the results can then differ from single samples in the last few bits. The drawing needs a `next`
that the compiler can inline and that hashes a counter, rather than one like `std::mt19937`, where each
state depends on the one before.

`NormalSampler` has the same form for a span of `float`, and `NormalSampler3D` for one of `NormalVariates3D`.

Drawing and mapping one pair of variates in `float`, with SplitMix64 as the generator (GCC 13):

| `NormalMethod` | One at a time | Batch | Batch, AVX2 and `-ffast-math` | Batch, AVX-512 and `-ffast-math` |
|---|---:|---:|---:|---:|
| `InverseCDF` | 10.4 ns | 9.7 ns | 4.3 ns | 2.7 ns |
| `PolarModified` | 10.1 ns | 7.7 ns | 4.8 ns | 3.1 ns |
| `PolarClassical` | 10.4 ns | 8.0 ns | 5.3 ns | 3.2 ns |
| `ConcentricModified` | 17.6 ns | 16.4 ns | 6.4 ns | 3.4 ns |
| `ConcentricClassical` | 18.0 ns | 16.9 ns | 6.7 ns | 3.6 ns |

The [results page](index.html#samplers) has every build, with GCC and with Clang.

### 3D points

`NormalSampler3D` gives points of the 3D normal distribution, such as the steps of a Brownian motion, thermal velocities or random offsets:

```cpp
NormalSampler3D<> normal{5.0f, 2.0f};                  // the same mean and standard deviation for each coordinate
NormalVariates3D p = normal(next);                     // p.x, p.y, p.z
NormalSampler3D<> around{NormalVariates3D{1.0f, 2.0f, 3.0f}, 0.5f}; // a mean for each

std::vector<NormalVariates3D> many(1000);
normal.sample(many, next);                             // 1000 points at once
```

It takes three numbers from `next` for each point, and gives the same variates as three calls of `NormalSampler`. There is no choice
of method, because the polar methods make variates in pairs.

### With a covariance

`NormalSampler2D`, with any method, and `NormalSampler3D` can take a covariance matrix in place of the standard deviation. The coordinates can then have different
spreads and depend on each other, as for anisotropic pixel filters and jitter, correlated noise and Gaussian splats:

```cpp
NormalSampler2D<> filter{NormalVariates{0.0f, 0.0f}, Covariance2D{.xx = 4.0f, .xy = 1.0f, .yy = 2.0f}};
NormalSampler3D<> splat{NormalVariates3D{1.0f, 2.0f, 3.0f}, Covariance3D{.xx = 4.0f, .xy = 1.0f, .yy = 2.0f, .zz = 0.25f}};
NormalVariates3D p = splat(next);

NormalSampler3D<> same{splat.mean(), splat.cholesky_factor()};  // from the Cholesky factor, if you have it already
```

- **The matrix is symmetric,** so only its upper triangle is given. The diagonal holds variances, which are squares of standard deviations.
  What is left out is that of the identity: 1 on the diagonal and 0 elsewhere.
- **The constructor factors it once,** into L · Lᵀ, where L is lower-triangular (Cholesky). Each point is then mean + L · z, for the standard point z.
  Keep the sampler, instead of making one for each point. If you have L, pass it as a `CholeskyFactor2D` or `CholeskyFactor3D`.
- **Without a covariance,** a branch skips the matrix. It always goes the same way for one sampler, so it costs little.
- **A singular covariance works,** such as that of a flat splat. One that is impossible, such as a correlation above 1, fails an assertion in debug builds.
- **With structured points,** y depends on the first two numbers and z on all three.

### From any matrix

If you have a matrix A that carries the standard distribution to the one you want, pass that instead of a covariance. A Gaussian splat with a rotation and a scale
for each of its axes is an example. The columns of A are where the standard axes go:

```cpp
// r0, r1 and r2 are the columns of the rotation, and s holds the scales.
const auto scaled = [](NormalVariates3D v, float k) { return NormalVariates3D{k * v.x, k * v.y, k * v.z}; };
NormalSampler3D<> splat{centre, LinearTransform3D::from_columns(scaled(r0, s.x), scaled(r1, s.y), scaled(r2, s.z))};
NormalVariates3D p = splat(next);

NormalSampler2D<> filter{NormalVariates{0.0f, 0.0f}, LinearTransform2D{.xx = 2.0f, .xy = -0.5f, .yx = 1.0f, .yy = 1.0f}};  // or row by row
```

- **The distribution is that of mean + A · z,** with the covariance A · Aᵀ, **but the points are not.** The constructor works out the lower-triangular L with
  L · Lᵀ = A · Aᵀ, and each point is mean + L · z, as with a covariance. So sampling costs the same, and `cholesky_factor()` returns L.
- **With independent random numbers,** that makes no difference. With structured points, the numbers from `next` do not follow the columns of A. If you need
  that, draw from `canonical(next)` and apply A yourself.
- **Any finite values are allowed.** The columns can have any lengths and need not be perpendicular. The matrix can reflect, and a singular one puts the points on a
  plane or a line.
- **It is more precise than passing the covariance,** because it never squares A. That matters for thin splats: in `float`, a covariance loses a thickness
  below about 1/4000 of the width.

## Exponential variates

`ExponentialSampler` applies the [`Exponential`](transform-classes.md#exponential) transform to one number from `next`, and
multiplies by 1/λ:

```cpp
ExponentialSampler exponential{sigma_t};
float distance = exponential(next);
```

Each variate is a function of one number and none is rejected, so it suits structured samples as `InverseCDF`
does. The tail reaches 22.18/λ. Its batch form, `sample(out, next)`, fills a span of `float`.
For many values with `-ffast-math`, prefer it. Whether GCC 13 vectorises a loop of single draws depends on how the loop
is written, and the batch form does not have that problem. For a `uint32_t` that you already have,
call `Exponential::transform(x)` and divide by λ.

## Lognormal variates

A lognormal variate is the exponential of a normal one, so it is always positive. It suits quantities that vary by a factor
rather than by an amount, such as particle sizes, roughness and other material parameters:

```cpp
LognormalSampler<> lognormal{-1.0f, 0.5f};    // the logarithm has mean −1 and standard deviation ½
float radius = lognormal(next);
```

**`mean` and `stddev` describe the logarithm,** not the variate. `std::lognormal_distribution` has the same two parameters, called m and s.
The median of the variates is exp(mean), and their mean is exp(mean + stddev²/2). To give the variates themselves a mean M and a standard
deviation D, use stddev² = ln(1 + D²/M²) and mean = ln M − stddev²/2.

Each variate is a function of one number and none is rejected, so it suits structured samples as `InverseCDF` does. With the default parameters it
is [`Lognormal::transform(x)`](transform-classes.md#lognormal).

`Real` is the type of the arithmetic, `double` by default, and it matters more here than for the normal variates. An exponential turns
an absolute error of its argument into a relative error of the result. In `double` the result is within 1 ulp. In `float`
it is off by 0.5 ulp on average, but by up to 23 ulp in the tails, and by more for a larger `mean` or `stddev`.

## Weibull variates

`WeibullSampler` raises the exponential variate to the power 1/shape and multiplies by the scale:

```cpp
WeibullSampler<> wind{2.0f, 8.0f};    // shape 2, scale 8
float speed = wind(next);
```

The Weibull distribution models wind speeds and times to failure. `std::weibull_distribution`
calls the shape a and the scale b. The shape decides what the distribution looks like:

- **Below 1,** most variates are small and the tail is long. For times to failure, the risk falls with age.
- **1** is the exponential distribution, and `WeibullSampler<>{}` gives the same variates as `ExponentialSampler{}`. So there is no Weibull
  class among the transforms: the canonical one is [`Exponential`](transform-classes.md#exponential).
- **2** is the Rayleigh distribution, the length of a 2D normal vector with a standard deviation of scale/√2.
- **About 3.6** looks much like a normal distribution.

The scale is the point that 1 − 1/e of the variates, or 63%, are below. The mean is scale · Γ(1 + 1/shape).

Each variate is a function of one number and none is rejected, so it suits structured samples as `InverseCDF` does. The tail reaches
scale · 22.18^(1/shape).

`Real` is the type of the power, `double` by default. The smallest variates come from the smallest z, and there the power is sensitive to how
1/shape is rounded. With a shape of 1.5, the largest error is 2 ulp in `double` and 4 ulp in `float`.

## Gumbel variates

`GumbelSampler` draws from the type I extreme value distribution, the one of `std::extreme_value_distribution`:

```cpp
GumbelSampler flood{10.0f, 2.0f};    // location 10, scale 2
float level = flood(next);
```

It models the largest of many values, such as the highest flood of a year. The location is the mode, and the mean is
location + 0.5772 · scale. `std::extreme_value_distribution` calls the two parameters a and b.

**It also picks among weighted choices.** Add a standard Gumbel variate to the logarithm of each weight, and take the largest sum. Item i
wins with probability wᵢ / Σw. This Gumbel-max trick takes one pass, and needs neither the sum of the weights nor a table:

```cpp
float best = -INFINITY;
std::size_t choice = 0;
for (std::size_t i = 0; i < n; ++i)
    if (const float key = log_weight[i] + GumbelSampler::canonical(next); key > best)
        best = key, choice = i;
```

Each variate is location + scale · z for z = [`Gumbel::transform(x)`](transform-classes.md#gumbel). It is a function of one number and none is rejected, so
it suits structured samples as `InverseCDF` does. It rises with the random value, where that of the standard library falls. z is always
finite, in [−3.13, 22.87].

## The unit disc

The directions, and every method of `NormalSampler2D` except `InverseCDF`, start from a point of the unit disc. Most code never sees
it. `disc.hpp` provides `DiscSampler`, with two ways to get there from two random numbers:

- **Rejection**, the default: `DiscSampler::sample(next)` flips the
  top bit of each sample to get a signed coordinate in [−1, 1), and draws points until
  x² + y² < 1. The test is an exact 64-bit integer compare, and a point is accepted with
  probability π/4, so 1.27 points are drawn on average.
- **Concentric:** `DiscSampler::sample<DiscMethod::Concentric>(next)` uses Shirley and Chiu's concentric map, which
  squeezes the whole square into the disc, so none is rejected. Its x and y are rounded to multiples of 2⁻³¹, so one very close
  to 0 has few correct digits. The `Concentric` methods of `NormalSampler2D` use the same map, but keep x and y in
  floating point, so they don't have that error.

The result is a `DiscSampler::Point`, which holds x, y and r² = x² + y² exactly in integers. `transform(p)` of each sampler
maps a point that you already have. For `NormalSampler2D` it always gives standard variates. No angle is needed, so it evaluates no sine or cosine.

**With rejection, `next` must give new values on each call.** `sample` loops until a point is accepted, so a generator
that repeats a rejected point never lets it return. OpenQMC's `drawSample` is an example: it is `const`,
so on one domain it always gives the same values. Move to a new domain for each point, or use a
method without rejection.

| Sampler | Header | Returns | Formula, with u = r² and ū = 1 − u | Uses |
|---|---|---|---|---|
| `NormalSampler2D`, the `Modified` methods | `normal.hpp` | `NormalVariates`, two standard normal variates | (x, y) · √(−2 ln ū / u) | `NormalPolarScaleModified::scale_from_complement(ū)`, with ū formed exactly in integers |
| `NormalSampler2D`, the `Classical` methods | `normal.hpp` | `NormalVariates`, two standard normal variates | (x, y) · √(−2 ln u / u), the radius scaling of the Marsaglia polar method (1964) | `NormalPolarScaleClassical::scale(u)`, the formula as published |
| `CosineHemisphereSampler` | `sphere.hpp` | `UnitVector`, a cosine-weighted direction, z ≥ 0 | (x, y, √ū), Malley's method | The integer complement, as in `CosineHemisphere::accurate` |
| `UniformHemisphereSampler` | `sphere.hpp` | `UnitVector`, a uniform direction, z > 0 | (x√(2 − u), y√(2 − u), ū) | Exact integers for 2 − u and ū |
| `UniformSphereSampler` | `sphere.hpp` | `UnitVector`, a uniform direction on the sphere | (2x√ū, 2y√ū, 1 − 2u), Marsaglia (1972) | Exact integers for ū and 1 − 2u |

## Example

```cpp
#include <random>
#include <mmj/numerics/sampling/exponential.hpp>
#include <mmj/numerics/sampling/gumbel.hpp>
#include <mmj/numerics/sampling/lognormal.hpp>
#include <mmj/numerics/sampling/normal.hpp>
#include <mmj/numerics/sampling/sphere.hpp>
#include <mmj/numerics/sampling/weibull.hpp>

using namespace mmj::numerics::sampling;

std::mt19937 next; // or any other source of random 32-bit values

NormalSampler<> normal{5.0f, 2.0f};
float n = normal(next);
auto [n0, n1, n2] = normal.sample<3>(next);                 // std::array<float, 3>
std::vector<float> many(1000);
normal.sample(many, next);                                  // 1000 at once
NormalSampler2D<NormalMethod::PolarModified> polar{5.0f, 2.0f};
NormalVariates g = polar(next);                             // g.x, g.y
NormalVariates3D q = NormalSampler3D<>{5.0f, 2.0f}(next);   // q.x, q.y, q.z
float e = ExponentialSampler{0.5f}(next);
float r = LognormalSampler<>{-1.0f, 0.5f}(next);
float w = WeibullSampler<>{2.0f, 8.0f}(next);
float g = GumbelSampler{10.0f, 2.0f}(next);
UnitVector     c = CosineHemisphereSampler::sample(next);    // c.x, c.y, c.z
UnitVector     h = UniformHemisphereSampler::sample(next);
UnitVector     d = UniformSphereSampler::sample(next);

DiscSampler::Point p = DiscSampler::sample(next);            // or one disc point, mapped two ways
UnitVector         a = CosineHemisphereSampler::transform(p);
NormalVariates     b = NormalSampler2D<NormalMethod::PolarModified>::transform(p);
```

Generic code can take a sampler as an argument:

```cpp
void fill(const auto& sampler, auto& next, auto& out) { for (auto& v : out) v = sampler(next); }

fill(NormalSampler<>{5.0f, 2.0f}, next, normals);
fill(ExponentialSampler{0.5f}, next, distances);
```

## Tutorials

Complete programs, each about a page long, that solve a well-known problem and check their own answer:

| Tutorial | Samplers | What it shows |
|---|---|---|
| [Pi by throwing darts](https://github.com/mr-matthew-jones/numerics/blob/main/examples/sampling/pi.cpp) | `DiscSampler` | counts how many random points it takes to hit the disc; the error shrinks with the square root of the count |
| [Light through a cloud](https://github.com/mr-matthew-jones/numerics/blob/main/examples/sampling/cloud.cpp) | `CosineHemisphereSampler`, `ExponentialSampler`, `UniformSphereSampler` | follows photons as they enter, fly and scatter |
| [Sky light](https://github.com/mr-matthew-jones/numerics/blob/main/examples/sampling/sky_light.cpp) | `UniformHemisphereSampler`, `CosineHemisphereSampler` | how much of the sky a balloon hides, and why importance sampling needs fewer samples |
| [The next word](https://github.com/mr-matthew-jones/numerics/blob/main/examples/sampling/next_word.cpp) | `GumbelSampler` | a weighted random choice, as in a language model, by the Gumbel-max trick |
| [The price of an option](https://github.com/mr-matthew-jones/numerics/blob/main/examples/sampling/option_price.cpp) | `LognormalSampler` | stratified random numbers give an error over a hundred times smaller |
| [Wind power](https://github.com/mr-matthew-jones/numerics/blob/main/examples/sampling/wind_power.cpp) | `WeibullSampler` | the mean power of the wind is far more than the power at its mean speed |
| [Points from a Gaussian splat](https://github.com/mr-matthew-jones/numerics/blob/main/examples/sampling/splat.cpp) | `NormalSampler3D` | a stretched and rotated 3D normal distribution, from the matrix of its axes |

The `ex_*.cpp` files in the [same folder](https://github.com/mr-matthew-jones/numerics/tree/main/examples/sampling) are shorter, and show how to call each sampler.

## Precision of the disc methods

- **Normal pairs use the full squared radius.** The formulas are in the transform layer, as
  `NormalPolarScaleClassical::scale` and `NormalPolarScaleModified::scale_from_complement`. By default they work in `double` on the point's own u or ū,
  rather than on the 32-bit input of `accurate`, so the results are correctly rounded or very close
  to it. The sampling layer does the rejection and handles the centre.
  - *Radii are in units of σ*, because each variate has σ = 1. The probability of a radius above r is
    e^(−r²/2), so the 1σ circle of the output holds 1 − e^(−1/2) ≈ 39% of the pairs. The familiar 68% is
    for one variate within ±1σ. This circle is not the unit disc that the input point comes from.
  - *Classical* is the textbook method. The radius can reach √(−2 ln 2⁻⁶²) ≈ 9.27σ. Only the exact
    centre is skipped, because it maps to infinity. Within about 2⁻³⁰ of the rim, u is rounded to
    53 bits. The result there is near 0 and its absolute error is below 2 × 10⁻⁸.
  - *Modified* evaluates √(−2 ln ū / (1 − ū)), where ū is formed exactly from the integer r²
    and then rounded to `double`. Using the same rounded ū twice keeps the ratio accurate near the
    centre, without `log1p` or a branch. The radius can reach √(−2 ln(3 · 2⁻⁶²)) ≈ 9.15σ, and the
    centre maps to the origin.
- **Normal pairs without `double`.** `NormalSampler2D<Method, float>` uses only integers and `float`, for
  code that runs in `float` throughout. The result type, the range and the treatment of the centre
  are the same.
  - u and ū are each formed exactly in integers and rounded once to `float`, so both tails
    keep their precision.
  - *Classical* uses both. Near the rim, u in `float` is too coarse for ln u, so it computes
    ln u as ln t · [ū / (1 − t)], where t is u in `float`, limited to just below 1. With t = u the
    bracket is exactly 1. Otherwise it corrects ln t, because ln t / (1 − t) hardly changes near 1
    (Goldberg 1991, Theorem 4; see [further reading](prior-art.md#further-reading)).
    *Modified* needs only ū, by the same formula as in `double`. Neither uses `log1p` or a
    branch.
  - *Why not `log1p`?* On its own, log1p(−ū) loses the small u in the classical tail. Splitting at
    u = ½, with `log` on one side and `log1p` on the other, works and is slightly more accurate: at
    most 1.7 ulp for the classical scale factor, against 2.3. But it takes about twice the time. The
    comment on `NormalPolarScaleClassical::scale` shows it, with the measurements.
  - Measured over 240 million random points, the error of each variate is about 0.5 ulp on average,
    and at most 3.8 ulp (classical) or 3.1 ulp (modified). The `double` version is correctly rounded
    or very close to it. This is with a `std::log(float)` accurate to 1 ulp. Some standard libraries,
    glibc among them, use `double` inside that function.
- **Directions use the full squared radius.** The scalar classes take a 32-bit input, which would
  round u to a multiple of 2⁻³². The direction mappings need only square roots of ū and 2 − u,
  so they form those exactly from the 62-bit integer r² and round once. This is the integer
  complement of [technique 1](precision.md#1-take-the-complement-in-integer-arithmetic) at full width. Near the
  poles and the rim, the small components keep their resolution.
- **The structure of the input is kept.** Rejection skips candidates but draws no extra random
  bits, and each output is a fixed function of the accepted pair.

The exponential needs only one input, so it has no disc form.

---

Previous: [The transforms one by one](transform-classes.md) · Next: [Covariance and the related matrices](covariance.md)

Copyright © 2025–2027 Matthew Jones
