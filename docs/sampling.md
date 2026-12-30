# Sampling from a generator of pairs

[Numerics home](https://mr-matthew-jones.github.io/numerics/) · [Transforms](transforms.md)

The headers in `include/mmj/numerics/sampling/` are a layer above the transform classes. They
take a generator that returns pairs of `uint32_t`, such as a 2D low-discrepancy or blue-noise
sequence, and return a finished sample: normal variates, exponential variates or a direction. The transform classes
always give the standard form of a distribution, such as mean 0 and standard deviation 1. The samplers add the parameters.

`NormalSampler` and `ExponentialSampler` are objects that hold their [parameters](#parameters). Call one with a generator to draw
from it, as in `normal(next)`, or call the static `canonical(next)` for the standard distribution. The other samplers have no
parameters, only a static `sample(next)`.

`NormalSampler` and `ExponentialSampler` also have `sample<Size>(next)`, which returns a `std::array<float, Size>`, for code
that does not want its variates in pairs. It draws as many points as it needs and drops the spare variate if
`Size` is odd.

Symbols such as u and ū are explained under [Terms](transforms.md#terms).

## Contents

- [Parameters](#parameters)
- [Normal variates](#normal-variates)
- [Exponential variates](#exponential-variates)
- [The unit disc](#the-unit-disc)
- [Example](#example)
- [Precision of the disc methods](#precision-of-the-disc-methods)

## Parameters

The parameters work as they do in the standard library's distributions:

```cpp
NormalSampler<> normal{5.0f, 2.0f};          // mean 5, standard deviation 2
NormalVariates a = normal(next);
NormalVariates b = normal(next, {0.0f, 3.0f});        // other parameters, for this call only
NormalVariates z = NormalSampler<>::canonical(next);  // mean 0, standard deviation 1; needs no object

ExponentialSampler exponential{0.5f};        // rate 0.5, so mean 2
ExponentialVariates e = exponential(next);
ExponentialVariates s = ExponentialSampler::canonical(next); // rate 1
```

| Sampler | Parameters | Defaults | Each variate is | Like |
|---|---|---|---|---|
| `NormalSampler` | `mean()`, `stddev()` | 0, 1 | mean + stddev · z | `std::normal_distribution<float>` |
| `ExponentialSampler` | `lambda()` | 1 | z · (1/λ), with 1/λ worked out once | `std::exponential_distribution<float>` |

- **z is the canonical variate,** the one that the transform layer gives, in `float`. `canonical(next)` returns z, and so does a sampler
  with the default parameters.
- **`canonical` never uses the parameters,** even when it is called on an object, as in `normal.canonical(next)`. Every other way to
  draw needs an object and uses them.
- **The cost** is one multiplication for each variate, and one addition for the normal ones. No sample needs a division, except where
  the exponential rate is given for one call.
- **Unlike the standard classes,** a sampler gives two variates per call, takes a generator of pairs, and keeps
  nothing but its parameters between calls. So it has no `reset()`, and threads can share one object.

## Normal variates

`NormalSampler<Method, Real>` gives normal variates, by default standard ones. The default method suits any generator, so most code
needs no template arguments:

```cpp
NormalVariates g = NormalSampler<>::canonical(next);   // g.x, g.y
```

`Method` chooses how they are made. Every method has the same distribution, takes the same generator and returns the same
type, so changing it is a one-word change:

| `NormalMethod` | Use it for | Calls of `next` per pair | Tail reaches |
|---|---|---|---|
| `InverseCdf`, the default | Any generator, and the best choice for a structured one | 1 | 6.34σ, each variate |
| `PolarModified` | Independent random numbers, or a longer tail | 1.27 on average | 9.15σ, the radius |
| `PolarClassical` | The same: the textbook polar method | 1.27 on average | 9.27σ, the radius |
| `ConcentricModified` | Structured points, when you want them to pass through the disc | 1 | 6.56σ, the radius |
| `ConcentricClassical` | Comparison with `ConcentricModified` | 1 | 9.27σ, the radius |

- **With independent random numbers,** the quality is the same, so choose by speed.
- **With structured points,** `InverseCdf` has the least error on average, and the `Polar` methods lose much of the benefit.
  See [How fast normal sampling converges](convergence.md) for the measurements and charts.
- **Which input drives which output:** with `InverseCdf`, x depends only on the first number of the pair and y only on the
  second. The other methods mix the two. `sample<Size>` uses one point for each two variates, so the structure is kept
  within each pair and not across them. For a sequence with more dimensions, use `Normal` on each.

`Real` is the type of the arithmetic, `double` by default. With `float`, only integers and `float` are used.

**For many pairs, use a batch.** `sample(out, next)` fills a span of
`NormalVariates`. It gives the same pairs as drawing them one at a time, from the same calls to
`next`, but it works on up to 256 points at a time in separate loops. That avoids mispredicted
branches, and lets the compiler vectorise each step where it can. The logarithm needs
`-ffast-math` for that, and the results can then differ from single samples in the last few bits. The drawing needs a `next`
that the compiler can inline and that hashes a counter, rather than one like `std::mt19937`, where each
state depends on the one before.

Drawing and mapping one pair in `float`, with SplitMix64 as the generator (GCC 13):

| `NormalMethod` | One at a time | Batch | Batch, AVX2 and `-ffast-math` | Batch, AVX-512 and `-ffast-math` |
|---|---:|---:|---:|---:|
| `InverseCdf` | 9.7 ns | 9.6 ns | 3.8 ns | 2.4 ns |
| `PolarModified` | 10.0 ns | 7.2 ns | 4.3 ns | 2.7 ns |
| `PolarClassical` | 10.3 ns | 7.5 ns | 4.7 ns | 2.8 ns |
| `ConcentricModified` | 16.8 ns | 15.3 ns | 5.7 ns | 3.0 ns |
| `ConcentricClassical` | 17.2 ns | 15.5 ns | 6.2 ns | 3.1 ns |

The [results page](index.html#samplers) has every build, with GCC and with Clang.

## Exponential variates

`ExponentialSampler` applies the [`Exponential`](transform-classes.md#exponential) transform to each number of the pair, and
multiplies by 1/λ:

```cpp
ExponentialSampler exponential{sigma_t};
ExponentialVariates e = exponential(next);   // e.x, e.y
```

x depends only on the first number and y only on the second, and no pair is rejected, so it suits structured points as `InverseCdf`
does. The tail reaches 22.18/λ. It has the same batch form, `sample(out, next)`. To turn a single `uint32_t` into one
variate, call `Exponential::transform(x)` and divide by λ.

## The unit disc

The directions, and every normal method except `InverseCdf`, start from a point of the unit disc. Most code never sees
it. `disc.hpp` provides `DiscSampler`, with two ways to get there from a pair:

- **Rejection**, the default: `DiscSampler::sample(next)` flips the
  top bit of each sample to get a signed coordinate in [−1, 1), and draws pairs until
  x² + y² < 1. The test is an exact 64-bit integer compare, and a pair is accepted with
  probability π/4, so 1.27 pairs are drawn on average.
- **Concentric:** `DiscSampler::sample<DiscMethod::Concentric>(next)` uses Shirley and Chiu's concentric map, which
  squeezes the whole square into the disc, so each pair gives one point.

The result is a `DiscSampler::Point`, which holds x, y and r² = x² + y² exactly in integers. `transform(p)` of each sampler
maps a point that you already have. For `NormalSampler` it is static and always gives standard variates. No angle is needed, so it evaluates no sine or cosine.

**With rejection, `next` must give a new pair on each call.** `sample` loops until a point is accepted, so a generator
that repeats a rejected pair never lets it return. OpenQMC's `drawSample` is an example: it is `const`,
so on one domain it always gives the same values. Move to a new domain on each call, or use a
method that calls `next` only once.

| Sampler | Header | Returns | Formula, with u = r² and ū = 1 − u | Uses |
|---|---|---|---|---|
| `NormalSampler`, the `Modified` methods | `normal.hpp` | `NormalVariates`, two standard normal variates | (x, y) · √(−2 ln ū / u) | `NormalPolarScaleModified::scale_from_complement(ū)`, with ū formed exactly in integers |
| `NormalSampler`, the `Classical` methods | `normal.hpp` | `NormalVariates`, two standard normal variates | (x, y) · √(−2 ln u / u), Marsaglia and Bray (1964) | `NormalPolarScaleClassical::scale(u)`, the formula as published |
| `CosineHemisphereSampler` | `sphere.hpp` | `UnitVector`, a cosine-weighted direction, z ≥ 0 | (x, y, √ū), Malley's method | The integer complement, as in `CosineHemisphere::accurate` |
| `UniformHemisphereSampler` | `sphere.hpp` | `UnitVector`, a uniform direction, z > 0 | (x√(2 − u), y√(2 − u), ū) | Exact integers for 2 − u and ū |
| `UniformSphereSampler` | `sphere.hpp` | `UnitVector`, a uniform direction on the sphere | (2x√ū, 2y√ū, 1 − 2u), Marsaglia (1972) | Exact integers for ū and 1 − 2u |

## Example

```cpp
#include <mmj/numerics/sampling/exponential.hpp>
#include <mmj/numerics/sampling/normal.hpp>
#include <mmj/numerics/sampling/sphere.hpp>

using namespace mmj::numerics::sampling;

// next() returns two uint32_t, for example the next point of a 2D low-discrepancy sequence
auto next = [&] { return sequence.next_pair(); };

NormalSampler<> normal{5.0f, 2.0f}; // or, for example, NormalSampler<NormalMethod::PolarModified, float>

NormalVariates g = normal(next);                            // g.x, g.y
auto [n0, n1, n2] = normal.sample<3>(next);                 // std::array<float, 3>
std::vector<NormalVariates> many(1000);
normal.sample(many, next);                                  // 1000 pairs, faster than one at a time
ExponentialVariates e = ExponentialSampler{0.5f}(next);      // e.x, e.y
UnitVector     c = CosineHemisphereSampler::sample(next);    // c.x, c.y, c.z
UnitVector     h = UniformHemisphereSampler::sample(next);
UnitVector     d = UniformSphereSampler::sample(next);

DiscSampler::Point p = DiscSampler::sample(next);            // or one disc point, mapped two ways
UnitVector         a = CosineHemisphereSampler::transform(p);
NormalVariates     b = NormalSampler<NormalMethod::PolarModified>::transform(p);
```

Generic code can take a sampler as an argument:

```cpp
void fill(const auto& sampler, auto& next, auto& out) { for (auto& v : out) v = sampler(next); }

fill(NormalSampler<NormalMethod::PolarClassical>{5.0f, 2.0f}, next, normals);
```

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
- **Normal pairs without `double`.** `NormalSampler<Method, float>` uses only integers and `float`, for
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

The exponential needs only one input for each variate, so it has no disc form.

---

Previous: [The transforms one by one](transform-classes.md) · Next: [Accuracy](accuracy.md)

Copyright © 2025–2027 Matthew Jones
