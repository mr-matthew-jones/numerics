# The transforms one by one

[Numerics home](https://mr-matthew-jones.github.io/numerics/) · [Transforms](transforms.md)

This page describes each transform in turn: what it computes, how to call it, and how its versions differ.
Symbols such as u and ū are explained under [Terms](transforms.md#terms).

## Contents

- [Cosine-weighted hemisphere](#cosine-weighted-hemisphere)
- [Uniform hemisphere](#uniform-hemisphere)
- [Uniform sphere](#uniform-sphere)
- [Exponential](#exponential)
- [Gumbel](#gumbel)
- [Normal distribution by the inverse CDF](#normal-distribution-by-the-inverse-cdf)
- [Lognormal](#lognormal)
- [Normal distribution by the polar method](#normal-distribution-by-the-polar-method)

The snippets below assume:

```cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mmj/numerics/transform/cosine_hemisphere.hpp>   // and the other headers as needed

using namespace mmj::numerics;
using namespace mmj::numerics::transform;

constexpr float two_pi = 6.28318530718f;
```

## Cosine-weighted hemisphere

`CosineHemisphere` turns a uniform sample into cos θ, the z component of a direction on the
hemisphere drawn with density proportional to cos θ (Malley's method). With u uniform, the
direction has z = √ū and distance from the axis r = √u.

```cpp
// x0, x1: two uniform 32-bit samples, for example one 2D point of a stratified set
float z   = CosineHemisphere::transform(x0);                 // cos θ = √ū
float r   = std::sqrt(fixed_point_cast<float>(x0));         // sin θ = √u
float phi = two_pi * fixed_point_cast<float>(x1);
float dir[3] = { r * std::cos(phi), r * std::sin(phi), z };
```

| Version | Method | Behaviour |
|---|---|---|
| `standard` | √(1 − u) with u rounded down to `float` | Directions near the rim (u → 1, z → 0) collapse onto a few values. |
| `improved` | √ of the bitwise complement `~x` | Resolution at the rim, one input step from the reference. |
| `accurate` | √ū, with ū = (2<sup>32</sup> − x) · 2<sup>−32</sup> | One rounding before the square root; error under 1 ulp. |

## Uniform hemisphere

`UniformHemisphere` is for directions distributed uniformly over the hemisphere, where z = u
and the distance from the axis is sin θ = √(1 − u²) = √(ū(1 + u)). The class returns sin θ. Use
the sample itself for z.

```cpp
float z   = fixed_point_cast<float>(x0);
float r   = UniformHemisphere::transform(x0);               // √(1 − u²)
float phi = two_pi * fixed_point_cast<float>(x1);
float dir[3] = { r * std::cos(phi), r * std::sin(phi), z };
```

| Version | Method | Behaviour |
|---|---|---|
| `standard` | √(1 − u²) in `float` | Precision lost near the pole, u → 1: absolute error up to 2⁻¹², and no result between 0 and 2⁻¹¹·⁵. |
| `improved` | √(v(2 − v)) with v the bitwise complement `~x` | Resolution near u → 1, one input step from the reference. |
| `accurate` | √((2<sup>64</sup> − 1 − x²) · 2<sup>−64</sup>), exact integer product | One rounding before the square root. Subtracting from 2<sup>64</sup> − 1 avoids overflow, and halving the integer lets a signed conversion be used, which is faster. Both change the result by far less than the rounding does. |

`UniformHemisphereF` and `UniformHemisphereComplementF` do the same for a `float` input
in [0, 1]. The first computes √((1 + u)(1 − u)) for z = u ([technique 3](precision.md#3-factor-out-the-cancellation)). The second computes
√(u(2 − u)) for z = 1 − u.

## Uniform sphere

`UniformSphere` is for points distributed uniformly over the whole sphere, where z = 1 − 2u and
the distance from the axis is sin θ = √(1 − z²). Both poles are sensitive, so this is where the
textbook formula does worst. The class returns sin θ.

```cpp
float z   = -fixed_point_cast<float, FixedRange::Full>(x0);  // 1 − 2u, exact around the equator
float r   = UniformSphere::transform(x0);                    // √(1 − z²)
float phi = two_pi * fixed_point_cast<float>(x1);
float dir[3] = { r * std::cos(phi), r * std::sin(phi), z };
```

| Version | Method | Behaviour |
|---|---|---|
| `standard` | z = 1 − 2u, √(1 − z²) in `float` | Precision lost at both poles. |
| `improved` | split representation s, a = \|s\|, 2√(a(1 − a)) | Uses 1 − z² = 4uū, symmetric about the equator. Both poles keep their resolution. |
| `accurate` | √((2<sup>62</sup> − (x − 2<sup>31</sup>)²) · 2<sup>−62</sup>), exact integer product | One rounding before the square root. |

## Exponential

`Exponential` returns an exponential variate with rate 1, using the inverse of its cumulative
distribution, −ln ū. Divide by the rate λ for other rates, or use [`ExponentialSampler`](sampling.md#exponential-variates), which
takes λ as a parameter. [`WeibullSampler`](sampling.md#weibull-variates) uses it too. Exponential sampling is used, for
example, for free-flight distances in participating media.

```cpp
float distance = Exponential::transform(x) / sigma_t;
```

| Version | Method | Behaviour |
|---|---|---|
| `standard` | −ln(1 − u) in `float`, with u rounded down so 1 − u is never 0 | Small values lose resolution (u → 0) and the tail stops at about 16.64 (u → 1). |
| `accurate` | d − ln t, where t is ū in `float` and d = (t − ū) / t is its rounding error ([technique 5](precision.md#5-correct-the-logarithm-for-the-rounding-of-its-argument)) | Full resolution at both ends. The tail reaches −ln 2<sup>−32</sup> ≈ 22.18. |

## Gumbel

`Gumbel` returns −ln(−ln u), a variate of the standard Gumbel distribution, whose distribution function is exp(−e⁻ˣ). To draw variates with
any location and scale, or to pick among weighted choices, use [`GumbelSampler`](sampling.md#gumbel-variates).

```cpp
float x = Gumbel::transform(bits);
```

| Version | Method | Error over all 2³² inputs |
|---|---|---|
| `standard` | −ln(−ln u) in `float` | Loses precision in the upper tail and near 0. It is −∞ at x = 0 and +∞ for the last 128 inputs |
| `accurate` | One formula for each of three ranges of u, using only integers and `float` | At most 3 ulp, 0.42 ulp on average |
| `reference` | −ln(−ln u) in `double` | – |

`accurate` splits the range because −ln(−ln u) is hard in two places:

- **Near u = 1/e** the result crosses 0. The inner logarithm is close to −1 there, so its rounding error is large next to the result. For 0.1 ≤ u < 0.8,
  `accurate` uses a rational polynomial in u − 1/e instead, with no logarithm. The input nearest to 1/e is subtracted in integers, so nothing
  cancels. This part has 70% of the inputs.
- **Near u = 1** the information is in 1 − u. For u ≥ 0.8, `accurate` forms ū = 1 − u in integers, and uses −ln ū − ū · poly(ū), with one logarithm.
- **For u < 0.1** the plain formula is precise.

The input is the middle of its step, so the result is always finite, in [−3.13, 22.87].

## Normal distribution by the inverse CDF

The inverse Φ⁻¹ of the normal distribution function turns one uniform sample into one normal variate. It has no
closed form, so `Normal` approximates it. To draw variates with any mean and standard deviation, use
[`NormalSampler`](sampling.md#normal-variates).

| Version | Method | Error over all 2³² inputs |
|---|---|---|
| `standard` | Wichura's PPND7 (AS 241) as published, in `float`, with u rounded to `float` first | Loses precision near the median and in the upper tail, and is infinite at both ends |
| `accurate` | Acklam's formula in `double`, with the distances from ½ and from the nearer end formed in integers | At most 1 ulp. 99.15% of results equal the reference |
| `improved` | `quantile<float>`: a formula fitted for `float` in the middle and Wichura's PPND7 (AS 241) in the tails, using only integers and `float` | At most 6 ulp, 0.46 ulp on average |
| `reference` | Wichura's PPND16 (AS 241) in `double` | – |

- **The input is the middle of its step,** u = (x + ½) / 2³². So the result is never infinite, and `accurate(~x)` is
  exactly `−accurate(x)`. The tail ends at Φ⁻¹(1 − 2⁻³³) ≈ 6.34.
- **It works in any number of dimensions.** Each output depends on one input, so a point of a 3D or 4D sequence
  becomes a 3D or 4D normal point: apply `transform` to each coordinate.
- **AS 241 is the usual choice.** Its double-precision routine, PPND16, is behind R's `qnorm` and Python's
  `NormalDist.inv_cdf`. PPND7 is its single-precision one, so it is the `standard` version here. PPND7 reports an error
  for u = 0 and u = 1, where `standard` returns an infinity.
- **Acklam's approximation needs `double`.** Its relative error is about 10⁻⁹, which disappears when the result is
  rounded to `float`. But evaluated in `float`, its terms cancel, and the error reaches about 3000 ulp. That is why
  `improved` uses another one.
- **The tails are the slow part,** because they need a logarithm and a square root. Both types use the tail formula for
  about 5% of inputs. PPND7's own middle formula stops sooner and would leave 15% to it.
- **With `-ffast-math`, the branch to the tail is kept where that is faster.** GCC and Clang would otherwise evaluate
  both formulas for every input, to vectorise a loop. That suits `improved`. In `double` it pays only with GCC and
  AVX-512, so elsewhere on x86-64 `accurate` keeps the branch, and so does `NormalF::accurate`. Both `standard`
  versions keep it on x86-64 without AVX2.

`NormalF` is the same function for a `float` input u in [0, 1], for code that already has one:

| Version | Method | Error over x · 2⁻³², rounded to `float`, for every x | Error over every float in (0, 1) |
|---|---|---|---|
| `standard` | PPND7 as published, in `float` | At most 6 ulp, 0.81 ulp on average | At most 7 ulp |
| `accurate` | Acklam's formula in `double` | At most 1 ulp. 99.1% of results equal the reference | At most 1 ulp |
| `reference` | PPND16 in `double` | – | – |

- **If you have the random bits, use `Normal`.** The errors above are for the exact value of the `float` u. Rounding
  the bits to `float` first loses detail that cannot be recovered. Floats just above ½ are 2⁻²⁴ apart, so results
  near 0 are coarser, and the largest `float` below 1 is 1 − 2⁻²⁴, so the upper tail
  is coarse and stops early: the largest results are 5.29, 5.17 and 5.09, where `Normal` goes on smoothly to 6.34.
- **`standard` has no large errors here.** Those of `Normal::standard` come from rounding u, not from the formula.
- **The ends are infinite:** −∞ for u = 0 and +∞ for u = 1. `fixed_point_cast<float>` never gives 1, but gives 0 for
  x = 0. `Normal` is finite for every input.
- **The lower tail goes further,** to about −14.12 for the smallest `float`, 2⁻¹⁴⁹. So these versions include AS 241's
  formula for the far tail, which `Normal` does not need.

## Lognormal

`Lognormal` returns exp(z) for the standard normal variate z that `Normal` gives for the same input. To draw variates with any parameters,
use [`LognormalSampler`](sampling.md#lognormal-variates).

```cpp
float x = Lognormal::transform(bits);
```

| Version | Method | Error over all 2³² inputs |
|---|---|---|
| `standard` | exp of `Normal::standard`, in `float` | Loses precision in the upper tail. It is 0 at x = 0 and infinite for the last 128 inputs |
| `accurate` | exp of Acklam's formula in `double`, rounded once at the end | At most 1 ulp. 99.31% of results equal the reference |
| `improved` | `quantile<float>`: exp of `Normal::improved`, using only integers and `float` | At most 23 ulp, 0.50 ulp on average |
| `reference` | exp of Wichura's PPND16 in `double` | – |

- **The exponential magnifies errors.** An absolute error e in z is a relative error e in exp(z). Near z = 6, neighbouring `float` values are
  2⁻²¹ apart, so rounding z alone can cost 4 ulp of the result. That is why `accurate` does not call `Normal::accurate`, but
  takes z before it is rounded, from `Normal::unrounded<double>(x)`.
- **The results run from 0.00177 to 566,** e to the power ±6.34. They are never 0 or infinite, because the input is the middle of its step.

## Normal distribution by the polar method

The Marsaglia polar method draws a point p = (x, y) uniformly inside the unit disc, by rejection, and scales it to a
pair of independent standard normal variates. The classes here do only the scaling, so the point can come from any
uniform disc sampler. No angle is needed. The squared radius
r² = x² + y² is uniform on [0, 1), so it serves as u. The kernel is the scale factor
k = r′ / r, where r′ is the radius of the result, and the method returns (k x, k y):

- `NormalPolarScaleClassical`: r′ = √(−2 ln r²), so k = √(−2 ln u / u). The radius r′ has the Rayleigh
  distribution.
- `NormalPolarScaleModified`: r′ = √(−2 ln(1 − r²)), so k = √(−2 ln ū / u). This is the same
  distribution in the opposite direction.

The factor k has a distribution of its own, which is not the Rayleigh distribution of r′. With
z = k² / 2 and W the Lambert W function, its distribution function has a closed form:

| Class | Range of k | P(K ≤ k) | As u rises, k |
|---|---|---|---|
| `NormalPolarScaleClassical` | (0, ∞) | 1 − W(z) / z | falls, so the class inverts the survival function 1 − P |
| `NormalPolarScaleModified` | (√2, ∞) | 1 + W(−z e⁻ᶻ) / z | rises, so the class inverts P itself |

Both classes return k. They take u as a 32-bit fixed-point input, so a disc point is converted
first:

```cpp
// (px, py): a point inside the unit disc, for example from a concentric square-to-disc map
double   s = double(px) * px + double(py) * py;                       // r² = u, one rounding
uint32_t x = uint32_t(std::min(s * 0x1p32, 0x1p32 - 1));            // u as 0.32 fixed point
float    k = NormalPolarScaleModified::transform(x);                     // r′ / r
float   g0 = px * k;                                                // two independent
float   g1 = py * k;                                                // standard normal variates
```

The conversion has these effects:

- **r² in `double`.** The products of two `float` values are exact in `double`, and the sum is
  rounded once, so r² keeps its resolution near the rim, where 1 − r² is small. Computed in `float`, r² would be rounded to a
  float spacing of 2⁻²⁴ there, and the modified tail would stop at √(−2 ln 2⁻²⁴) ≈ 5.77σ instead
  of ≈ 6.66σ.
- **r² close to 1.** A point on or very near the rim can give s ≥ 1 after rounding. The `std::min`
  keeps x at 2³² − 1, the largest input, rather than overflowing.
- **Rounding down to the input step.** x truncates r² to a multiple of 2⁻³², while (px, py) is not
  rounded. Near the rim, ū is small, so that step is a noticeable part of ū. The result there
  is accurate to a relative error of about 2⁻³³ / (ū |ln ū|), for example about 10⁻⁴ at
  ū = 2⁻²⁴, rather than to `float` precision.
- **r² = 0, and r² below 2⁻³².** These give x = 0, where `NormalPolarScaleModified::transform` returns the
  limit of k, √2. So points near the centre keep their resolution, and the centre maps to the origin.

For `NormalPolarScaleClassical`, the centre maps to infinity. x = 0 gives ∞, and near the centre k grows like
1/√u, so the truncation to the input step gives a relative error of up to about 2⁻³³ / u. Reject
or clamp points with r² below the input step, and expect lower accuracy in the far tail.

If the input starts as two uniform samples rather than a disc point, build the disc point from
them, with r = √u from one and an angle from the other. Then u is already the 32-bit input, and
no conversion is needed:

```cpp
float u   = fixed_point_cast<float>(x0);
float r   = std::sqrt(u);
float phi = two_pi * fixed_point_cast<float>(x1);
float k   = NormalPolarScaleModified::transform(x0);
float g0  = r * std::cos(phi) * k;   // two independent standard normal variates
float g1  = r * std::sin(phi) * k;
```

`NormalPolarScaleClassical` is the classical, reversed mapping. The centre of the disc goes to infinity and the
rim goes to the origin, so the outermost part of the disc becomes the most probable region, near
the mode.

`NormalPolarScaleModified` is the forward mapping. The origin stays at the origin, the rim goes to
infinity, and the mapping grows steadily outward. This preserves the local structure of a
low-discrepancy or blue-noise input around the origin much better than the classical mapping does.

One way to see the difference is the local anisotropy of the radial map, α = (r / r′)(dr′/dr),
the ratio of radial to tangential stretching at disc radius r. An isotropic map has α = 1, which
keeps the shape of small neighbourhoods.

- Classical, r′ = √(−2 ln r²): α = 1 / (−2 ln r). It grows without limit at the rim, which maps to
  the mode, so neighbourhoods are stretched radially exactly where the distribution is densest.
- Modified, r′ = √(−2 ln(1 − r²)): α = r² / ((1 − r²)(−ln(1 − r²))). It tends to 1 at the centre,
  where the map is close to a uniform scaling by √2. The distortion is pushed out to the tails,
  where there are few samples.

This only matters for structured input, such as blue noise, low-discrepancy sequences, or
jittered grids. For independent random samples both mappings give the same distribution. The
notebook [Marsaglia Polar Method for Structured Random Sequences](https://observablehq.com/@workspace-zero/marsaglia-modified)
gives the background and illustrations.

Below, u = r² is the squared radius and ū = 1 − u its complement (`u_bar` in code). Every function
here takes u as its 32-bit input, for both mappings.

| Version | Method | Behaviour |
|---|---|---|
| `NormalPolarScaleClassical::standard` | √(−2 ln u / u) | Loses precision near the mode, where u → 1 and ln u → 0. |
| `NormalPolarScaleClassical::accurate` | `scale(u, u_bar)` in `float`: ln t · ū / (1 − t) for ln u, with t = u kept below 1 | Accurate at both ends. |
| `NormalPolarScaleModified::standard` | √(−2 ln ū / u) in `float` | Loses precision near the mode (u → 0) and truncates the tail (u → 1). |
| `NormalPolarScaleModified::accurate` | `scale_from_complement(u_bar)` in `float`: √(−2 ln ū / (1 − ū)), with ū kept below 1 | Accurate at both ends. |

For normal pairs straight from a random number generator, see
[Sampling from a random number generator](sampling.md).

---

Previous: [Keeping precision](precision.md) · Next: [Sampling from a random number generator](sampling.md)

Copyright © 2025–2027 Matthew Jones
