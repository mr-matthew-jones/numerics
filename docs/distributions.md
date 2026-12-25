# Distributions

> **Status:** experimental. These headers are not yet part of the planned first release, and their
> names and signatures may change.

The headers in `include/numerics/distribution/` turn one uniformly distributed sample into the
value that a sampling routine needs: the cosine of the polar angle for a cosine-weighted
hemisphere, the radius of a point on the unit sphere, an exponential variate, and so on. Each
transform comes in several versions. They differ only in how much precision they keep. The
`accurate` versions are designed to keep the most.

The input is usually a 32-bit unsigned integer `x`. It is read as a 0.32 fixed-point number, so
it stands for the uniform value u = x · 2⁻³² in [0, 1) (see [Terms](#terms)). This is the natural output of
a random number generator, a low-discrepancy sequence or a blue-noise table. Two classes take a
`float` in [0, 1] instead.

The transforms are designed for stratified and quasi-random input. Every version is a fixed
function of its one input. None of them draws an extra random bit, so the structure of a
stratified or low-discrepancy sample set carries through to the output.

## Contents

- [Terms](#terms)
- [Quick reference](#quick-reference)
- [Density, distribution and quantile functions](#density-distribution-and-quantile-functions)
- [Forward and reversed quantiles](#forward-and-reversed-quantiles)
- [Why precision is lost: subtracting from one](#why-precision-is-lost-subtracting-from-one)
- [How the accurate versions keep precision](#how-the-accurate-versions-keep-precision)
- [The transforms](#the-transforms)
- [How accuracy is measured](#how-accuracy-is-measured)
- [Known limitations](#known-limitations)
- [Prior art, and what is new here](#prior-art-and-what-is-new-here)

## Terms

The page uses these terms throughout. The first five describe the input and its complements. The
last three are the independent ideas that the transforms combine: the direction, which end of the
interval is included, and where precision is concentrated.

| Term | Meaning |
|---|---|
| **Input step** | 2⁻³², the spacing between neighbouring values of u. |
| **Float spacing** | The distance between neighbouring `float` values. It is 2⁻²⁴ just below 1 and much smaller near 0. |
| **u** | The input read as fixed point, x · 2⁻³². Its values are 0, 2⁻³², …, 1 − 2⁻³², the interval [0, 1). |
| **Complement, ū** | 1 − u, computed exactly as (2³² − x) · 2⁻³². Its values are 2⁻³², …, 1, the interval (0, 1]. In a version's method, ū means this exact value, and 1 − u means a subtraction in floating point, which rounds. |
| **Bitwise complement, `~x`** | 2³² − 1 − x. Read as fixed point it is ū − 2⁻³², which has the same values as u, in [0, 1), in the opposite order. It is cheaper than ū, but one input step away from it. |
| **Forward and reversed** | The direction. A forward transform uses Q(u), so its output grows with u. A reversed transform uses Q(ū), so its output shrinks as u grows. |
| **Endpoint convention** | Which end of the unit interval is included: [0, 1) for u and `~x`, (0, 1] for ū. It decides which end of the output range is reached. |
| **Split representation, s** | `fixed_point_cast<float, fixed_range::split>`: s = u for u < ½, and s = −ū for u ≥ ½, so s is in [−½, ½). It holds u and ū in one number, and the sign says which. Both ends of the input sit next to zero, where the float spacing is finest. |

## Quick reference

All classes are in namespace `mmj::numerics::distribution`. Each one has static member functions
with the same signature:

| Function | What it is |
|---|---|
| `standard` | The textbook formula, evaluated in `float`. This is the baseline. |
| `improved` | A cheap rearrangement that fixes one end of the range (only some classes have it). |
| `accurate` | The recommended version. It keeps precision across the whole range. |
| `reference` | The same formula evaluated in `double` and rounded to `float`. The tests compare every version with it. It is not meant for production use. |

| Class | Header | Input | Returns |
|---|---|---|---|
| `cosine_hemisphere` | `cosine_hemisphere.hpp` | `uint32_t` | cos θ = √ū, the z component of a cosine-weighted direction on the hemisphere |
| `uniform_hemisphere` | `uniform_hemisphere.hpp` | `uint32_t` | sin θ = √(1 − u²), the distance from the axis of a uniformly distributed direction with z = u |
| `uniform_hemisphere_float` | `uniform_hemisphere.hpp` | `float` u | √(1 − u²) |
| `uniform_hemisphere_reverse_float` | `uniform_hemisphere.hpp` | `float` u | √(u(2 − u)) = √(1 − (1 − u)²), the same with z = 1 − u, so the caller supplies the complement |
| `uniform_sphere` | `uniform_sphere.hpp` | `uint32_t` | sin θ = √(1 − z²), the distance from the axis of a uniformly distributed point on the sphere with z = 1 − 2u |
| `exponential` | `exponential.hpp` | `uint32_t` | −ln ū, an exponential variate with rate 1 |
| `normal_polar` | `normal.hpp` | `uint32_t` | √(−2 ln u / u), the polar-method scale factor that maps a point of the unit disc with squared radius u to a normal variate in the plane |
| `normal_polar_modified` | `normal.hpp` | `uint32_t` | √(−2 ln ū / u), the same with the mapping reversed so that the origin stays at the origin |

## Density, distribution and quantile functions

Each transform samples a distribution by inversion. These are the standard functions for each
one, with the usual symbols: f is the probability density function (pdf), F the cumulative
distribution function (CDF), and Q = F⁻¹ the quantile function (inverse CDF). With u
uniform in [0, 1), Q(u) has the distribution F.

| Distribution | pdf f | CDF F | Inverse CDF Q(u) |
|---|---|---|---|
| Exponential, x ≥ 0 | e⁻ˣ | 1 − e⁻ˣ | −ln(1 − u) |
| Cosine hemisphere, z = cos θ in [0, 1] | 2z | z² | √u |
| Uniform hemisphere, r = sin θ in [0, 1) | r / √(1 − r²) | 1 − √(1 − r²) | √(u(2 − u)) |
| Uniform sphere, z = cos θ in [−1, 1] | ½ | (1 + z) / 2 | 2u − 1 |
| Normal polar, radius r ≥ 0 (Rayleigh) | r e^(−r²/2) | 1 − e^(−r²/2) | √(−2 ln(1 − u)) |

The table writes Q in terms of u, as usual. Since ū = 1 − u, the forms with 1 − u can equally be
written with ū, for example Q(u) = −ln ū for the exponential.

The normal distribution's own F and Q have no closed form in elementary functions. The polar
method avoids them by sampling the Rayleigh radius instead.

These were checked numerically: F(Q(u)) = u, and the derivative of F is f, to rounding error.
[Forward and reversed quantiles](#forward-and-reversed-quantiles) gives the direction and
endpoint convention of each class.

## Forward and reversed quantiles

This section gives an overview of the direction and endpoint convention of each class.

### Direction

The forward quantile Q(u) increases: u = 0 gives the smallest output, and u near 1 the largest.
The reversed quantile Q(ū) decreases: u = 0 gives the largest output. Q(ū) is the inverse of the
survival function S(x) = 1 − F(x), so it is also called the inverse survival function.

Both directions are monotone, so both keep stratification: neighbouring strata of inputs map to
neighbouring intervals of output. Reversing only flips the order.

### Endpoint convention

"ū is also uniform" is usually stated without qualification. For a continuous u it holds,
because a single endpoint has probability zero, so [0, 1) and (0, 1] give the same distribution.
Inputs to a computer are discrete, though, and there the endpoint is a value that does occur.

On the 32-bit grid, u and ū take two different sets of values: ū is distributed like u + 2⁻³²,
not like u. Each u is the left edge of its stratum [x, x + 1) · 2⁻³², and ū is the right edge of
the mirrored stratum. The difference is one input step, which is negligible for the distribution,
but it decides which end of the output range is reached:

- The forward form Q(u) reaches Q(0), the lower end, and never Q(1).
- The reversed form Q(ū) reaches Q(1), the upper end, and never Q(0).

This matters when one end is infinite. A generator that returns u in [0, 1) really does return 0,
once in every 2³² samples for 32-bit input, which a large render reaches easily. The common
exponential shortcut −ln u treats u as if it were ū, so it returns ∞ at x = 0. The forward form
−ln ū stays finite.

The bitwise complement changes the direction without changing the endpoint convention: `~x` is
reversed, like ū, but has the endpoint convention of u.

### Overview of the classes

| Class | Returns | Direction | x = 0 | x = 2³² − 1 | Why this direction |
|---|---|---|---|---|---|
| `exponential` | −ln ū | Forward, Q(u) | 0 | ≈ 22.18 | Finite at x = 0, and keeps the order of the input |
| `cosine_hemisphere` | z = √ū | Reversed, Q(ū) | 1, the pole | 2⁻¹⁶ | Malley's method: z partners the disc radius √u from the same input |
| `uniform_hemisphere` | sin θ = √(ū(1 + u)) | Reversed, Q(ū) | 1, the rim | 2⁻¹⁵·⁵ | Partners z = u, which is uniform (Archimedes' theorem) |
| `uniform_hemisphere_float` | √((1 + u)(1 − u)) for a `float` u | Reversed | – | – | Same geometry as above, for a `float` input |
| `uniform_hemisphere_reverse_float` | √(u(2 − u)) for a `float` u = 1 − z | Forward, Q(u) | – | – | Precision: the caller supplies 1 − z, so the class never forms a complement |
| `uniform_sphere` | sin θ = 2√(uū) | Neither: rises, then falls | 0, the pole z = 1 | 2⁻¹⁵ | z = 1 − 2u, and sin θ is symmetric about the equator |
| `normal_polar` | √(−2 ln u / u) = Q(ū) / √u | Reversed | ∞ | √2 · 2⁻¹⁶ | Marsaglia and Bray's original method |
| `normal_polar_modified` | √(−2 ln ū / u) = Q(u) / √u | Forward | NaN (limit √2) | ≈ 6.66 | Keeps the disc centre at the mode and neighbourhoods in shape (see [the polar method](#normal-distribution-by-the-polar-method)) |

The x = 0 and x = 2³² − 1 columns are the measured `accurate` outputs. The `float` classes take a
`float` input, so they have no x. The `improved` versions of `cosine_hemisphere` and
`uniform_hemisphere` use the bitwise complement, so they have the endpoint convention of u, reach
the other end, and are one input step from the reference.

Only `uniform_hemisphere_reverse_float` chose its direction for precision. In the other classes,
precision does not depend on the direction. It comes from computing ū, or the product that
contains it, exactly, or from the split representation: see [Why precision is lost](#why-precision-is-lost-subtracting-from-one) and
[How the accurate versions keep precision](#how-the-accurate-versions-keep-precision).

## Why precision is lost: subtracting from one

Most of these formulas contain 1 − u, or a related quantity such as 1 − u² or 1 − z². That
subtraction is where precision is lost, and it is lost at whichever end of the range the formula
is most sensitive to.

A 32-bit input can tell apart values of u one input step, 2⁻³², apart. A `float` has a 24-bit
significand, so its float spacing depends on the size of the value:

- Just below 1, consecutive floats are 2<sup>−24</sup> apart. Converting u to `float` there merges
  every 256 neighbouring inputs into one value, and rounding to nearest can even give exactly 1.
- Near 0, the float spacing is much finer than the input step, so every input below about
  2<sup>−8</sup> gets its own float.

So u itself is precise near 0 and coarse near 1, and the complement ū the other way round. The
problem is computing ū as 1 − u in floating point:

- **Near u = 1**, the subtraction 1 − u is exact, but u has already been rounded to a float
  spacing of 2<sup>−24</sup>. In the top 1/4096 of the range, about a million inputs give only 4096
  distinct values of 1 − u, and those small values are the ones a tail is built from. For
  `exponential` this cuts the tail off. The largest output of `standard` is −ln 2<sup>−24</sup> ≈ 16.64, where the input could support
  −ln 2<sup>−32</sup> ≈ 22.18.
- **Near u = 0**, the result of 1 − u is close to 1, so it is rounded to a float spacing of
  2<sup>−24</sup>. The small differences that u carried are lost. Every input below 2<sup>−25</sup> gives
  1 − u = 1, and the output collapses onto a few values.

The effect is a loss of resolution, not just of accuracy. Many neighbouring inputs give the same
output, so the output carries less information (entropy) than the input did. Sampling then fills
the extreme parts of a distribution, its tails, the poles of a sphere or the rim of a hemisphere,
with a few repeated values.

The condition number is the precise way to say how sensitive a formula is. For a function g it
is C = |x g′(x) / g(x)|: the relative change in the output for a small relative change in the
input. A rounding error of half a unit in the last place (ulp) in the input becomes an error of
about C/2 ulp in the output. The textbook formulas have a condition number that grows without
limit at one or both ends of the range. The accurate versions are rearranged so that it stays
small everywhere. For example, √(1 − u) is badly conditioned in u near 1, but the same value √ū
has condition number ½ in ū, everywhere. So the fix is to obtain ū exactly, not to rewrite the
formula in u.

| Formula | Condition number | Where it grows without limit |
|---|---|---|
| √(1 − u) in u | u / (2ū) | u → 1 |
| √(1 − z²) in z | z² / (1 − z²) | z → ±1, the poles |
| −ln(1 − u) with 1 − u rounded | about 2<sup>−24</sup> / u relative error from the subtraction | u → 0 |
| √(−2 ln u / u) in u | ½ \|1/ln u − 1\| | u → 1 |

## How the accurate versions keep precision

The accurate versions use four techniques. Each one avoids rounding before the cancellation
instead of trying to repair it afterwards.

### 1. Take the complement in integer arithmetic

The complement ū = (2³² − x) · 2⁻³² is computed with an exact integer subtraction, so it is
rounded to `float` once, with full relative precision at every size. `cosine_hemisphere::accurate`
does this.

The bitwise complement `~x` is cheaper, since it needs no 64-bit value, but it is one input step
away from ū and has the endpoint convention of u. The `improved` versions of `cosine_hemisphere`
and `uniform_hemisphere` use it.

### 2. Compute polynomials exactly in 64-bit integers

The product of two 32-bit values fits in 64 bits, so some formulas can be evaluated exactly
before anything is rounded:

- 1 − u² = (2<sup>64</sup> − x²) / 2<sup>64</sup>, in `uniform_hemisphere::accurate`.
- 1 − (1 − 2u)² = (2<sup>62</sup> − (x − 2<sup>31</sup>)²) / 2<sup>62</sup>, in
  `uniform_sphere::accurate`. Here x − 2<sup>31</sup> is computed as a signed 32-bit value, so
  both poles, x = 0 and x = 2<sup>32</sup> − 1, are represented exactly.

The exact integer is then rounded to `float` once, scaled by a power of two and passed to the
square root, which halves its relative error.

### 3. Factor out the cancellation

For `float` input, the difference of squares can be factored so that the subtraction that
cancels is exact:

- 1 − u² = (1 + u)(1 − u). For u ≥ ½, 1 − u is exact (Sterbenz's lemma).
- 1 − (1 − u)² = u(2 − u). This avoids forming 1 − u at all.
- 1 − (1 − 2u)² = 4uū. With the split representation below, this becomes
  4a(1 − a) with a = |s| ≤ ½, which is well conditioned at both poles.

### 4. The split representation, with log1p

`fixed_point_cast<float, fixed_range::split>` reads the same 32-bit input as a signed value, which
gives the split representation s in [−½, ½). Both ends of the original interval now sit next to
zero, where the float spacing is finest:

- For u near 0, s = u, with full precision.
- For u near 1, s = −ū. Its magnitude is the complement, computed exactly in integer arithmetic.

The input is cut at its midpoint, but nothing is lost. The cut is only a change of
representation, and the transform picks the matching formula on each side. The two pieces join
continuously, so the overall mapping from input to output is unchanged and stays monotone on each
half.

For the exponential, the two halves use:

- s ≥ 0: −ln ū = −log1p(−s). The function `log1p` computes ln(1 + y) accurately for small y,
  so the small outputs near u = 0 keep full resolution.
- s < 0: −ln ū = −ln(−s). The argument −s is the complement ū, so the tail keeps full
  resolution out to −ln 2<sup>−32</sup> ≈ 22.18.

On each half the condition number is at most 1/ln 2 ≈ 1.44, so every output is accurate to a
couple of ulp across the whole range. The polar normal transforms use the same pair the other way
round where they need ln u rather than ln ū: ln s for s ≥ 0, and log1p(s) for s < 0.

The half is chosen by the top bit of the sample itself, so no extra random bit is needed. That is
what keeps stratification. Inputs that are close together give outputs that are close together.
That includes inputs on either side of the original midpoint, where the formula switches but the
value does not jump. This fixed-point split is the main idea behind the accurate versions. See
[Prior art, and what is new here](#prior-art-and-what-is-new-here).

## The transforms

The snippets below assume:

```cpp
#include <cmath>
#include <cstdint>
#include "numerics/distribution/cosine_hemisphere.hpp"   // and the other headers as needed

using namespace mmj::numerics;
using namespace mmj::numerics::distribution;

constexpr float two_pi = 6.28318530718f;
```

### Cosine-weighted hemisphere

`cosine_hemisphere` turns a uniform sample into cos θ, the z component of a direction on the
hemisphere drawn with density proportional to cos θ (Malley's method). With u uniform, the
direction has z = √ū and distance from the axis r = √u. This is a reversed transform.

```cpp
// x0, x1: two uniform 32-bit samples, for example one 2D point of a stratified set
float z   = cosine_hemisphere::accurate(x0);                 // cos θ = √ū
float r   = std::sqrt(fixed_point_cast<float>(x0));         // sin θ = √u
float phi = two_pi * fixed_point_cast<float>(x1);
float dir[3] = { r * std::cos(phi), r * std::sin(phi), z };
```

| Version | Method | Behaviour |
|---|---|---|
| `standard` | √(1 − u) with u rounded down to `float` | Directions near the rim (u → 1, z → 0) collapse onto a few values. |
| `improved` | √ of the bitwise complement `~x`, read as fixed point | Resolution at the rim, one input step from the reference. |
| `accurate` | √ū, with ū = (2<sup>32</sup> − x) · 2<sup>−32</sup> | One rounding before the square root; error under 1 ulp. |

### Uniform hemisphere

`uniform_hemisphere` is for directions distributed uniformly over the hemisphere, where z = u
and the distance from the axis is sin θ = √(1 − u²) = √(ū(1 + u)). The class returns sin θ, a
reversed transform. Use the sample itself for z.

```cpp
float z   = fixed_point_cast<float>(x0);
float r   = uniform_hemisphere::accurate(x0);                // √(1 − u²)
float phi = two_pi * fixed_point_cast<float>(x1);
float dir[3] = { r * std::cos(phi), r * std::sin(phi), z };
```

| Version | Method | Behaviour |
|---|---|---|
| `standard` | √(1 − u²) in `float` | Precision lost near the rim of the hemisphere's base, u → 1. |
| `improved` | v = `~x` · 2⁻³², the bitwise complement, then √(v(2 − v)) | Resolution near u → 1, one input step from the reference. |
| `accurate` | √((2<sup>64</sup> − 1 − x²) · 2<sup>−64</sup>), exact integer product | One rounding before the square root. Subtracting from 2<sup>64</sup> − 1 avoids overflow and changes the result by 2<sup>−64</sup>, which is negligible. |

`uniform_hemisphere_float` and `uniform_hemisphere_reverse_float` do the same for a `float` input
in [0, 1]. Their accuracy is measured over every `float` in (0, 1]. The first computes √((1 + u)(1 − u)) for z = u. The second is forward: it computes
√(u(2 − u)) for z = 1 − u, so the caller supplies the complement and the class never forms one.

### Uniform sphere

`uniform_sphere` is for points distributed uniformly over the whole sphere, where z = 1 − 2u and
the distance from the axis is sin θ = √(1 − z²). Both poles are sensitive, so this is where the
textbook formula does worst. The class returns sin θ.

```cpp
float z   = -fixed_point_cast<float, fixed_range::full>(x0);  // 1 − 2u, exact around the equator
float r   = uniform_sphere::accurate(x0);                      // √(1 − z²)
float phi = two_pi * fixed_point_cast<float>(x1);
float dir[3] = { r * std::cos(phi), r * std::sin(phi), z };
```

| Version | Method | Behaviour |
|---|---|---|
| `standard` | z = 1 − 2u, √(1 − z²) in `float` | Precision lost at both poles. |
| `improved` | split representation s, a = \|s\|, 2√(a(1 − a)) | Uses 1 − z² = 4uū, symmetric about the equator. Both poles keep their resolution. |
| `accurate` | √((2<sup>62</sup> − (x − 2<sup>31</sup>)²) · 2<sup>−62</sup>), exact integer product | One rounding before the square root. |

### Exponential

`exponential` returns an exponential variate with rate 1, using the inverse of its cumulative
distribution, −ln ū. This is a forward transform. Divide by the rate λ for other rates. Exponential sampling is used,
for example, for free-flight distances in participating media.

```cpp
float distance = exponential::accurate(x) / sigma_t;
```

| Version | Method | Behaviour |
|---|---|---|
| `standard` | −ln(1 − u) in `float`, with u rounded down so 1 − u is never 0 | Small values lose resolution (u → 0) and the tail stops at about 16.64 (u → 1). |
| `accurate` | split representation s: −log1p(−s) for s ≥ 0, −ln(−s) for s < 0 | Full resolution at both ends. The tail reaches −ln 2<sup>−32</sup> ≈ 22.18. |

### Normal distribution by the polar method

The Marsaglia–Bray polar method maps a point p of the unit disc to a pair of independent normal
variates p · √(−2 ln |p|² / |p|²). The squared radius |p|² is uniform, so the library takes it to
be u. The radius of the result is √(−2 ln u), which has the Rayleigh distribution. Both classes
in `normal.hpp` return the scale factor, a reversed transform for `normal_polar` and a forward one
for `normal_polar_modified`. The caller supplies the disc point. For stratified input,
build the point from the same sample, for example with r = √u and an angle from a second sample.

```cpp
float u   = fixed_point_cast<float>(x0);
float r   = std::sqrt(u);
float phi = two_pi * fixed_point_cast<float>(x1);
float k   = normal_polar_modified::accurate(x0);
float g0  = r * std::cos(phi) * k;   // two independent standard normal variates
float g1  = r * std::sin(phi) * k;
```

`normal_polar` is the classic mapping. The centre of the disc goes to infinity and the rim goes
to the origin, so the outermost part of the disc becomes the most probable region, near the mode.

`normal_polar_modified` uses ū in place of u inside the logarithm, √(−2 ln ū / u). Since ū is
also uniform (up to the endpoint convention), the output is still normal, but the direction
changes: `normal_polar` is reversed and `normal_polar_modified` is forward. The origin stays at
the origin, the rim goes to infinity, and the mapping grows steadily outward. Low-discrepancy
or blue-noise structure in the disc carries over to most of the distribution, and especially to
the region near the mode.

One way to see the difference is the local anisotropy of the radial map, α = (r / r′)(dr′/dr),
the ratio of radial to tangential stretching at disc radius r. An isotropic map has α = 1, which
keeps the shape of small neighbourhoods.

- Classic, r′ = √(−2 ln r²): α = 1 / (−2 ln r). It grows without limit at the rim, which maps to
  the mode, so neighbourhoods are stretched radially exactly where the distribution is densest.
- Modified, r′ = √(−2 ln(1 − r²)): α = r² / ((1 − r²)(−ln(1 − r²))). It tends to 1 at the centre,
  where the map is close to a uniform scaling by √2. The distortion is pushed out to the tails,
  where there are few samples.

This only matters for structured input, such as blue noise, low-discrepancy sequences, or
jittered grids. For independent random samples both mappings give the same distribution. The
notebook [Marsaglia Polar Method for Structured Random Sequences](https://observablehq.com/@workspace-zero/marsaglia-modified)
gives the background and illustrations.

| Version | Method | Behaviour |
|---|---|---|
| `normal_polar::standard` | √(−2 ln u / u) | Loses precision near the mode, where u → 1 and ln u → 0. |
| `normal_polar::accurate` | split representation s: ln s for s ≥ 0, log1p(s) for s < 0 | Accurate at both ends. |
| `normal_polar_modified::standard` | √(−2 ln(1 − u) / u) in `float` | Loses precision near the mode (u → 0) and truncates the tail (u → 1). |
| `normal_polar_modified::accurate` | split representation s: log1p(−s) for s ≥ 0, ln(−s) for s < 0 | Accurate at both ends. |

## How accuracy is measured

The accuracy tests in `tests/numerics/distribution/` evaluate each version for every one of the
2<sup>32</sup> inputs and compare it with `reference`. They run in Release builds with
`ctest --preset accuracy` and take several minutes. For each version they report:

- **Exact:** the share of inputs whose result equals the reference bit for bit.
- **Unique:** the number of distinct output values.
- **Entropy and loss:** the Shannon entropy of the output in bits, treating each input as equally
  likely, and how far it falls short of the 32 bits of the input. A version that merges many
  inputs into one output loses entropy, even if each output is close to the reference.
- **Quality:** entropy as a percentage of the input's 32 bits.
- **Errors:** absolute, relative, and ulp error against the reference (mean, root mean square and
  maximum). The ulp error of each sample is rounded down to a whole number before it is
  accumulated.

Neighbouring inputs often round to the same float, so even a correctly rounded result loses some
entropy. The aim is to keep the loss small, not to reach zero.

These are the results of one run of the accuracy sweeps (GCC 13.3, Release build, x86-64).
Entropy is out of the 32 bits of the input unless the input range column says otherwise. Maximum
ulp errors are whole numbers rounded down, as described above, so a maximum of 1 means an error
below 2 ulp.

| Version | Input range | Exact | Distinct outputs | Entropy (bits) | Mean ulp | Max ulp |
|---|---|---:|---:|---:|---:|---:|
| `cosine_hemisphere::standard` | all | 59.1% | 12,582,912 | 23.49 | 3.53 | 122,354,445 |
| `cosine_hemisphere::improved` | all | 73.0% | 46,137,343 | 24.01 | 0.29 | 3,474,675 |
| `cosine_hemisphere::accurate` | all | 86.8% | 46,137,343 | 24.01 | 0.13 | 1 |
| `uniform_hemisphere::standard` | all | 70.5% | 9,267,494 | 22.64 | 2.00 | 16,711,551 |
| `uniform_hemisphere::improved` | all | 91.0% | 41,951,216 | 23.16 | 0.11 | 2,456,966 |
| `uniform_hemisphere::accurate` | all | 86.6% | 41,945,938 | 23.14 | 0.13 | 1 |
| `uniform_sphere::standard` | all | 55.5% | 15,583,521 | 23.44 | 4.39 | 122,354,445 |
| `uniform_sphere::improved` | all | 72.3% | 78,436,629 | 24.61 | 0.28 | 2 |
| `uniform_sphere::accurate` | all | 86.6% | 75,505,679 | 24.14 | 0.13 | 1 |
| `exponential::standard` | all | 22.9% | 16,777,216 | 23.95 | 4.70 | 16,646,144 |
| `exponential::accurate` | all | 76.2% | 104,316,569 | 25.59 | 0.24 | 2 |
| `normal_polar::standard` | 0xf0000001 to 0xffffffff (28 bits) | 8.8% | 1,048,577 | 20.00 | 27.0 | 16,711,552 |
| `normal_polar::accurate` | 1 to 0xffffffff | 74.8% | 97,732,359 | 25.44 | 0.25 | 2 |
| `normal_polar_modified::standard` | 1 to 0x7fffffff (31 bits) | 44.3% | 44,953,634 | 24.21 | 3.78 | 11,863,283 |
| `normal_polar_modified::accurate` | 1 to 0xffffffff | 82.3% | 20,673,036 | 23.34 | 0.18 | 1 |

The very large maximum errors of the `standard` versions are where the reference is close to zero,
at the rim or the poles, and the standard formula returns zero or a value many times too large.

Two cases need care when reading the table:

- The polar normal classes return a scale factor, not the sample itself. For small u the scale
  factor of `normal_polar_modified` is close to √2 and changes slowly, so many inputs round to the
  same float even when every result is correctly rounded. The sample itself, √u times the scale
  factor, keeps the resolution. The `standard` version shows more distinct outputs only because
  its errors scatter neighbouring results.
- The `float`-input classes are tested over every float bit pattern from the smallest subnormal up
  to 1, so their entropy counts are not comparable with the 32-bit classes. There,
  `uniform_hemisphere_float::accurate` and `uniform_hemisphere_reverse_float::accurate` have a
  maximum error below 2 ulp, against 512 ulp and 16,777,215 ulp for their `standard` versions.

## Known limitations

- `normal_polar::accurate(0)` and `normal_polar::standard(0)` return infinity, because u = 0 has
  no finite image under the classic polar method. `normal_polar_modified::accurate(0)` and
  `normal_polar_modified::standard(0)` return NaN, because they compute 0/0 where the limit is √2.
  Exclude x = 0, or handle it, when using these classes. The accuracy tests start at x = 1.
- `normal_polar::standard` and `normal_polar_modified::standard` round u to nearest, so inputs of
  0xffffff80 and above give u = 1 and an infinite or NaN result. They are baselines only.
- Some versions compute part of the formula in `double`: the polar normal transforms, the scaling
  in `uniform_hemisphere::accurate` and `uniform_sphere::accurate`, and
  `uniform_hemisphere::improved`. On hardware where `double` is slow or unavailable, such as most
  GPUs, timing and accuracy will differ from the figures here.
- The `improved` versions of `cosine_hemisphere` and `uniform_hemisphere` use the bitwise complement `~x`, so
  they are one input step away from the reference. They are valid samplers, but part of their reported
  error comes from that offset.

## Prior art, and what is new here

**The main contribution: a fixed-point split of one sample.** `fixed_range::split` reinterprets
the 32-bit input as a signed integer before it is converted to `float`. This gives the split
representation: the upper half of [0, 1) moves below zero as −ū, so both ends of the original
interval meet at zero, and the half is chosen by the sample's own top bit. Two things follow from doing the split in fixed point on a single sample:

- **Stratification is kept.** Each transform is a fixed, piecewise-monotone function of one
  input, and the two pieces join continuously at the original midpoint, where the formula
  switches. Stratified, low-discrepancy and blue-noise inputs keep their structure through the
  transform. No extra random bit is drawn.
- **Both tails get full precision.** The ends of [0, 1) are represented next to zero, where
  the float spacing is finest, and the complement ū is formed exactly in integer arithmetic. With
  `log1p` on the positive side and `log` on the negative side, the exponential keeps the input's
  resolution at both ends: small values near u = 0 and the tail out to −ln 2<sup>−32</sup> ≈ 22.18
  near u = 1.

The same split also drives the geometric transforms. For example, `uniform_sphere::improved`
computes 2√(a(1 − a)) with a = |s|, so both poles keep their resolution.

**Related work.**

- *Splitting at the median.* Keith Pedersen's paper *Reconditioning your quantile function*
  ([arXiv:1704.07949](https://arxiv.org/abs/1704.07949), 2017–18) analyses, using the condition
  number, how inverse-transform sampling loses precision in the tails. It proposes a *quantile
  flip-flop*: split the distribution at the median, then sample the small-value half with
  −log1p(−u) and the large-value half with −ln u, for u in (0, ½]. His
  [pqRand](https://github.com/keith-pedersen/pqRand) library applies the same idea to the polar
  normal method. The condition-number analysis in this document follows Pedersen. Pedersen chooses
  the half with a separate random bit and draws a fresh uniform value, which breaks the
  stratification of the input.
- *A centred uniform.* Juan Lucas Rey's draft C++ proposal `std::generate_canonical_centered`
  ([draft, July 2025](https://lists.isocpp.org/std-proposals/att-16111/generate_canonical_centered.pdf);
  [discussion, December 2025](https://lists.isocpp.org/std-proposals/2025/12/16141.php)) generates a
  floating-point uniform value centred on zero, with the sign drawn separately. It then samples
  the exponential as −ln(1 − u) for positive u and −ln(−u) for negative u. On the positive side,
  1 − u is rounded to a float spacing of 2<sup>−24</sup> before the logarithm. Against a 32-bit input, that
  discards about 8 bits of resolution in the small-value half, which `log1p(−u)` would have kept.

**Also in this library.**

- The exact 64-bit integer forms of 1 − u² and 1 − (1 − 2u)² for the hemisphere and sphere.
- The origin-preserving polar mapping, `normal_polar_modified`
  ([background](https://observablehq.com/@workspace-zero/marsaglia-modified)), combined with the
  split. This keeps the structure near the mode and the accuracy in both tails together.
- Each version is checked against a reference for all 2<sup>32</sup> inputs, with output entropy
  as a measure of resolution.

**Further reading.**

- G. Marsaglia and T. A. Bray, *A convenient method for generating normal variables*, SIAM Review
  6(3), 1964.
- G. Ökten and A. Göncü, *Generating low-discrepancy sequences from the normal distribution:
  Box–Muller or inverse transform?*, Mathematical and Computer Modelling 53(5–6), 2011.
- M. Pharr, [*Sampling in Floating Point*](https://pharr.org/matt/blog/2022/03/05/sampling-fp-unit-interval),
  2022, on rounding when converting integers to floats in [0, 1).
- F. Goualard, [*Drawing random floating-point numbers from an interval*](https://hal.archives-ouvertes.fr/hal-03282794v3),
  ACM Transactions on Modeling and Computer Simulation, 2022.
- P. Shirley et al., *Sampling Transformations Zoo*, Ray Tracing Gems, chapter 16, 2019, for the
  textbook forms of these transforms.
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd edition, SIAM, 2002, on
  condition numbers.
