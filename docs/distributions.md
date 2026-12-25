# Distributions

> **Status:** experimental. These headers are not yet part of the planned first release, and their
> names and signatures may change.

The headers in `include/numerics/distribution/` turn one uniformly distributed sample into the
value that a sampling routine needs: the cosine of the polar angle for a cosine-weighted
hemisphere, the radius of a point on the unit sphere, an exponential variate, and so on. Each
transform comes in several versions. They differ only in how much precision they keep. The
`accurate` versions are designed to keep the most.

The input is usually a 32-bit unsigned integer `x`. It is read as a 0.32 fixed-point number, so
it stands for the uniform value u = x / 2<sup>32</sup> in [0, 1). This is the natural output of
a random number generator, a low-discrepancy sequence or a blue-noise table. Two classes take a
`float` in [0, 1) instead.

The transforms are designed for stratified and quasi-random input. Every version is a fixed
function of its one input. None of them draws an extra random bit, so the structure of a
stratified or low-discrepancy sample set carries through to the output.

## Contents

- [Quick reference](#quick-reference)
- [Density, distribution and quantile functions](#density-distribution-and-quantile-functions)
- [Forward and reversed quantiles](#forward-and-reversed-quantiles)
- [Why precision is lost: subtracting from one](#why-precision-is-lost-subtracting-from-one)
- [How the accurate versions keep precision](#how-the-accurate-versions-keep-precision)
- [The transforms](#the-transforms)
- [How accuracy is measured](#how-accuracy-is-measured)
- [Known limitations](#known-limitations)
- [Prior art, and what is new here](#prior-art-and-what-is-new-here)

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
| `cosine_hemisphere` | `cosine_hemisphere.hpp` | `uint32_t` | cos θ = √(1 − u), the z component of a cosine-weighted direction on the hemisphere |
| `uniform_hemisphere` | `uniform_hemisphere.hpp` | `uint32_t` | sin θ = √(1 − u²), the distance from the axis of a uniformly distributed direction with z = u |
| `uniform_hemisphere_float` | `uniform_hemisphere.hpp` | `float` u | √(1 − u²) |
| `uniform_hemisphere_reverse_float` | `uniform_hemisphere.hpp` | `float` u | √(u(2 − u)) = √(1 − (1 − u)²), the same with z = 1 − u |
| `uniform_sphere` | `uniform_sphere.hpp` | `uint32_t` | sin θ = √(1 − z²), the distance from the axis of a uniformly distributed point on the sphere with z = 1 − 2u |
| `exponential` | `exponential.hpp` | `uint32_t` | −ln(1 − u), an exponential variate with rate 1 |
| `normal_polar` | `normal.hpp` | `uint32_t` | √(−2 ln u / u), the polar-method scale factor that maps a point of the unit disc with squared radius u to a normal variate in the plane |
| `normal_polar_modified` | `normal.hpp` | `uint32_t` | √(−2 ln(1 − u) / u), the same with the mapping reversed so that the origin stays at the origin |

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

How each class relates to Q:

- **Q(u).** `exponential` and `uniform_hemisphere_reverse_float` return the quantile function
  itself, so larger inputs give larger outputs.
- **Q(1 − u).** `cosine_hemisphere` returns √(1 − u), and `uniform_hemisphere` and
  `uniform_hemisphere_float` return √(1 − u²). Since 1 − u is also uniform, the distribution is
  the same, but the order is reversed: larger inputs give smaller outputs.
- **The sphere.** `uniform_sphere` uses z = 1 − 2u = Q(1 − u) and returns sin θ = √(1 − z²) =
  2√(u(1 − u)). That rises to 1 at the equator and falls again, so it is not a quantile function
  itself. Over the whole sphere sin θ has the same F as on the hemisphere, 1 − √(1 − r²).
- **The normal.** The two polar classes return a scale factor for a disc point with squared
  radius u, whose own radius is √u. `normal_polar_modified` returns Q(u) / √u and `normal_polar`
  returns Q(1 − u) / √u, with Q the Rayleigh quantile above, so the scaled point has a Rayleigh
  radius. The normal distribution's own F and Q have no closed form in elementary functions,
  which the polar method avoids.

These were checked numerically: F(Q(u)) = u, and the derivative of F is f, to rounding error. [Forward and reversed quantiles](#forward-and-reversed-quantiles) explains the two
directions, the endpoints each one reaches, and why some classes reverse.

## Forward and reversed quantiles

### Definitions

The quantile function Q = F⁻¹ is increasing. Evaluated at the complement, Q(1 − u) is
decreasing. It is the inverse of the survival function S(x) = 1 − F(x) = P(X > x), so it is
also called the inverse survival function, S⁻¹(u) = Q(1 − u). This page calls Q(u) the
*forward* quantile and Q(1 − u) the *reversed* quantile.

When U is uniform, so is 1 − U. So Q(U) and Q(1 − U) have exactly the same distribution. The two
forms differ only in which input goes to which output:

- **Forward, Q(u):** u = 0 gives the smallest output, and u near 1 gives the largest.
- **Reversed, Q(1 − u):** u = 0 gives the largest output, and u near 1 gives the smallest.

Both forms are monotone, so both keep stratification. A stratum [a, b) of inputs maps to one
interval of outputs with probability b − a, and neighbouring strata map to neighbouring
intervals. Reversing only flips the order. Each output is still a function of its one input,
with no extra random bit to choose a branch or a direction.

### The exact input grid: [0, 1) and (0, 1]

A 32-bit input x is read as u = x · 2⁻³², so u takes the values 0, 2⁻³², …, 1 − 2⁻³². That is
the half-open interval [0, 1): it reaches 0 but never 1. Each u is the left edge of its stratum
[x, x + 1) · 2⁻³².

The complement 1 − u then takes the values 2⁻³², …, 1, which is the interval (0, 1]: it reaches 1
but never 0. So the two forms reach opposite ends of the output range:

| Form | Argument | End reached | End never reached |
|---|---|---|---|
| Forward, Q(u) | u in [0, 1) | Q(0), the lower end | Q(1), the upper end |
| Reversed, Q(1 − u) | 1 − u in (0, 1] | Q(1), the upper end | Q(0), the lower end |

This matters when one end is infinite or undefined. These are the `accurate` outputs at the first
and last inputs:

| Class | Form | x = 0 | x = 2³² − 1 | Never reached |
|---|---|---|---|---|
| `exponential` | Q(u) | 0 | −ln 2⁻³² ≈ 22.18 | ∞ |
| `cosine_hemisphere` | Q(1 − u) | 1, the pole | 2⁻¹⁶ | 0, the horizon |
| `uniform_hemisphere` | Q(1 − u) | 1, the rim | 2⁻¹⁵·⁵ | 0, at the pole |
| `uniform_sphere` | sin θ for z = 1 − 2u | 0, the pole z = 1 | 2⁻¹⁵ | 0 at the pole z = −1 |
| `normal_polar` | Q(1 − u) / √u | ∞ | √2 · 2⁻¹⁶ | 0 |
| `normal_polar_modified` | Q(u) / √u | NaN (0/0, limit √2) | ≈ 6.66 | ∞ |

The common shortcut for the exponential, −ln u, is the reversed form. On this grid it returns ∞ at
x = 0, which the forward −ln(1 − u) avoids. The classic polar method is reversed in the same way,
which is why `normal_polar` returns ∞ at x = 0 (see [Known limitations](#known-limitations)).

The `improved` versions of `cosine_hemisphere` and `uniform_hemisphere` read `~x` = 2³² − 1 − x
as fixed point. That is 1 − u − 2⁻³², which lies in [0, 1) again. So they reach the other end
(z = 0 for `cosine_hemisphere`), miss the pole by one step, and are offset one input step from the
reference.

### Conditioning: which variable is near zero

As [the next section](#why-precision-is-lost-subtracting-from-one) explains, floating-point values
are dense near 0 and sparse near 1. So a formula is accurate when its sensitive end sits where its
argument is near zero, and that argument is held exactly. The condition number
C(v) = |v g′(v) / g(v)| shows this. Here each output is written as a function of u, and again as a
function of v = 1 − u:

| Output | In u | C in u | In v = 1 − u | C in v |
|---|---|---|---|---|
| cos θ, cosine hemisphere | √(1 − u) | u / (2(1 − u)), unbounded as u → 1 | √v | ½ everywhere |
| sin θ, uniform hemisphere | √(1 − u²) | u² / (1 − u²), unbounded as u → 1 | √(v(2 − v)) | (1 − v) / (2 − v), at most ½ |
| Exponential | −ln(1 − u) | u / ((1 − u)(−ln(1 − u))), unbounded as u → 1, tends to 1 as u → 0 | −ln v | 1 / \|ln v\|, unbounded as v → 1 |

For the two hemispheres, the reversed form in u and the forward form in v are the same function,
and the forward form in v is well conditioned everywhere. The unbounded C in u is not a flaw in the
formula. It says that a u rounded near 1 has already lost the information the output needs. So
the fix is to get v exactly, not to rewrite the formula in u.

The exponential is different: neither u nor v is well conditioned over the whole range. So its
accurate version holds whichever of the two is small, as described below.

### Which classes reverse, and why

The direction of each class was chosen for geometry or for sampling structure, and in one case
for precision. Precision comes from how each class obtains u or 1 − u exactly.

| Class | Form | Why this direction | How `accurate` keeps precision |
|---|---|---|---|
| `cosine_hemisphere` | Reversed | Geometry. In Malley's method the same u gives the disc radius r = √u, and z = √(1 − r²) = √(1 − u) is its partner. | Computes 1 − u = (2³² − x) · 2⁻³² in integers, exactly, then rounds once, near 0 where the grid is fine. √v has C = ½. |
| `uniform_hemisphere` | Reversed | Geometry. z = u is uniform (Archimedes' theorem), and r = √(1 − z²) is its partner. | Computes 1 − u² exactly as the integer 2⁶⁴ − 1 − x², then rounds once. |
| `uniform_hemisphere_float` | Reversed | Geometry, for a `float` input z. | Computes (1 + u)(1 − u). For u ≥ ½, 1 − u is exact in `float`. Precision already lost in rounding u cannot be recovered. |
| `uniform_hemisphere_reverse_float` | Forward | **Precision.** It takes v = 1 − z from the caller and computes √(v(2 − v)), never forming 1 − v. | Uses the well-conditioned form in v. |
| `uniform_sphere` | Reversed, z = 1 − 2u | Convention: u = 0 is the pole z = 1. Both poles are sensitive, so neither direction helps on its own. | Centres the input, i = x − 2³¹, and computes 1 − z² = 4u(1 − u) = (2⁶² − i²) · 2⁻⁶² exactly, so both poles keep their resolution. |
| `exponential` | Forward | Stays finite at x = 0, and keeps the order of the input. | Split representation. Below ½ it holds u and uses −log1p(−u). Above ½ it holds the exact complement s = u − 1 and uses −ln(−s) = −ln(1 − u): the reversed form, used only where it is well conditioned. |
| `normal_polar` | Reversed | Marsaglia and Bray's original method. | Split representation: ln s for s ≥ 0, log1p(s) for s < 0. |
| `normal_polar_modified` | Forward | Sampling structure. The disc centre stays at the mode and small neighbourhoods keep their shape (see [the polar method](#normal-distribution-by-the-polar-method)). | Split representation: log1p(−s) for s ≥ 0, ln(−s) for s < 0. |

In short, reversing changes which end of the range is reached and the order of the outputs. It
never changes the distribution or the stratification. Precision comes from holding whichever of
u and 1 − u is small as an exact value, in integers or in the split representation, and then
evaluating a form that is well conditioned in it.

## Why precision is lost: subtracting from one

Most of these formulas contain 1 − u, or a related quantity such as 1 − u² or 1 − z². That
subtraction is where precision is lost, and it is lost at whichever end of the range the formula
is most sensitive to.

A 32-bit input can tell apart values of u that differ by 2<sup>−32</sup>. A `float` has a 24-bit
significand, so its spacing depends on the size of the value:

- Just below 1, consecutive floats are 2<sup>−24</sup> apart. Converting u to `float` there merges
  every 256 neighbouring inputs into one value, and rounding to nearest can even give exactly 1.
- Near 0, floats are much closer together than 2<sup>−32</sup>, so every input below about
  2<sup>−8</sup> gets its own float.

So u itself is precise near 0 and coarse near 1. Its complement 1 − u is the other way round:

- **Near u = 1**, 1 − u is computed exactly, but from a u that has already been rounded to the
  2<sup>−24</sup> grid. In the top 1/4096 of the range, about a million inputs give only 4096
  distinct values of 1 − u, and those small values are the ones a tail is built from. For `exponential` this cuts the tail off. The
  largest output of `standard` is −ln 2<sup>−24</sup> ≈ 16.64, where the input could support
  −ln 2<sup>−32</sup> ≈ 22.18.
- **Near u = 0**, the result of 1 − u is close to 1, so it is rounded to the 2<sup>−24</sup>
  grid. The small differences that u carried are lost. Every input below 2<sup>−25</sup> gives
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
small everywhere.

| Formula | Condition number | Where it grows without limit |
|---|---|---|
| √(1 − u) in u | u / (2(1 − u)) | u → 1 |
| √(1 − z²) in z | z² / (1 − z²) | z → ±1, the poles |
| −ln(1 − u) with 1 − u rounded | about 2<sup>−24</sup> / u relative error from the subtraction | u → 0 |
| √(−2 ln s / s) in s | ½ \|1/ln s − 1\| | s → 1 |

## How the accurate versions keep precision

The accurate versions use four techniques. Each one avoids rounding before the cancellation
instead of trying to repair it afterwards.

### 1. Take the complement in integer arithmetic

For a 0.32 fixed-point input, the complement 1 − u is (2<sup>32</sup> − x) / 2<sup>32</sup>.
The integer subtraction is exact, so the complement is rounded to `float` once, with full
relative precision at every size. `cosine_hemisphere::accurate` does this.

A cheaper variant uses the bitwise complement `~x`, which is 2<sup>32</sup> − 1 − x. It gives
(1 − u) − 2<sup>−32</sup>, which is uniform over the same grid with the endpoints the other way
round. The `improved` versions of `cosine_hemisphere` and `uniform_hemisphere` use it.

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
- 1 − (1 − 2u)² = 4u(1 − u). With the split representation below, this becomes
  4a(1 − a) with a = |s| ≤ ½, which is well conditioned at both poles.

### 4. The split representation, with log1p

`fixed_point_cast<float, fixed_range::split>` reads the same 32-bit input as a signed value. It
returns s = u for u < ½ and s = u − 1 for u ≥ ½, so s is in [−½, ½). Both ends of the original
interval now sit next to zero, where floats are densest:

- For u near 0, s = u, with full precision.
- For u near 1, s = u − 1 = −(1 − u). Its magnitude is the complement, computed exactly in
  integer arithmetic.

The input is cut at its midpoint, but nothing is lost. The cut is only a change of
representation, and the transform picks the matching formula on each side. The two pieces join
continuously, so the overall mapping from input to output is unchanged and stays monotone on each
half.

For the exponential, the two halves use:

- s ≥ 0: −ln(1 − u) = −log1p(−s). The function `log1p` computes ln(1 + y) accurately for small y,
  so the small outputs near u = 0 keep full resolution.
- s < 0: −ln(1 − u) = −ln(−s). The argument −s is the exact complement, so the tail keeps full
  resolution out to −ln 2<sup>−32</sup> ≈ 22.18.

On each half the condition number is at most 1/ln 2 ≈ 1.44, so every output is accurate to a
couple of ulp across the whole range. The polar normal transforms use the same pair in the other
direction, `log` where s is small and `log1p` where 1 − s is small.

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
direction has z = √(1 − u) and distance from the axis r = √u.

```cpp
// x0, x1: two uniform 32-bit samples, for example one 2D point of a stratified set
float z   = cosine_hemisphere::accurate(x0);                 // cos θ = √(1 − u)
float r   = std::sqrt(fixed_point_cast<float>(x0));         // sin θ = √u
float phi = two_pi * fixed_point_cast<float>(x1);
float dir[3] = { r * std::cos(phi), r * std::sin(phi), z };
```

| Version | Method | Behaviour |
|---|---|---|
| `standard` | √(1 − u) with u rounded down to `float` | Directions near the rim (u → 1, z → 0) collapse onto a few values. |
| `improved` | √ of `~x` read as fixed point | Resolution at the rim, one grid step from the reference. |
| `accurate` | √((2<sup>32</sup> − x) · 2<sup>−32</sup>) | One rounding before the square root; error under 1 ulp. |

### Uniform hemisphere

`uniform_hemisphere` is for directions distributed uniformly over the hemisphere, where z = u
and the distance from the axis is sin θ = √(1 − u²). The class returns sin θ. Use the sample
itself for z.

```cpp
float z   = fixed_point_cast<float>(x0);
float r   = uniform_hemisphere::accurate(x0);                // √(1 − u²)
float phi = two_pi * fixed_point_cast<float>(x1);
float dir[3] = { r * std::cos(phi), r * std::sin(phi), z };
```

| Version | Method | Behaviour |
|---|---|---|
| `standard` | √(1 − u²) in `float` | Precision lost near the rim of the hemisphere's base, u → 1. |
| `improved` | v = `~x` as fixed point, √(v(2 − v)) | Resolution near u → 1, one grid step from the reference. |
| `accurate` | √((2<sup>64</sup> − 1 − x²) · 2<sup>−64</sup>), exact integer product | One rounding before the square root. Subtracting from 2<sup>64</sup> − 1 avoids overflow and changes the result by 2<sup>−64</sup>, which is negligible. |

`uniform_hemisphere_float` and `uniform_hemisphere_reverse_float` do the same for a `float` input
in [0, 1]. The first computes √((1 + u)(1 − u)) for z = u. The second computes √(u(2 − u)) for
z = 1 − u, which never forms 1 − u.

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
| `improved` | split s, a = \|s\|, 2√(a(1 − a)) | Uses 1 − z² = 4u(1 − u), symmetric about the equator. Both poles keep their resolution. |
| `accurate` | √((2<sup>62</sup> − (x − 2<sup>31</sup>)²) · 2<sup>−62</sup>), exact integer product | One rounding before the square root. |

### Exponential

`exponential` returns an exponential variate with rate 1, using the inverse of its cumulative
distribution, −ln(1 − u). Divide by the rate λ for other rates. Exponential sampling is used,
for example, for free-flight distances in participating media.

```cpp
float distance = exponential::accurate(x) / sigma_t;
```

| Version | Method | Behaviour |
|---|---|---|
| `standard` | −ln(1 − u), with u rounded down so 1 − u is never 0 | Small values lose resolution (u → 0) and the tail stops at about 16.64 (u → 1). |
| `accurate` | split s: −log1p(−s) for s ≥ 0, −ln(−s) for s < 0 | Full resolution at both ends. The tail reaches −ln 2<sup>−32</sup> ≈ 22.18. |

### Normal distribution by the polar method

The Marsaglia–Bray polar method maps a point p of the unit disc, with squared radius s = |p|²,
to a pair of independent normal variates p · √(−2 ln s / s). The radius of the result is
√(−2 ln s), which has the Rayleigh distribution because s is uniform. Both classes in `normal.hpp`
return that scale factor, for s = u. The caller supplies the disc point. For stratified input,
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

`normal_polar_modified` uses 1 − s in place of s inside the logarithm, √(−2 ln(1 − s) / s). Since
1 − s is also uniform, the output is still normal, but the mapping is reversed. The origin stays
at the origin, the rim goes to infinity, and the mapping grows steadily outward. Low-discrepancy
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
| `normal_polar::accurate` | split s: ln s for s ≥ 0, log1p(s) for s < 0 | Accurate at both ends. |
| `normal_polar_modified::standard` | √(−2 ln(1 − u) / u) | Loses precision near the mode (u → 0) and truncates the tail (u → 1). |
| `normal_polar_modified::accurate` | split s: log1p(−s) for s ≥ 0, ln(−s) for s < 0 | Accurate at both ends. |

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

- `normal_polar::accurate(0)` and `normal_polar::standard(0)` return infinity, because s = 0 has
  no finite image under the classic polar method. `normal_polar_modified::accurate(0)` and
  `normal_polar_modified::standard(0)` return NaN, because they compute 0/0 where the limit is √2.
  Exclude x = 0, or handle it, when using these classes. The accuracy tests start at x = 1.
- `normal_polar::standard` and `normal_polar_modified::standard` round u to nearest, so inputs of
  0xffffff80 and above give u = 1 and an infinite or NaN result. They are baselines only.
- Some versions compute part of the formula in `double`: the polar normal transforms, the scaling
  in `uniform_hemisphere::accurate` and `uniform_sphere::accurate`, and
  `uniform_hemisphere::improved`. On hardware where `double` is slow or unavailable, such as most
  GPUs, timing and accuracy will differ from the figures here.
- The `improved` versions of `cosine_hemisphere` and `uniform_hemisphere` use `~x`, so they are
  one input step away from the reference. They are valid samplers, but part of their reported
  error comes from that offset.

## Prior art, and what is new here

**The main contribution: a fixed-point split of one sample.** `fixed_range::split` reinterprets
the 32-bit input as a signed integer before it is converted to `float`. This flips the two halves
of [0, 1) so that both ends of the original interval meet at zero, and the half is chosen by the
sample's own top bit. Two things follow from doing the split in fixed point on a single sample:

- **Stratification is kept.** Each transform is a fixed, piecewise-monotone function of one
  input, and the two pieces join continuously at the original midpoint, where the formula
  switches. Stratified, low-discrepancy and blue-noise inputs keep their structure through the
  transform. No extra random bit is drawn.
- **Both tails get full precision.** The ends of [0, 1) are represented next to zero, where
  floats are densest, and the complement 1 − u is formed exactly in integer arithmetic. With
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
  1 − u is rounded to the 2<sup>−24</sup> grid before the logarithm. Against a 32-bit input, that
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
