# Distributions

[Numerics home](https://mr-matthew-jones.github.io/numerics/)

The headers in `include/mmj/numerics/distribution/` turn one uniformly distributed sample into the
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

- [Terms](#terms)
- [Quick reference](#quick-reference)
- [Density, distribution and quantile functions](#density-distribution-and-quantile-functions)
- [Forward and reversed quantiles](#forward-and-reversed-quantiles)
- [Why precision is lost: subtracting from one](#why-precision-is-lost-subtracting-from-one)
- [How the accurate versions keep precision](#how-the-accurate-versions-keep-precision)
- [The transforms](#the-transforms)
- [Sampling from a generator of pairs](#sampling-from-a-generator-of-pairs)
- [Selecting a version by template argument](#selecting-a-version-by-template-argument)
- [How accuracy is measured](#how-accuracy-is-measured)
- [Known limitations](#known-limitations)
- [Prior art, and what is new here](#prior-art-and-what-is-new-here)

## Terms

The page uses these terms throughout. The last three are the independent ideas that the
transforms combine: the direction, which end of the interval is included, and where precision is
concentrated.

| Term | Meaning |
|---|---|
| **Input step** | 2⁻³², the spacing between neighbouring values of u. |
| **Float spacing** | The distance between neighbouring `float` values: 2⁻²⁴ just below 1, much finer near 0. |
| **u** | The input as fixed point, x · 2⁻³², in [0, 1). |
| **Complement, ū** | 1 − u, computed exactly as (2³² − x) · 2⁻³², in (0, 1]. |
| **Bitwise complement, `~x`** | 2³² − 1 − x, which as fixed point is ū − 2⁻³², in [0, 1). See [technique 1](#1-take-the-complement-in-integer-arithmetic). |
| **Forward and reversed** | The direction: a forward transform uses Q(u), a reversed one Q(ū). See [Forward and reversed quantiles](#forward-and-reversed-quantiles). |
| **Endpoint convention** | Which end of the unit interval is included: [0, 1) or (0, 1]. See [Endpoint convention](#endpoint-convention). |
| **Split representation, s** | `FixedRange::Split`: s = u below ½ and s = −ū from ½, in [−½, ½). See [technique 4](#4-the-split-representation-with-log1p). |

In formulas ū and 1 − u are equal. In the description of a version's method, ū means the exact
value and 1 − u means a subtraction in floating point, which rounds.

## Quick reference

All classes are in namespace `mmj::numerics::distribution`. Each one has static member functions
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
| `NormalPolarScaleClassical` | `normal_polar_scale.hpp` | `uint32_t` | √(−2 ln u / u), the polar-method scale factor that maps a point of the unit disc with squared radius u to a normal variate in the plane |
| `NormalPolarScaleModified` | `normal_polar_scale.hpp` | `uint32_t` | √(−2 ln ū / u), the same with the opposite direction, so that the origin stays at the origin |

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

## Forward and reversed quantiles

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

The bitwise complement `~x` is reversed, like ū, but has the endpoint convention of u.

### Overview of the classes

What each class returns is in the [Quick reference](#quick-reference).

| Class | Direction | x = 0 | x = 2³² − 1 | Why this direction |
|---|---|---|---|---|
| `Exponential` | Forward | 0 | ≈ 22.18 | Finite at x = 0, and keeps the order of the input |
| `CosineHemisphere` | Reversed | 1, the pole | 2⁻¹⁶ | Malley's method: z partners the disc radius √u from the same input |
| `UniformHemisphere` | Reversed | 1, the rim | 2⁻¹⁵·⁵ | Partners z = u, which is uniform (Archimedes' theorem) |
| `UniformHemisphereF` | Reversed | – | – | Same geometry, for a `float` input |
| `UniformHemisphereComplementF` | Forward | – | – | Precision: the caller supplies 1 − z, so the class never forms a complement |
| `UniformSphere` | Neither: rises, then falls | 0, the pole z = 1 | 2⁻¹⁵ | z = 1 − 2u, and sin θ is symmetric about the equator |
| `Normal` | Forward | ≈ −6.34 | ≈ 6.34 | Keeps the order of the input, and finite and symmetric at both ends |
| `NormalF` | Forward | – | – | Same function, for a `float` input. −∞ at u = 0 and +∞ at u = 1 |
| `NormalPolarScaleClassical` | Reversed, Q(ū) / √u | ∞ | √2 · 2⁻¹⁶ | Marsaglia and Bray's original method |
| `NormalPolarScaleModified` | Forward, Q(u) / √u | √2, the limit | ≈ 6.66 | Keeps the disc centre at the mode (see [the polar method](#normal-distribution-by-the-polar-method)) |

The x = 0 and x = 2³² − 1 columns are the measured `accurate` outputs. The `float` classes have no
x.

Only `UniformHemisphereComplementF` chose its direction for precision. Elsewhere precision
does not depend on the direction. It comes from the next two sections: obtaining ū, or the product
that contains it, exactly, and correcting the logarithm for rounding where there is one.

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
  `Exponential` this cuts the tail off. The largest output of `standard` is
  −ln 2<sup>−24</sup> ≈ 16.64, where the input could support −ln 2<sup>−32</sup> ≈ 22.18.
- **Near u = 0**, the result of 1 − u is close to 1, so it is rounded to a float spacing of
  2<sup>−24</sup>. The small differences that u carried are lost. Every input below
  2<sup>−25</sup> gives 1 − u = 1, and the output collapses onto a few values.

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

The library uses five techniques. The `accurate` versions use 1, 2, 3 and 5. Technique 4, the split,
is used by `UniformSphere::improved`, and it is the slower alternative to technique 5 for the
functions with a logarithm.

### 1. Take the complement in integer arithmetic

The complement ū = (2³² − x) · 2⁻³² is computed with an exact integer subtraction, so it is
rounded to `float` once, with full relative precision at every size. `CosineHemisphere::accurate`
does this.

**Vector code.** 2³² − x needs 33 bits, so the plain conversion is from a 64-bit integer. AVX-512 has a
vector instruction for that, but SSE and AVX2 do not, and that one conversion used to keep the whole loop scalar.
In x86-64 builds without AVX-512, `CosineHemisphere`, `Exponential` and the normal polar classes
convert the upper and lower 16 bits separately instead, both exactly, and add them. Only the sum rounds,
so the converted value is the same for every input, which a test checks. It takes a few more
instructions, so it is used only where the compiler can vectorise the rest of the function:

- for the square root in `CosineHemisphere`, with `-fno-math-errno` or `-ffast-math`, and always with MSVC
- for the functions with a logarithm, with `-ffast-math`, or `/fp:fast` with MSVC

`-ffast-math` also changes the logarithm to a less accurate vector version, so its accuracy is measured
separately: see [Platforms and `-ffast-math`](#platforms-and--ffast-math). The code is in `distribution/detail/conversion.hpp`.

The bitwise complement `~x` = 2³² − 1 − x is cheaper, since it needs no 64-bit value. Read as
fixed point it is ū − 2⁻³², which has the same values as u in the opposite order. So it keeps the
resolution of ū, but it is one input step away from it and has the endpoint convention of u:
it reaches the end that u reaches. The `improved` versions of `CosineHemisphere` and
`UniformHemisphere` use it, so part of their reported error is that one-step offset.

### 2. Compute polynomials exactly in 64-bit integers

The product of two 32-bit values fits in 64 bits, so some formulas can be evaluated exactly
before anything is rounded:

- 1 − u² = (2<sup>64</sup> − x²) / 2<sup>64</sup>, in `UniformHemisphere::accurate`.
- 1 − (1 − 2u)² = (2<sup>62</sup> − (x − 2<sup>31</sup>)²) / 2<sup>62</sup>, in
  `UniformSphere::accurate`. Here x − 2<sup>31</sup> is computed as a signed 32-bit value, so
  both poles, x = 0 and x = 2<sup>32</sup> − 1, are represented exactly.

The exact integer is then rounded to `float` once, scaled by a power of two and passed to the
square root, which halves its relative error.

### 3. Factor out the cancellation

In floating point, the difference of squares can be factored so that the subtraction that
cancels is exact:

- 1 − u² = (1 + u)(1 − u). For u ≥ ½, 1 − u is exact (Sterbenz's lemma).
- 1 − (1 − u)² = u(2 − u). This avoids forming 1 − u at all.
- 1 − (1 − 2u)² = 4uū. With the split representation below, this becomes
  4a(1 − a) with a = |s| ≤ ½, which is well conditioned at both poles. `UniformSphere::improved`
  uses this.

### 4. The split representation, with log1p

This technique is the easiest to follow, but no `accurate` version uses it any more.

`fixed_point_cast<float, FixedRange::Split>` reads the 32-bit input as a signed value. That gives
the split representation s in [−½, ½):

- For u < ½, s = u, with full precision near 0.
- For u ≥ ½, s = −ū. Its magnitude is the complement, computed exactly in integer arithmetic, with
  full precision near 1.

So s holds u or ū in one number, and its sign says which. Both ends of the input sit next to zero,
where the float spacing is finest. The half is chosen by the sample's own top bit, and the
transform uses the matching formula on each side. The two pieces join continuously at the
midpoint, where the formula switches but the value does not jump, so the mapping from input to
output is unchanged and stratification is kept.

For the exponential, the two halves would use:

- s ≥ 0: −ln ū = −log1p(−s). The function `log1p` computes ln(1 + y) accurately for small y,
  so the small outputs near u = 0 keep full resolution.
- s < 0: −ln ū = −ln(−s). The argument −s is ū itself, so the tail keeps full resolution out to
  the input's limit.

On each half the condition number is at most 1/ln 2 ≈ 1.44, so every output is accurate to a
couple of ulp across the whole range. The classical polar transform would use the same pair the other
way round, because it needs ln u rather than ln ū: ln s for s ≥ 0, and log1p(s) for s < 0.

The cost is the branch. It depends on the top bit of the sample, so for input in random order the
processor mispredicts it half the time. That made these functions slower than `reference`, up to twice
the time on large arrays. The split is kept as a comment in the source of `Exponential::accurate` and
`NormalPolarScaleClassical::scale`.

### 5. Correct the logarithm for the rounding of its argument

`Exponential`, `NormalPolarScaleClassical` and `NormalPolarScaleModified` need the logarithm of a value that can
be close to 1, where `float` is too coarse. The `accurate` versions form that value exactly in integers,
round it to a `float` t, take a plain `log` of t, and make up for the rounding. There is no branch, no
`log1p` and no `double`.

- **Exponential: add the part that was lost.** ū and t are both whole numbers of input steps, so what the
  rounding lost, t − ū, is exact in integers. With d = (t − ū) / t, −ln ū ≈ d − ln t. The
  [derivation](#derivation-of-the-exponential-correction) is below.
- **Classical polar: scale by the complement.** ln u ≈ ln t · [ū / (1 − t)], with t kept below 1. If t were
  exactly u, the bracket would be 1. Otherwise it makes up for the rounding, because ln t / (1 − t) hardly
  changes near t = 1. This is due to Kahan, and is Theorem 4 of Goldberg (1991); see
  [further reading](#prior-art-and-what-is-new-here). The comment on `NormalPolarScaleClassical::scale(u, u_bar)`
  explains it step by step and compares it with the split.
- **Modified polar: nothing to correct.** The function needs ln ū / u, which is ln ū / (1 − ū). Using the same
  rounded ū in both places cancels the error for the same reason.

#### Derivation of the exponential correction

`Exponential::accurate` computes −ln ū in these lines. The conversions are written out here, and in the code they are functions, because
SSE and AVX2 need [another form of them](#1-take-the-complement-in-integer-arithmetic):

```cpp
const int64_t u_bar = (int64_t(1) << 32) - x;     // exact, in units of 2^-32
const float t = float(u_bar);                     // rounded
const float d = float(int64_t(t) - u_bar) / t;    // the exact loss, relative to t
return d - std::log(t * 0x1p-32f);                // -ln(t) - ln(1 - d)
```

**The identity.** In the code ū and t are counted in input steps. Below they are the values
themselves, which changes nothing for d, because it is a ratio. Define d by

    d = (t − ū) / t

Then t · d = t − ū, so ū = t − t · d = t · (1 − d), with no approximation. Taking logarithms,

    −ln ū = −ln t − ln(1 − d)

The rounding of ū was a relative error, a factor of 1 − d. The logarithm turns it into a separate term
that can be added back.

**The approximation.** The series for the logarithm is

    −ln(1 − d) = d + d²/2 + d³/3 + …

Keeping only the first term gives −ln ū ≈ d − ln t, and drops about d²/2.

**What is exact.** Only four operations round: the conversion to t, the division, the logarithm and the
final subtraction. The first is the one that is corrected.

- 2³² − x is an integer subtraction.
- t is a whole number of steps, at most 2³², so converting it back to an integer is exact, and so is
  subtracting ū.
- That difference is at most 128 steps, because floats just below 2³² are 256 apart. So it converts to
  `float` exactly.
- Multiplying t by 2⁻³² only changes its exponent.

**The size of the dropped term.** Rounding to 24 bits gives |d| ≤ 2⁻²⁴, so d²/2 ≤ 2⁻⁴⁹. What matters is its size
relative to the result, which can itself be as small as 2⁻³². There are two cases near u = 0:

- *x ≤ 128, so u ≤ 2⁻²⁵.* Here t rounds to 1, ln t = 0 and d = u. The result is d, and the dropped term is
  u²/2. Relative to the result that is u/2 ≤ 2⁻²⁶.
- *Larger x.* While t is just below 1, |d| is at most about 2⁻²⁵, so the dropped term is at most about 2⁻⁵¹.
  The result is more than 2⁻²⁵, so the ratio is again at most about 2⁻²⁶, and it falls as u grows.

An ulp is at least 2⁻²⁴ of the value, so the dropped term is at most ¼ ulp. A numerical check agrees: the
largest is 0.246 ulp, at x = 127.

**Both ends, without a branch.** For ū ≤ 2⁻⁸ the step count fits in 24 bits. Then t = ū, d = 0, and the result is
−ln ū directly, up to −ln 2⁻³² ≈ 22.18. At x = 0, d and ln t are both 0, so the result is exactly 0.
In between, d supplies whatever the rounding lost.

| x | t − ū, in steps | −ln t | d | d − ln t | Exact −ln ū |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 2.3283064 × 10⁻¹⁰ | 2.3283064 × 10⁻¹⁰ | 2.3283064 × 10⁻¹⁰ |
| 1000 | −24 | 2.3841861 × 10⁻⁷ | −5.5879368 × 10⁻⁹ | 2.3283067 × 10⁻⁷ | 2.3283067 × 10⁻⁷ |
| 1,000,000 | 64 | 2.3284285 × 10⁻⁴ | 1.4904630 × 10⁻⁸ | 2.3285775 × 10⁻⁴ | 2.3285775 × 10⁻⁴ |
| 2³² − 1 | 0 | 22.180710 | 0 | 22.180710 | 22.180710 |

**Why add rather than multiply.** The correction used for the classical polar transform would also work here,
as −ln ū ≈ −ln t · [u / (1 − t)] with t kept below 1. But there the logarithm, the division and the
multiplication each scale the whole result, so their rounding errors all count in full. In the sum, d is
usually a small part of the result, so its own rounding hardly matters. Where d is the whole result, the
logarithm is exactly 0. These are the largest errors against the true value, measured on about
170 million inputs:

| Method | Largest error |
|---|---:|
| Multiply by u / (1 − t) | 2.50 ulp |
| Split at ½, with `log` and `log1p` | 1.57 ulp |
| Add d | 1.28 ulp |

**Where it comes from.** The `log1p` of Sun's fdlibm corrects the rounding of 1 + y with the same first-order
term: with w = 1 + y rounded and c = (1 + y) − w, log(1 + y) ≈ log(w) + c / w. Here y = −u, w = t and
d = −c / w. The difference is that c comes from an integer subtraction, since the input is an integer. See
[further reading](#prior-art-and-what-is-new-here).

## The transforms

The snippets below assume:

```cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mmj/numerics/distribution/cosine_hemisphere.hpp>   // and the other headers as needed

using namespace mmj::numerics;
using namespace mmj::numerics::distribution;

constexpr float two_pi = 6.28318530718f;
```

### Cosine-weighted hemisphere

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

### Uniform hemisphere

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
in [0, 1]. The first computes √((1 + u)(1 − u)) for z = u (technique 3). The second computes
√(u(2 − u)) for z = 1 − u.

### Uniform sphere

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

### Exponential

`Exponential` returns an exponential variate with rate 1, using the inverse of its cumulative
distribution, −ln ū. Divide by the rate λ for other rates. Exponential sampling is used, for
example, for free-flight distances in participating media.

```cpp
float distance = Exponential::transform(x) / sigma_t;
```

| Version | Method | Behaviour |
|---|---|---|
| `standard` | −ln(1 − u) in `float`, with u rounded down so 1 − u is never 0 | Small values lose resolution (u → 0) and the tail stops at about 16.64 (u → 1). |
| `accurate` | d − ln t, where t is ū in `float` and d = (t − ū) / t is its rounding error ([technique 5](#5-correct-the-logarithm-for-the-rounding-of-its-argument)) | Full resolution at both ends. The tail reaches −ln 2<sup>−32</sup> ≈ 22.18. |

### Normal distribution by the inverse CDF

The inverse Φ⁻¹ of the normal distribution function turns one uniform sample into one normal variate. It has no
closed form, so `Normal` approximates it. It is the default of
[`NormalDistributionSampler`](#sampling-from-a-generator-of-pairs).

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

### Normal distribution by the polar method

The Marsaglia–Bray polar method takes a point p = (x, y) inside the unit disc and scales it to a
pair of independent standard normal variates. No angle is needed. The squared radius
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

For normal pairs straight from a generator of 32-bit pairs, see
[Sampling from a generator of pairs](#sampling-from-a-generator-of-pairs).

## Sampling from a generator of pairs

The headers in `include/mmj/numerics/sampling/` are a layer above the distribution classes. They
take a generator that returns pairs of `uint32_t`, such as a 2D low-discrepancy or blue-noise
sequence, and return a finished sample: normal variates or a direction. The distribution classes
stay as they are, and production code can keep calling them directly.

Every sampler has a static `sample(next)`, which draws from the generator `next`.
`NormalDistributionSampler` also has `sample<Size>(next)`, which returns a `std::array<float, Size>`, for code
that does not want its normal variates in pairs. It draws as many points as it needs and drops the spare variate if
`Size` is odd.

### Normal variates

`NormalDistributionSampler<Method, Real>` gives standard normal variates. The default suits any generator, so most code
needs no arguments:

```cpp
NormalVariates g = NormalDistributionSampler<>::sample(next);   // g.x, g.y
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

**For many pairs, use a batch.** `NormalDistributionSampler<...>::sample(out, next)` fills a span of
`NormalVariates`. It gives the same pairs as calling `sample(next)` once for each, from the same calls to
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

### The unit disc

The directions, and every normal method except `InverseCdf`, start from a point of the unit disc. Most code never sees
it. `disc.hpp` provides `DiscSampler`, with two ways to get there from a pair:

- **Rejection**, the default: `DiscSampler::sample(next)` flips the
  top bit of each sample to get a signed coordinate in [−1, 1), and draws pairs until
  x² + y² < 1. The test is an exact 64-bit integer compare, and a pair is accepted with
  probability π/4, so 1.27 pairs are drawn on average.
- **Concentric:** `DiscSampler::sample<DiscMethod::Concentric>(next)` uses Shirley and Chiu's concentric map, which
  squeezes the whole square into the disc, so each pair gives one point.

The result is a `DiscSampler::Point`, which holds x, y and r² = x² + y² exactly in integers. `transform(p)` of each sampler
maps a point that you already have. No angle is needed, so it evaluates no sine or cosine.

**With rejection, `next` must give a new pair on each call.** `sample` loops until a point is accepted, so a generator
that repeats a rejected pair never lets it return. OpenQMC's `drawSample` is an example: it is `const`,
so on one domain it always gives the same values. Move to a new domain on each call, or use a
method that calls `next` only once.

| Sampler | Header | Returns | Formula, with u = r² and ū = 1 − u | Uses |
|---|---|---|---|---|
| `NormalDistributionSampler`, the `Modified` methods | `normal_distribution.hpp` | `NormalVariates`, two standard normal variates | (x, y) · √(−2 ln ū / u) | `NormalPolarScaleModified::scale_from_complement(ū)`, with ū formed exactly in integers |
| `NormalDistributionSampler`, the `Classical` methods | `normal_distribution.hpp` | `NormalVariates`, two standard normal variates | (x, y) · √(−2 ln u / u), Marsaglia and Bray (1964) | `NormalPolarScaleClassical::scale(u)`, the formula as published |
| `CosineHemisphereSampler` | `directions.hpp` | `UnitVector`, a cosine-weighted direction, z ≥ 0 | (x, y, √ū), Malley's method | The integer complement, as in `CosineHemisphere::accurate` |
| `UniformHemisphereSampler` | `directions.hpp` | `UnitVector`, a uniform direction, z > 0 | (x√(2 − u), y√(2 − u), ū) | Exact integers for 2 − u and ū |
| `UniformSphereSampler` | `directions.hpp` | `UnitVector`, a uniform direction on the sphere | (2x√ū, 2y√ū, 1 − 2u), Marsaglia (1972) | Exact integers for ū and 1 − 2u |

### Example

```cpp
#include <mmj/numerics/sampling/normal_distribution.hpp>
#include <mmj/numerics/sampling/directions.hpp>

using namespace mmj::numerics::sampling;

// next() returns two uint32_t, for example the next point of a 2D low-discrepancy sequence
auto next = [&] { return sequence.next_pair(); };

using Sampler = NormalDistributionSampler<>; // or, for example, <NormalMethod::PolarModified, float>

NormalVariates g = Sampler::sample(next);                   // g.x, g.y
auto [n0, n1, n2] = Sampler::sample<3>(next);               // std::array<float, 3>
std::vector<NormalVariates> many(1000);
Sampler::sample(many, next);                                // 1000 pairs, faster than one at a time
UnitVector     c = CosineHemisphereSampler::sample(next);    // c.x, c.y, c.z
UnitVector     h = UniformHemisphereSampler::sample(next);
UnitVector     d = UniformSphereSampler::sample(next);

DiscSampler::Point p = DiscSampler::sample(next);            // or one disc point, mapped two ways
UnitVector         a = CosineHemisphereSampler::transform(p);
NormalVariates     b = NormalDistributionSampler<NormalMethod::PolarModified>::transform(p);
```

Generic code can take the sampler as a template parameter:

```cpp
template <class Sampler>
void fill(auto& next, auto& out) { for (auto& v : out) v = Sampler::sample(next); }

fill<NormalDistributionSampler<NormalMethod::PolarClassical>>(next, normals);
```

### Precision of the disc methods

- **Normal pairs use the full squared radius.** The formulas are in the distribution layer, as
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
- **Normal pairs without `double`.** `NormalDistributionSampler<Method, float>` uses only integers and `float`, for
  code that runs in `float` throughout. The result type, the range and the treatment of the centre
  are the same.
  - u and ū are each formed exactly in integers and rounded once to `float`, so both tails
    keep their precision.
  - *Classical* uses both. Near the rim, u in `float` is too coarse for ln u, so it computes
    ln u as ln t · [ū / (1 − t)], where t is u in `float`, limited to just below 1. With t = u the
    bracket is exactly 1. Otherwise it corrects ln t, because ln t / (1 − t) hardly changes near 1
    (Goldberg 1991, Theorem 4; see [further reading](#prior-art-and-what-is-new-here)).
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
  complement of [technique 1](#1-take-the-complement-in-integer-arithmetic) at full width. Near the
  poles and the rim, the small components keep their resolution.
- **The structure of the input is kept.** Rejection skips candidates but draws no extra random
  bits, and each output is a fixed function of the accepted pair.

The exponential needs only one input, so it has no disc form.

## Selecting a version by template argument

To use one version, call it by name, such as `NormalPolarScaleClassical::accurate(x)`. Code that runs over several
versions, such as a test or a benchmark, can select them with `distribution/accuracy.hpp` instead:

```cpp
#include <mmj/numerics/distribution/accuracy.hpp>

float y = evaluate<NormalPolarScaleClassical, Accuracy::Accurate>(x);  // NormalPolarScaleClassical::accurate(x)

static_assert(!HasAccuracy<NormalPolarScaleClassical, Accuracy::Improved>);  // not all classes have all versions

for_each_accuracy<UniformSphere>([&]<Accuracy A>(AccuracyConstant<A>) {
    run(to_string(A), evaluate<UniformSphere, A>);             // each version the class has
});
```

`Accuracy` is `Standard`, `Improved`, `Accurate` or `Reference`. It works with any class that has static
functions of those names, so your own classes can use it too. Asking for a version that a class does
not have is a compile error.

## How accuracy is measured

The accuracy tests in `tests/numerics/distribution/` evaluate each version for every one of the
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
`cmake/platforms.cmake`, and the test is `distribution.platform_accuracy`.

These are the mean and maximum ulp errors of the `accurate` versions, over every input (GCC 13.3, glibc 2.39):

| Class | Default | x86-64, `-ffast-math` | AVX2, `-ffast-math` | AVX-512, `-ffast-math` |
|---|---:|---:|---:|---:|
| `CosineHemisphere` | 0.13, 1 | 0.45, 4 | 0.44, 3 | 0.30, 2 |
| `UniformHemisphere` | 0.13, 1 | 0.13, 1 | 0.13, 1 | 0.32, 2 |
| `UniformHemisphereF` | 0.21, 1 | 0.51, 4 | 0.50, 4 | 0.36, 2 |
| `UniformHemisphereComplementF` | 0.21, 1 | 0.51, 4 | 0.50, 4 | 0.36, 2 |
| `UniformSphere` | 0.13, 1 | 0.13, 1 | 0.13, 1 | 0.32, 2 |
| `Exponential` | 0.22, 1 | 0.71, 4 | 0.71, 4 | 0.71, 4 |
| `Normal` | 0.01, 1 | 0.01, 1 | 0.01, 1 | 0.01, 1 |
| `NormalF` | 0.01, 1 | 0.01, 1 | 0.01, 1 | 0.01, 1 |
| `NormalPolarScaleClassical` | 0.29, 2 | 0.75, 7 | 0.74, 6 | 0.62, 6 |
| `NormalPolarScaleModified` | 0.23, 2 | 0.68, 5 | 0.67, 5 | 0.57, 4 |

- Without `-ffast-math`, the `accurate` versions give the same errors on all three instruction sets.
- With it, they still have no large errors anywhere in the range. The large errors of the `standard` versions come
  from the formula, so they stay.
- `Normal::accurate` and `NormalF::accurate` give the same errors on every platform, because they work in `double` and
  round once at the end. A plain loop over them is about as fast with `-ffast-math` as without: 4.3 ns against 4.8 ns for `Normal` on x86-64. For many values at once,
  `NormalDistributionSampler` has a batch form that is written to vectorise.
- `UniformHemisphereComplementF::accurate` is not finite with `-ffast-math` on x86-64 and AVX2 for the 4,194,303
  smallest subnormal inputs, below about 6 × 10⁻³⁹. There the compiler computes √x from an estimate of 1/√x, which
  overflows. Integers scaled to [0, 1] never give inputs that small, so the results do not include them.
- The errors depend on the compiler and its maths library, so measure them for yours.
- When GCC links a program with `-ffast-math`, the program may also treat subnormal numbers as zero. The figures do
  not include that, because the flag was given only to the compiler.

The [results page](index.html#distributions) has every version, with the timings, for GCC and for Clang.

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
  uses `double`; `Normal::improved` does not. `NormalF::accurate` uses `double` too, and `NormalF::standard` does not. Some baselines
  compute part of the formula in `double`: `standard` in the polar normal classes, and
  `UniformHemisphere::improved`. On hardware where `double` is slow or unavailable, such as most
  GPUs, timing and accuracy will differ from the figures here.
- Without AVX-512, `UniformHemisphere::accurate` and `UniformSphere::accurate` are not vectorised,
  because they convert a 62- or 63-bit integer. They take about as long there as `reference`, which is.
- The `improved` versions of `CosineHemisphere` and `UniformHemisphere` use the bitwise
  complement `~x`, so they are one input step away from the reference. They are valid samplers,
  but part of their reported error comes from that offset.

## Prior art, and what is new here

**The modified polar mapping.** The standard Marsaglia–Bray method is correct for independent random
samples, but its radial mapping can badly distort the local structure of low-discrepancy or blue-noise
input. The modified method uses the complementary radial mapping, which preserves that structure much
better around the origin, where the normal distribution is densest. It is `NormalPolarScaleModified` and
`NormalMethod::PolarModified`, with radius √(−2 ln ū) instead of √(−2 ln u). See
[the polar method](#normal-distribution-by-the-polar-method) for the comparison, and the notebook
[Marsaglia Polar Method for Structured Random Sequences](https://observablehq.com/@workspace-zero/marsaglia-modified)
for background and illustrations.

We do not know of
a prior reference for this mapping, though one may exist. Replacing u by 1 − u inside the logarithm
is a common step in Box–Muller code, and is not new in itself. What we have not found elsewhere is its
use in the polar method, where the direction comes from the same disc point, to keep the structure of
the input.

**High precision in both tails.** The other functions, and the modified mapping itself, use known
techniques so that neither end of the input range loses precision. Which one depends on the function:

| Technique | Used by |
|---|---|
| [Logarithm corrected for rounding](#5-correct-the-logarithm-for-the-rounding-of-its-argument) | `accurate` in `Exponential`, `NormalPolarScaleClassical` and `NormalPolarScaleModified`, and `NormalDistributionSampler`, except the classical mapping in `double` |
| [Split at ½](#4-the-split-representation-with-log1p), with `log` on one side and `log1p` on the other | None now. Kept as a commented alternative in `Exponential::accurate` and `NormalPolarScaleClassical::scale` |
| Split at ½, without a logarithm | `UniformSphere::improved` |
| [Exact integer complement](#1-take-the-complement-in-integer-arithmetic) | `accurate` in `CosineHemisphere`, `Exponential`, `NormalPolarScaleClassical` and `NormalPolarScaleModified`, the direction samplers, and `NormalDistributionSampler`, except the classical mapping in `double`, which needs only u |
| [Exact 64-bit integer polynomial](#2-compute-polynomials-exactly-in-64-bit-integers) | `UniformHemisphere::accurate` and `UniformSphere::accurate` |
| [Factored difference of squares](#3-factor-out-the-cancellation) | `accurate` in `UniformHemisphereF` and `UniformHemisphereComplementF` |

Splitting one sample at ½ is not new: see the related work below. In this library the split is formed
in fixed point, before anything is rounded to `float`, and the half is given by the sample's own top
bit. So no extra random bit is needed and stratification is kept.

**Related work.**

- *Splitting at the median.* Keith Pedersen's paper *Reconditioning your quantile function*
  ([arXiv:1704.07949](https://arxiv.org/abs/1704.07949), 2017–18) analyses, using the condition
  number, how inverse-transform sampling loses precision in the tails. It proposes a *quantile
  flip-flop*: split the distribution at the median, then sample the small-value half with
  −log1p(−u) and the large-value half with −ln u, for u in (0, ½]. His
  [pqRand](https://github.com/keith-pedersen/pqRand) library applies the same idea to the polar
  normal method. The condition-number analysis in this document follows Pedersen. Pedersen chooses
  the half with a separate random bit and draws a fresh uniform value, which breaks the
  stratification of the input. Of the work listed here, it is the closest to this library.
- *Splitting one sample for the normal quantile.* Two sources take the half from the sample itself, as
  this library does, but to invert the normal distribution function for a single variate:
  - D. B. Thomas, W. Luk, P. H. W. Leong and J. D. Villasenor,
    [*Gaussian Random Number Generators*](https://cel.eng.sydney.edu.au/wp-content/uploads/2019/01/grng_acmcs07.pdf),
    ACM Computing Surveys 39(4), 2007. The overlap is Section 3.2 and Algorithm 14, on inversion, which
    test one uniform against ½ for the sign and rescale it. The polar method in the same survey is the
    textbook one, with no special treatment of the tails.
  - NVIDIA's CUDA sample
    [`quasirandomGenerator`](https://turing.une.edu.au/~cosc330/lectures/cuda_samples_old/samples/4_Finance/quasirandomGenerator/quasirandomGenerator_gold.cpp)
    folds a 32-bit integer at its midpoint before converting it to floating point. Only that step
    overlaps. What follows is Moro's polynomial approximation of the normal quantile.
- *Using both tails of a distribution.* F. A. Saad and W. Lee,
  [*Random Variate Generation with Formal Guarantees*](https://arxiv.org/abs/2507.13494), PLDI 2025,
  represent a distribution by its CDF below the median and its survival function above it, because
  floats are finer near 0 than near 1. Their generators sample exactly from that representation, rather
  than mapping one given sample.
- *Passing the complement separately.* M. J. Wichura,
  [*Algorithm AS 241*](https://csg.sph.umich.edu/abecasis/gas_power_calculator/algorithm-as-241-the-percentage-points-of-the-normal-distribution.pdf),
  Applied Statistics 37(3), 1988, warns against forming 1 − p for p close to 1 and advises computing the
  complement directly. M. B. Giles,
  [*Approximation of the inverse Poisson cumulative distribution function*](https://people.maths.ox.ac.uk/gilesm/codes/poissinv/paper.pdf),
  ACM Transactions on Mathematical Software, passes u and 1 − u together, like
  `NormalPolarScaleClassical::scale(u, u_bar)`.
- *A centred uniform.* Juan Lucas Rey's draft C++ proposal `std::generate_canonical_centered`
  ([draft, July 2025](https://lists.isocpp.org/std-proposals/att-16111/generate_canonical_centered.pdf);
  [discussion, December 2025](https://lists.isocpp.org/std-proposals/2025/12/16141.php)) generates a
  floating-point uniform value centred on zero, with the sign drawn separately. It then samples
  the exponential as −ln(1 − u) for positive u and −ln(−u) for negative u. On the positive side,
  1 − u is rounded to a float spacing of 2<sup>−24</sup> before the logarithm. Against a 32-bit
  input, that discards about 8 bits of resolution in the small-value half, which `log1p(−u)` would have kept.

**Also in this library.**

- The exact 64-bit integer forms of 1 − u² and 1 − (1 − 2u)² for the hemisphere and sphere.
- Each version is checked against a reference for all 2<sup>32</sup> inputs, with output entropy
  as a measure of resolution.

**Further reading.**

- G. Marsaglia and T. A. Bray, *A convenient method for generating normal variables*, SIAM Review
  6(3), 1964.
- G. Ökten and A. Göncü, *Generating low-discrepancy sequences from the normal distribution:
  Box–Muller or inverse transform?*, Mathematical and Computer Modelling 53(5–6), 2011.
- M. Mächler, [*Accurately Computing log(1 − exp(−|a|))*](https://search.r-project.org/CRAN/packages/Rmpfr/vignettes/log1mexp-note.pdf),
  2012, on choosing between two formulas for a logarithm at a cutoff, with measured errors.
- N. J. Higham, [*What Is a Condition Number?*](https://nhigham.com/2020/03/19/what-is-a-condition-number/),
  2020, for the formula used here. It credits the general theory to J. R. Rice, *A theory of
  condition*, SIAM Journal on Numerical Analysis 3(2), 1966.
- M. Pharr, [*Sampling in Floating Point*](https://pharr.org/matt/blog/2022/03/05/sampling-fp-unit-interval),
  2022, on rounding when converting integers to floats in [0, 1).
- F. Goualard, [*Drawing random floating-point numbers from an interval*](https://hal.archives-ouvertes.fr/hal-03282794v3),
  ACM Transactions on Modeling and Computer Simulation, 2022.
- P. Shirley et al., *Sampling Transformations Zoo*, Ray Tracing Gems, chapter 16, 2019, for the
  textbook forms of these transforms.
- D. Goldberg, [*What Every Computer Scientist Should Know About Floating-Point Arithmetic*](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html),
  ACM Computing Surveys 23(1), 1991. Theorem 4 is the way to compute ln(1 + x) from a plain `log`
  that `NormalPolarScaleClassical::scale` uses in `float`. N. J. Higham
  [credits it to William Kahan](https://www.johndcook.com/blog/2012/07/25/trick-for-computing-log1x/).
- Sun Microsystems, [*fdlibm*, `s_log1p.c`](https://www.netlib.org/fdlibm/s_log1p.c), 1993. The comment at the top
  describes the correction term c/u that `Exponential::accurate` uses in the form d. The same code is in
  [musl](https://git.musl-libc.org/cgit/musl/plain/src/math/log1p.c?id=54941ed).
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd edition, SIAM, 2002, on
  condition numbers.

---

Copyright © 2025–2027 Matthew Jones
