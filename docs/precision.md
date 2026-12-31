# Keeping precision

[Numerics home](https://mr-matthew-jones.github.io/numerics/) · [Transforms](transforms.md)

This page explains where the textbook formulas lose precision, and the five techniques that keep it.
Symbols such as u and ū are explained under [Terms](transforms.md#terms).

## Contents

- [Why precision is lost: subtracting from one](#why-precision-is-lost-subtracting-from-one)
- [How the accurate versions keep precision](#how-the-accurate-versions-keep-precision)
  - [1. Take the complement in integer arithmetic](#1-take-the-complement-in-integer-arithmetic)
  - [2. Compute polynomials exactly in 64-bit integers](#2-compute-polynomials-exactly-in-64-bit-integers)
  - [3. Factor out the cancellation](#3-factor-out-the-cancellation)
  - [4. The split representation, with log1p](#4-the-split-representation-with-log1p)
  - [5. Correct the logarithm for the rounding of its argument](#5-correct-the-logarithm-for-the-rounding-of-its-argument)

## Why precision is lost: subtracting from one

Most of the textbook formulas contain 1 − u, or a related quantity such as 1 − u² or 1 − z². That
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
separately: see [Platforms and `-ffast-math`](accuracy.md#platforms-and--ffast-math). The code is in `transform/detail/conversion.hpp`.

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
the split representation s in [0, ½) \| [−½, 0), where the bar marks the cut at u = ½:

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
  [further reading](prior-art.md#further-reading). The comment on `NormalPolarScaleClassical::scale(u, u_bar)`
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
[further reading](prior-art.md#further-reading).

---

Previous: [Distributions and direction](quantiles.md) · Next: [The transforms one by one](transform-classes.md)

Copyright © 2025–2027 Matthew Jones
