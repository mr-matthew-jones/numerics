# Prior art, and what is new here

[Numerics home](https://mr-matthew-jones.github.io/numerics/) · [Transforms](transforms.md)

This page says which ideas in the transforms are new, as far as we know, and which come from published work.
Symbols such as u and ū are explained under [Terms](transforms.md#terms).

## Contents

- [The modified polar mapping](#the-modified-polar-mapping)
- [High precision in both tails](#high-precision-in-both-tails)
- [Related work](#related-work)
- [Also in this library](#also-in-this-library)
- [Further reading](#further-reading)

## The modified polar mapping

The standard Marsaglia–Bray method is correct for independent random
samples, but its radial mapping can badly distort the local structure of low-discrepancy or blue-noise
input. The modified method uses the complementary radial mapping, which preserves that structure much
better around the origin, where the normal distribution is densest. It is `NormalPolarScaleModified` and
`NormalMethod::PolarModified`, with radius √(−2 ln ū) instead of √(−2 ln u). See
[the polar method](transform-classes.md#normal-distribution-by-the-polar-method) for the comparison, and the notebook
[Marsaglia Polar Method for Structured Random Sequences](https://observablehq.com/@workspace-zero/marsaglia-modified)
for background and illustrations.

We do not know of
a prior reference for this mapping, though one may exist. Replacing u by 1 − u inside the logarithm
is a common step in Box–Muller code, and is not new in itself. What we have not found elsewhere is its
use in the polar method, where the direction comes from the same disc point, to keep the structure of
the input.

## High precision in both tails

The other functions, and the modified mapping itself, use known
techniques so that neither end of the input range loses precision. Which one depends on the function:

| Technique | Used by |
|---|---|
| [Logarithm corrected for rounding](precision.md#5-correct-the-logarithm-for-the-rounding-of-its-argument) | `accurate` in `Exponential`, `NormalPolarScaleClassical` and `NormalPolarScaleModified`, and `NormalPairSampler`, except the classical mapping in `double` |
| [Split at ½](precision.md#4-the-split-representation-with-log1p), with `log` on one side and `log1p` on the other | None now. Kept as a commented alternative in `Exponential::accurate` and `NormalPolarScaleClassical::scale` |
| Split at ½, without a logarithm | `UniformSphere::improved` |
| [Exact integer complement](precision.md#1-take-the-complement-in-integer-arithmetic) | `accurate` in `CosineHemisphere`, `Exponential`, `NormalPolarScaleClassical` and `NormalPolarScaleModified`, the direction samplers, and `NormalPairSampler`, except the classical mapping in `double`, which needs only u |
| [Exact 64-bit integer polynomial](precision.md#2-compute-polynomials-exactly-in-64-bit-integers) | `UniformHemisphere::accurate` and `UniformSphere::accurate` |
| [Factored difference of squares](precision.md#3-factor-out-the-cancellation) | `accurate` in `UniformHemisphereF` and `UniformHemisphereComplementF` |

Splitting one sample at ½ is not new: see [Related work](#related-work). In this library the split is formed
in fixed point, before anything is rounded to `float`, and the half is given by the sample's own top
bit. So no extra random bit is needed and stratification is kept.

## Related work

- *Splitting at the median.* Keith Pedersen's paper *Reconditioning your quantile function*
  ([arXiv:1704.07949](https://arxiv.org/abs/1704.07949), 2017–18) analyses, using the condition
  number, how inverse-transform sampling loses precision in the tails. It proposes a *quantile
  flip-flop*: split the distribution at the median, then sample the small-value half with
  −log1p(−u) and the large-value half with −ln u, for u in (0, ½]. His
  [pqRand](https://github.com/keith-pedersen/pqRand) library applies the same idea to the polar
  normal method. The condition-number analysis in this guide follows Pedersen. Pedersen chooses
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
  [*Algorithm AS 241*](https://csg.sph.umich.edu/abecasis/gas_power_calculator/algorithm-as-241-the-percentage-points-of-the-normal-transform.pdf),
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

## Also in this library

- The exact 64-bit integer forms of 1 − u² and 1 − (1 − 2u)² for the hemisphere and sphere.
- Each version is checked against a reference for all 2<sup>32</sup> inputs, with output entropy
  as a measure of resolution.

## Further reading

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

Previous: [Accuracy](accuracy.md)

Copyright © 2025–2027 Matthew Jones
