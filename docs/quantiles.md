# Distributions and direction

[Numerics home](https://mr-matthew-jones.github.io/numerics/) · [Transforms](transforms.md)

This page gives the distribution behind each transform, and says which way each one runs:
whether the output rises or falls with the input, and which end of the range it reaches.
Symbols such as u and ū are explained under [Terms](transforms.md#terms).

## Contents

- [Density, distribution and quantile functions](#density-distribution-and-quantile-functions)
- [Forward and reversed quantiles](#forward-and-reversed-quantiles)
  - [Direction](#direction)
  - [Endpoint convention](#endpoint-convention)
  - [Overview of the classes](#overview-of-the-classes)

## Density, distribution and quantile functions

Each transform samples a distribution by inversion. These are the standard functions for each
one, with the usual symbols: f is the probability density function (pdf), F the cumulative
distribution function (CDF), and Q = F⁻¹ the quantile function (inverse CDF). With u
uniform in [0, 1), Q(u) has the distribution F.

| Distribution | pdf f | CDF F | Inverse CDF Q(u) |
|---|---|---|---|
| Exponential, x ≥ 0 | e⁻ˣ | 1 − e⁻ˣ | −ln(1 − u) |
| Gumbel | exp(−x − e⁻ˣ) | exp(−e⁻ˣ) | −ln(−ln u) |
| Cosine hemisphere, z = cos θ in [0, 1] | 2z | z² | √u |
| Uniform hemisphere, r = sin θ in [0, 1) | r / √(1 − r²) | 1 − √(1 − r²) | √(u(2 − u)) |
| Uniform sphere, z = cos θ in [−1, 1] | ½ | (1 + z) / 2 | 2u − 1 |
| Normal polar, radius r ≥ 0 (Rayleigh) | r e^(−r²/2) | 1 − e^(−r²/2) | √(−2 ln(1 − u)) |

The table writes Q in terms of u, as usual. Since ū = 1 − u, the forms with 1 − u can equally be
written with ū, for example Q(u) = −ln ū for the exponential.

The normal distribution's own F and Q have no closed form in elementary functions, and nor do those of the lognormal,
Φ(ln x) and exp(Φ⁻¹(u)). The polar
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

What each class returns is in the [Quick reference](transforms.md#quick-reference).

| Class | Direction | x = 0 | x = 2³² − 1 | Why this direction |
|---|---|---|---|---|
| `Exponential` | Forward | 0 | ≈ 22.18 | Finite at x = 0, and keeps the order of the input |
| `CosineHemisphere` | Reversed | 1, the pole | 2⁻¹⁶ | Malley's method: z partners the disc radius √u from the same input |
| `UniformHemisphere` | Reversed | 1, the rim | 2⁻¹⁵·⁵ | Partners z = u, which is uniform (Archimedes' theorem) |
| `UniformHemisphereF` | Reversed | – | – | Same geometry, for a `float` input |
| `UniformHemisphereComplementF` | Forward | – | – | Precision: the caller supplies 1 − z, so the class never forms a complement |
| `UniformSphere` | Neither: rises, then falls | 0, the pole z = 1 | 2⁻¹⁵ | z = 1 − 2u, and sin θ is symmetric about the equator |
| `Normal` | Forward | ≈ −6.34 | ≈ 6.34 | Keeps the order of the input, and finite and symmetric at both ends |
| `Gumbel` | Forward | ≈ −3.13 | ≈ 22.87 | Keeps the order of the input, and finite at both ends |
| `Lognormal` | Forward | ≈ 0.00177 | ≈ 566 | Keeps the order of the input, and finite and above 0 at both ends |
| `NormalF` | Forward | – | – | Same function, for a `float` input. −∞ at u = 0 and +∞ at u = 1 |
| `NormalPolarScaleClassical` | Reversed, Q(ū) / √u | ∞ | √2 · 2⁻¹⁶ | The radius scale factor of the Marsaglia polar method, as published |
| `NormalPolarScaleModified` | Forward, Q(u) / √u | √2, the limit | ≈ 6.66 | Keeps the disc centre at the mode (see [the polar method](transform-classes.md#normal-distribution-by-the-polar-method)) |

The x = 0 and x = 2³² − 1 columns are the measured `accurate` outputs. The `float` classes have no
x.

Only `UniformHemisphereComplementF` chose its direction for precision. Elsewhere precision
does not depend on the direction. It comes from obtaining ū, or the product that contains it, exactly, and from
correcting the logarithm for rounding where there is one: see [Keeping precision](precision.md).

---

Previous: [Transforms](transforms.md) · Next: [Keeping precision](precision.md)

Copyright © 2025–2027 Matthew Jones
