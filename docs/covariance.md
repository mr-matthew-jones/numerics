# Covariance and the related matrices

[Numerics home](https://mr-matthew-jones.github.io/numerics/) · [Sampling](sampling.md)

`NormalSampler2D` and `NormalSampler3D` can stretch, shear and rotate the round standard normal distribution into any
ellipse or ellipsoid. This page explains the matrices that describe the result, and which one to pass.

## Contents

- [The types](#the-types)
- [Variance and standard deviation, as matrices](#variance-and-standard-deviation-as-matrices)
- [An example](#an-example)
- [Coming from inertia tensors](#coming-from-inertia-tensors)
- [Which one to use](#which-one-to-use)
- [Easy mistakes](#easy-mistakes)

## The types

| What | Shape | Meaning | Type |
|---|---|---|---|
| Standard deviation σ | One number | The same spread in every direction | `float` |
| Covariance Σ | Symmetric | The variance along each axis, and how the axes vary together | `Covariance2D`, `Covariance3D` |
| Cholesky factor L | Lower-triangular | A square root of the covariance: Σ = L · Lᵀ | `CholeskyFactor2D`, `CholeskyFactor3D` |
| Linear transform A | Any matrix | Where the axes of the standard distribution go. Any square root of the covariance: Σ = A · Aᵀ | `LinearTransform2D`, `LinearTransform3D` |

## Variance and standard deviation, as matrices

| | One dimension | 2D or 3D |
|---|---|---|
| Spread, squared | Variance σ² | Covariance Σ |
| Spread | Standard deviation σ | L, or any A with A · Aᵀ = Σ |
| A sample, from the standard variate or point z | mean + σ · z | mean + L · z |

Σ has squared units, so it cannot be applied to a point. The sampler works out L from Σ once, in its constructor, and
applies L to each point. It does the same with a general A, and `cholesky_factor()` returns L.

A covariance has many square roots, and L is the triangular one. If Q is a rotation or a reflection, A · Q has the same covariance as
A, because the standard distribution is round. So A and L give the same distribution, but not the same points from the same random numbers.

**The sampler always uses L, even when you give it A.** The points have the distribution of mean + A · z, but a given z does not land where A
would send it. If that matters, as when each input dimension should follow one column of A, draw z with `canonical(next)` and apply A yourself.

## An example

```
Σ = | 4   2 |      L = | 2  0 |      x = 2 z₁
    | 2  10 |          | 1  3 |      y = 1 z₁ + 3 z₂
```

z₁ and z₂ are independent, with variance 1. So the variance of x is 2² = 4, that of y is 1² + 3² = 10, and their covariance is 2 · 1 = 2, as
in Σ. In code, these two samplers are the same:

```cpp
NormalSampler2D<> a{NormalVariates{0.0f, 0.0f}, Covariance2D{.xx = 4.0f, .xy = 2.0f, .yy = 10.0f}};
NormalSampler2D<> b{NormalVariates{0.0f, 0.0f}, CholeskyFactor2D{.xx = 2.0f, .yx = 1.0f, .yy = 3.0f}};
```

## Coming from inertia tensors

Covariance is the second moment of probability about the mean, as inertia is built from the second moments of mass about the centre.

- **Principal axes** are the same for both. The principal values of Σ are the squares of the spreads along them.
- **The diagonal** of Σ is the variance *along* each axis, but a moment of inertia is *about* an axis. A long thin rod has a large
  variance along its length, and a small moment of inertia about it.
- **Off the diagonal,** a positive covariance means that the two coordinates rise together. The element of the inertia tensor has the opposite sign.
- **To convert,** for unit mass in 3D: I = trace(Σ) · 1 − Σ, and Σ = ½ trace(I) · 1 − I, where 1 is the identity.

## Which one to use

| You have | Pass |
|---|---|
| The same spread in every direction | The standard deviation |
| Measured or fitted data | The covariance |
| A triangular factor already | The Cholesky factor |
| A rotation R and a scale for each axis, as for a Gaussian splat | The linear transform A = R · S: the columns of R, each times its scale |
| Any other matrix that maps the standard distribution to yours | The linear transform |

For the rotation and scales, build A from its columns. Each one is a principal axis, with the standard deviation along it as its length:

```cpp
// r0, r1 and r2 are the columns of the rotation, and s0, s1 and s2 the scales.
const auto a = LinearTransform3D::from_columns({s0 * r0.x, s0 * r0.y, s0 * r0.z},
                                               {s1 * r1.x, s1 * r1.y, s1 * r1.z},
                                               {s2 * r2.x, s2 * r2.y, s2 * r2.z});
NormalSampler3D<> splat{mean, a};
```

The covariance R · S² · Rᵀ gives the same distribution. A is simpler to build, and loses less precision, because nothing is squared.

## Easy mistakes

- **The diagonal of Σ holds variances,** not standard deviations. For a standard deviation of 2, write 4.
- **The diagonal of L does not hold the standard deviations** either, unless L is diagonal. They are the lengths of its rows. Above, that of y is √(1² + 3²) = √10. The 3 is the
  spread that is left in y once x is known.
- **Give each covariance once, and do not double it.** `xy` is the element of the matrix. The b of an ellipse ax² + bxy + cy² is twice its element,
  and that ellipse describes the inverse of Σ, not Σ.
- **The two 3D types list their elements in different orders,** so name the fields instead of copying six numbers across:

  | Type | Order |
  |---|---|
  | `Covariance3D` | xx, xy, xz, **yy**, yz, zz |
  | `CholeskyFactor3D` | xx, yx, **yy**, zx, zy, zz |

- **`LinearTransform` is stored by rows,** and `from_columns` takes columns. Mixing them up gives Aᵀ, which has a different covariance in general.
- **An element of a covariance or a Cholesky factor that you leave out is that of the identity:** 1 on the diagonal and 0 elsewhere.

The sampling guide has the cost, singular matrices and structured points, [with a covariance](sampling.md#with-a-covariance) and
[from any matrix](sampling.md#from-any-matrix).

---

Previous: [Sampling from a random number generator](sampling.md) · Next: [Accuracy](accuracy.md)

Copyright © 2025–2027 Matthew Jones
