# How fast normal sampling converges

[Numerics home](https://mr-matthew-jones.github.io/numerics/)

A renderer or a simulation often averages a function over normally distributed samples. This page compares
the methods of `NormalSampler2D` for that: how much error is left after a given number of
samples, and after a given time.

## Which method to use

- **Structured points**, such as a Sobol, lattice, PMJ or blue noise sequence: use the default,
  `NormalMethod::InverseCDF`. On signals that favour no method it has the least error on average for the same time.
- **Independent random numbers:** every method has the same error, so use the fastest one for your machine.
  Drawn one at a time with a fast generator, that is `NormalMethod::PolarModified` or `PolarClassical`. In
  batches with `-ffast-math` and at least AVX2, it is `NormalMethod::ConcentricModified`.
- **If you want the disc**, for example to share points with a direction sampler: use
  `NormalMethod::ConcentricModified` with structured points. Avoid the `Polar` methods there, because rejection
  loses much of the benefit of the structure.

"Less error" is how many times smaller the error is than with independent random points, as the geometric mean over
the nine signals that favour no method, with OpenQMC's Sobol sequence. The third column gives each method the same time instead of the same number of pairs.

<!-- generated: summary -->

| Method | Less error, 1,024 pairs | Less error, 20 µs | Time per pair, Sobol | Time per pair, fast random generator |
|---|---:|---:|---:|---:|
| Inverse CDF | 16.7× | 14.0× | 27 ns | 11 ns |
| Concentric, modified | 14.6× | 10.5× | 32 ns | 15 ns |
| Concentric, classical | 8.1× | 5.9× | 33 ns | 15 ns |
| Rejection, modified | 3.7× | 3.4× | 27 ns | 10 ns |
| Rejection, classical | 4.8× | 4.2× | 28 ns | 11 ns |
| Box–Muller | 16.4× | 12.8× | 29 ns | 16 ns |

<!-- end -->

Box–Muller is in the comparison for reference, and is not in the library. It does about as well as the inverse CDF.

## Error against samples

These signals favour no method. The points are OpenQMC's Sobol sequence.

![RMS error against the number of pairs, for six signals](images/convergence-pairs.svg)

This is how many times smaller the error is than with independent random points, at 1,024 pairs. Higher is better. The best
in each row is bold, with any that are within two standard errors of it.

<!-- generated: neither -->

| Signal | Inverse CDF | Concentric, modified | Concentric, classical | Rejection, modified | Rejection, classical | Box–Muller |
|---|---:|---:|---:|---:|---:|---:|
| Rotated gradient: t | **79.0×** | 47.2× | 14.9× | 3.7× | 10.5× | 52.3× |
| Rotated wide stripes: cos t | **32.6×** | 27.1× | 10.5× | 3.1× | 5.9× | **33.6×** |
| Rotated stripes: cos 2t | **16.5×** | **16.9×** | 8.8× | 5.2× | 4.8× | **17.4×** |
| Rotated fine stripes: cos 8t | **4.0×** | **3.8×** | 3.2× | 2.7× | 2.4× | **3.9×** |
| Rotated crease: \|t\| | 35.4× | 29.1× | 9.2× | 3.2× | 4.9× | **42.8×** |
| Rotated edge: 1 if t > 0.3, else 0 | 6.4× | **6.9×** | 5.8× | 4.8× | 4.0× | **6.8×** |
| Rotated tail event: 1 if t > 3, else 0 | **1.8×** | **1.7×** | 1.5× | 1.1× | 1.4× | 1.7× |
| Off-centre spot: exp(−2 d²), d from a point 1σ away | **57.5×** | 43.3× | 40.4× | 9.6× | 9.9× | **57.7×** |
| Zone plate: ½ + ½ cos(π d² / 128), d in pixels, σ = ½ pixel | **24.6×** | **23.7×** | 11.4× | 4.8× | 6.7× | **26.0×** |

<!-- end -->

In the formulas, t is the distance along an axis whose angle is different in each of the 1,024 randomisations.

- **Rejection costs the most.** It cuts through the outermost strip of points in the disc, so the number of
  points there is no longer even. The modified mapping sends that strip to the tail, and the classical one
  sends it to the mode. So with rejection, the modified mapping is the worse one for a signal that grows in the
  tail, and the better one for a spot at the mode.
- **The classical mapping costs less, but costs something nearly everywhere.** It turns the disc inside out, so
  neighbouring points near the mode are no longer neighbours.
- **The three best methods are close.** They differ by less than the choice of signal does.
- **Edges and rare events gain the least**, with every method. That is a limit of low-discrepancy points.

## Error against time

The same signals, with each error at the time it takes. The time includes drawing the Sobol points.

![RMS error against time, for six signals](images/convergence-time.svg)

Rejection draws 1.27 points for each one it keeps. That costs little with a fast random generator, and more
with a slower one such as Sobol.

## Other sequences

The same measurements on each of OpenQMC's sequences. A lattice is built quite differently from Sobol points. PMJ
means progressive multi-jittered. Each line is the geometric mean over the nine signals that favour no method.

![Mean RMS error against the number of pairs, for six sequences](images/convergence-sequences.svg)

This is how many times smaller the error is than with independent random points, at 1,024 pairs.

<!-- generated: sequences -->

| Sequence | Inverse CDF | Concentric, modified | Concentric, classical | Rejection, modified | Rejection, classical | Box–Muller |
|---|---:|---:|---:|---:|---:|---:|
| Sobol | 16.7× | 14.6× | 8.1× | 3.7× | 4.8× | 16.4× |
| Lattice | 15.0× | 10.1× | 6.1× | 3.3× | 4.3× | 15.4× |
| PMJ | 16.5× | 14.7× | 8.4× | 3.7× | 4.9× | 16.9× |
| Sobol, blue noise | 16.9× | 14.7× | 8.3× | 3.6× | 4.8× | 16.5× |
| Lattice, blue noise | 15.0× | 10.1× | 6.1× | 3.4× | 4.4× | 15.5× |
| PMJ, blue noise | 16.6× | 14.6× | 8.3× | 3.6× | 4.9× | 16.7× |

<!-- end -->

This counts the signals on which one method beats the other, by more than two standard errors, at 1,024 pairs. The
first two columns are over all 16 signals, and the last is over the nine that favour no method.

<!-- generated: comparison -->

| Sequence | Concentric: modified / tie / classical | Rejection: modified / tie / classical | Inverse CDF / tie / concentric, modified |
|---|---:|---:|---:|
| Sobol | 15 / 1 / 0 | 7 / 1 / 8 | 4 / 4 / 1 |
| Lattice | 13 / 2 / 1 | 7 / 0 / 9 | 2 / 5 / 2 |
| PMJ | 15 / 1 / 0 | 4 / 4 / 8 | 5 / 4 / 0 |
| Sobol, blue noise | 14 / 2 / 0 | 7 / 0 / 9 | 4 / 5 / 0 |
| Lattice, blue noise | 14 / 1 / 1 | 7 / 0 / 9 | 3 / 4 / 2 |
| PMJ, blue noise | 15 / 1 / 0 | 4 / 4 / 8 | 4 / 5 / 0 |

<!-- end -->

- **The order of the methods hardly depends on the sequence.** With the concentric map, the modified mapping beats the classical
  one on nearly every signal, on every sequence. With rejection it does not.
- **The inverse CDF has the least error of the library's methods on every sequence.** Its lead over the modified concentric method is
  small on Sobol and PMJ points, and larger on a lattice, which the concentric map bends.
- **The blue noise versions have the same error in each pixel** as the plain ones. They arrange it between pixels instead.

## Blue noise between pixels

OpenQMC's blue noise makes neighbouring pixels err in opposite directions, so that a blur removes more of the error. This is
an image with the same signal in every pixel, at 16 pairs per pixel, after a Gaussian blur of 2 pixels. The figures are how
many times less error is left than with independent random points.

<!-- generated: blurred -->

| Sequence | Inverse CDF | Concentric, modified | Concentric, classical | Rejection, modified | Rejection, classical | Box–Muller |
|---|---:|---:|---:|---:|---:|---:|
| Sobol | 2.5× | 2.4× | 1.9× | 1.5× | 1.5× | 2.3× |
| Lattice | 2.4× | 2.2× | 2.4× | 1.6× | 1.6× | 2.4× |
| PMJ | 2.7× | 2.5× | 2.1× | 1.5× | 1.6× | 2.3× |
| Sobol, blue noise | 3.1× | 3.0× | 2.5× | 1.7× | 1.8× | 2.8× |
| Lattice, blue noise | 4.7× | 4.5× | 4.6× | 2.0× | 2.2× | 4.6× |
| PMJ, blue noise | 3.4× | 3.3× | 2.9× | 1.8× | 1.9× | 3.3× |

<!-- end -->

Every method gains from the blue noise, and the `Polar` ones gain the least.

## Signals that favour one method

The inverse CDF treats x and y separately, so it is at its best for a signal along an axis. Box–Muller treats the
radius and the angle separately, so it is at its best for a signal centred on the mode. A comparison that used only
these would be misleading, so they are shown apart.

![RMS error for signals along an axis or centred on the mode](images/convergence-favouring.svg)

<!-- generated: favouring -->

| Signal | Inverse CDF | Concentric, modified | Concentric, classical | Rejection, modified | Rejection, classical | Box–Muller |
|---|---:|---:|---:|---:|---:|---:|
| Horizontal gradient: x | **79.9×** | 49.1× | 15.6× | 3.7× | 11.2× | 49.2× |
| Horizontal parabola: x² | **16.0×** | 13.7× | 5.0× | 2.3× | 4.4× | 14.1× |
| Vertical stripes: cos 2x | **41.7×** | 16.8× | 7.4× | 5.2× | 4.6× | 17.0× |
| Vertical edge: 1 if x > 0.3, else 0 | **33.5×** | 8.8× | 6.1× | 5.4× | 4.1× | 6.8× |
| Centred spot: exp(−2 r²) | 90.2× | 44.0× | 29.9× | 8.5× | 2.7× | **628×** |
| Centred disc: 1 if r < 1, else 0 | 5.6× | 13.5× | 11.2× | 4.1× | 3.3× | **55.4×** |
| Radial bowl: r⁴ | 5.0× | 4.6× | 4.5× | 1.4× | 3.9× | **8.4×** |

<!-- end -->

## Rate of convergence

The slope of the error against the number of pairs, on log scales, from 64 to 16,384 pairs. At −0.5, four times the pairs
halve the error. At −1, twice the pairs do. So a steeper slope means that the lead grows with more samples.

<!-- generated: slope -->

| Signal | Inverse CDF | Concentric, modified | Concentric, classical | Rejection, modified | Rejection, classical | Box–Muller | Independent random points |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rotated gradient | −1.08 | −1.05 | −0.95 | −0.69 | −0.91 | −1.11 | −0.50 |
| Rotated wide stripes | −1.01 | −1.02 | −0.96 | −0.71 | −0.83 | −1.00 | −0.50 |
| Rotated stripes | −1.02 | −1.01 | −0.92 | −0.78 | −0.80 | −1.01 | −0.50 |
| Rotated fine stripes | −0.94 | −0.95 | −0.86 | −0.79 | −0.81 | −0.94 | −0.49 |
| Rotated crease | −1.07 | −1.07 | −0.93 | −0.69 | −0.78 | −1.12 | −0.50 |
| Rotated edge | −0.74 | −0.74 | −0.75 | −0.74 | −0.72 | −0.76 | −0.50 |
| Rotated tail event | −0.71 | −0.72 | −0.71 | −0.52 | −0.69 | −0.72 | −0.51 |
| Off-centre spot | −1.38 | −1.28 | −1.23 | −0.86 | −0.96 | −1.37 | −0.49 |
| Zone plate | −1.03 | −1.03 | −0.91 | −0.75 | −0.83 | −1.03 | −0.50 |
| Horizontal gradient | −1.08 | −1.06 | −0.94 | −0.70 | −0.91 | −1.11 | −0.51 |
| Horizontal parabola | −1.00 | −0.98 | −0.86 | −0.64 | −0.81 | −1.00 | −0.51 |
| Vertical stripes | −0.99 | −0.95 | −0.91 | −0.78 | −0.79 | −1.00 | −0.51 |
| Vertical edge | −1.08 | −0.73 | −0.75 | −0.75 | −0.73 | −0.76 | −0.51 |
| Centred spot | −1.41 | −1.24 | −1.17 | −0.83 | −0.72 | −1.49 | −0.50 |
| Centred disc | −0.75 | −0.88 | −0.91 | −0.76 | −0.75 | −0.99 | −0.50 |
| Radial bowl | −0.87 | −0.86 | −0.86 | −0.58 | −0.83 | −0.90 | −0.51 |

<!-- end -->

## Spacing of the points

Blue noise keeps a minimum distance between points. This is one set of blue noise points after each method.

![Blue noise points after each method, near the mode and overall](images/convergence-points.svg)

These are the distances between nearest neighbours within 0.5σ of the mode, where 1 is the average spacing there.
Before any method the smallest distance is about 0.8.

<!-- generated: spacing -->

| Method | Smallest distance | Median distance |
|---|---:|---:|
| Inverse CDF | 0.78 | 0.85 |
| Concentric, modified | 0.57 | 0.78 |
| Concentric, classical | 0.06 | 0.54 |
| Rejection, modified | 0.81 | 0.85 |
| Rejection, classical | 0.15 | 0.54 |
| Box–Muller | 0.35 | 0.82 |

<!-- end -->

The classical mapping and Box–Muller send the edge of the input to the mode, where the points then collide.
Rejection with the modified mapping keeps the spacing at the mode as well as the inverse CDF does. Its cost
is in the tail.

## How it is measured

- **Signals.** Each has an exact answer, which a unit test checks with a separate numerical integration. They cover
  the kinds in Genz's test functions: smooth, oscillating, peaked, creased and discontinuous.
- **Error.** The root-mean-square error over 1,024 randomisations of the sequence. Its standard error is a few
  percent for most signals, and is saved with the results.
- **Time.** The best of 200 short runs, in `float`, on one thread. Each pair is made on its own, by a CMake Release build for
  baseline x86-64 (SSE2), without `-ffast-math`. With AVX-512 and `-ffast-math` the errors change by less than 0.1%, so
  only the times depend on the build.
- **Correctness** is tested apart from convergence. For every method, the unit tests apply the Anderson–Darling test
  to x, y, the radius and the angle, and check that x and y are uncorrelated.

The signals are in `tests/numerics/support/normal_signals.hpp`. To measure again and redraw this page:

```
python3 tools/convergence/run_convergence.py                        # every sequence
python3 tools/convergence/run_convergence.py --sequences Lattice    # one, keeping the other results
```

<!-- generated: machine -->

Measured on 2 Jan 2027 with Clang 18.1, on 4 logical CPUs, Intel Xeon Processor @ 2.30GHz.

<!-- end -->

---

Copyright © 2025–2027 Matthew Jones
