# Rounding and conversion

[Numerics home](https://mr-matthew-jones.github.io/numerics/)

The headers in `include/mmj/numerics/conversion/` turn integers into floating point with control
over the rounding. The [transforms](transforms.md) are built on them, and they are useful on
their own.

| Header | Contents |
|---|---|
| `mmj/numerics/conversion/round_cast.hpp` | `round_down`, `round_up`, `round_truncate`, `round_nearest`, and `round_cast<Float, RoundDirection>` as a single entry point. These cover every signed and unsigned integer type from 8 to 64 bits, to `float` or `double`. Also `round_down_limited<Float, Bits>`, for unsigned inputs known to be below 2^Bits. |
| `mmj/numerics/conversion/fixed_point.hpp` | `fixed_point_cast<Float, FixedRange, RoundDirection>`, which maps an unsigned fixed-point sample to a float in one of four ranges. It includes `round_cast.hpp`. |

Everything is in namespace `mmj::numerics`.

## round_cast

A plain `static_cast<float>(x)` from a wide integer rounds to nearest. Sometimes you need a
guaranteed bound instead: a float no greater than `x`, or no less than `x`. Changing the
floating-point environment with `fesetround` to get that is slow and affects unrelated code.
`round_cast` gets the same result with a few integer operations before an ordinary cast, and never
changes the floating-point environment.

```cpp
#include <cstdint>
#include <mmj/numerics/conversion/round_cast.hpp>

using namespace mmj::numerics;

std::uint64_t n = 0x1234'5678'9abc'def1;

float lo = round_cast<float, RoundDirection::Down>(n);   // lo <= n
float hi = round_cast<float, RoundDirection::Up>(n);     // hi >= n, and hi is lo or the next float up
float d  = round_down<float>(n);                         // the same as lo, by name
```

| Function | `RoundDirection` | Result |
|---|---|---|
| `round_down` | `Down` | The largest float no greater than the input |
| `round_up` | `Up` | The smallest float no less than the input |
| `round_truncate` | `Truncate` | Rounded toward zero: down for positive inputs, up for negative ones |
| `round_nearest` | `Nearest` | The same as `static_cast` |

The functions assume the default rounding mode, round to nearest, because each one ends in an
ordinary cast. A conversion that needs no rounding, such as `uint16_t` to `float`, is a plain cast
in every direction.

### When the input's range is known

If you know that an unsigned input is in [0, 2^Bits), `round_down_limited<Float, Bits>` gives the
same result as `round_down`, usually faster in a vectorised loop:

```cpp
std::uint64_t n = 0x1234'5678'9abc'def1 >> 33;   // below 2^31
float lo = round_down_limited<float, 31>(n);       // the same as round_down<float>(n)
```

`Bits` is the number of value bits, so 31 covers any value that also fits in an `int32_t`.
An `assert` checks the range in debug builds. In release builds, the result for an input outside
the range is unspecified. The largest gain is for 64-bit inputs of at most 32 bits, which are
narrowed first.

### How it works

When an integer is converted to float, the bit just below the last one that fits, the guard bit,
decides whether the result can round up. `round_down` clears that bit first, so the cast always
rounds down. Shifting the input right by the float's precision gives a mask that covers the guard
bit wherever the leading one is, so no search for the leading bit is needed. `round_up` does the
same to the negated input and negates the result, except for unsigned 64-bit inputs. Those have no
wider type to negate in, so it sets the guard bit of the input minus one instead, which gives the
same result with unsigned arithmetic. The comments in the header give the details.

The rounding is exact. The tests compare every function with a slow reference implementation for
all 16 integer and float pairings, exhaustively for 8 and 16-bit inputs.

## fixed_point_cast

`fixed_point_cast` reads an unsigned N-bit integer as the fixed-point value f = value · 2⁻ᴺ in
[0, 1), such as a 32-bit random or quasi-random sample, and maps it to a float in one of four
ranges.

```cpp
#include <cstdint>
#include <mmj/numerics/conversion/fixed_point.hpp>

using namespace mmj::numerics;

std::uint32_t bits = 0xffff'ffffu;

float u = fixed_point_cast<float>(bits);                       // [0, 1): rounds down, so never 1.0f
float s = fixed_point_cast<float, FixedRange::Split>(bits);    // [0, 0.5) | [-0.5, 0)
```

| `FixedRange` | Result | Mapping | Most precise near |
|---|---|---|---|
| `Unit` (default) | [0, 1) | f | f = 0 |
| `Full` | [−1, 1) | 2f − 1 | f = ½ |
| `Half` | [−½, ½) | f − ½ | f = ½ |
| `Split` | [0, ½) \| [−½, 0) | f below ½, and f − 1 from ½ | both ends, f = 0 and f = 1 |

Any shift is done in integer arithmetic, so the only rounding is the one conversion to float.
`Split` maps [0, ½) → [0, ½) and [½, 1) → [−½, 0). In the table, the bar marks that cut, with the
pieces in the order of f. The cut is at the midpoint, so that both ends of the original interval sit next to
zero, where floats are finest. That is one way to
[keep precision at both ends](precision.md#4-the-split-representation-with-log1p).

The third template argument is the rounding direction. The default, `Down`, keeps the upper end of
each range open, and so does `Truncate`. With `Nearest` or `Up`, the largest inputs can round to the upper end itself: 1.0
for `Unit` and `Full`, and 0.5 for `Half` and `Split`.

## Timings

The timings of every conversion, next to `static_cast` and `fesetround`, are in
[the benchmark results](https://github.com/mr-matthew-jones/numerics/blob/main/benchmarks/results/RESULTS.md) ([Clang](https://github.com/mr-matthew-jones/numerics/blob/main/benchmarks/results/RESULTS-clang.md)) and on the [reference page](index.html).

---

Copyright © 2025–2027 Matthew Jones
