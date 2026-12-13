# Exact spinor geometry on the bounded BLC byte evaluator

One closed, 878-byte program accepts a request at run time. The most
revealing pair uses A = (1, 0), B = (1, 1) and C = (1, i). Swapping B and C
preserves the real part of the triangle product and reverses its imaginary
part. For the Hermitian product conjugate-linear in its first argument,

    triangle(x,y,z) = <x,y><y,z><z,x> / (||x||² ||y||² ||z||²)

The forward numerator is 1 + i and the denominator is 1 × 2 × 2 = 4.
Reversing the path gives (1 − i)/4. Successive projection through y, z
and x produces the conjugate return amplitude for this path.

## Replay

From a built checkout with Python 3 and a native linker, run

```sh
export ESHKOL_PATH="$PWD/lib" ESHKOL_LIB_DIR="$PWD/lib" ESHKOL_JIT_CACHE=0
(cd build && python3 -B ../repro/blc-spinor-geometry/replay.py --compiler "$PWD/eshkol-run")
```

The driver checks the SHA-256 digest, sends the packed bytes and test inputs
to the Eshkol observer, compares JIT and AOT output, and checks every
response against fixed exact fields. The observer loads one closed frame
through `core.blc_link`, checks that packing it reproduces the original
bytes, and calls `blc-run-bytes` separately for each input. A status other
than `normal` fails the replay.

The budgets are 60,000,000 work units, 32,768 heap cells and 64 output
octets per request. At 8,192 cells the endpoint example exhausted its heap
on the tested build. The larger value is a working budget, with no claim
of minimality.

## Wire format

The first byte selects an operation by its three high bits. A spinor
(a,b) uses four sign-magnitude octets in real, imaginary order for each
component. The high bit encodes a negative sign. Each output integer is
a run of 01 for positive units or FF for negative units, terminated by
00. A lone 00 means zero. Ratio fields share the last denominator.
A zero denominator marks a singular result.

| Hex | Inputs | Output fields |
|---|---|---|
| 00 | x | Twice the real and imaginary parts of conjugate(a)b, squared norm difference, total squared norm |
| 20 | x, y, z | Triangle product as real numerator, imaginary numerator, denominator |
| 40 | x | b/a as a complex ratio |
| 60 | x | a/b as a complex ratio |
| 80 | x, y | Squared overlap numerator and product of squared norms |
| A0 | x, y | Unnormalized inner product, real and imaginary parts |
| C0 | x, y, z | Return amplitude as a complex ratio |
| E0 | x, y, z | Hopf projection of the final projected vector |

For example, the forward triangle returns `01 00 01 00 01 01 01 01 00`.
The reverse changes the third octet to FF. The host checks exact bytes
without floating-point conversion.

This is a fixed executable fixture with 12 selected well-formed requests.
Its source compiler is outside the example. The replay checks the supplied
artifact and does not regenerate it or prove the evaluator correct.
