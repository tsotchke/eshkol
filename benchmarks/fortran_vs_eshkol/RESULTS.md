# Fortran (`gfortran -O3`) vs Eshkol (`-O 3`) Benchmark Results

Measured on **Apple M2 Ultra** (arm64, macOS), comparing **GNU Fortran 15.2.0** (`gfortran -O3 -march=native`) against **Eshkol v1.4.1** (`LLVM 21.1.8`, OALR ABI v2, `-O 3`).

| Kernel | Workload | `gfortran -O3 -march=native` | Eshkol (`-O 3` / `tensor_view`) | Speedup vs Fortran | Checksum Agreement |
|---|---|---:|---:|---:|---|
| **DAXPY (in-place zero-copy)** | $N = 10^6$, 50 iters (`y = 2.5*x + y`) | `15.21 ms` | **`12.69 ms`** (`eshkol_view_daxpy_1d`) | **1.20× faster** | `60878850.8000` (exact) |
| **DAXPY (immutable functional)** | $N = 10^6$, 50 iters (`tensor-add` / `tensor-scale`) | `15.21 ms` | `55.0 ms` (allocates 400 MB immutably) | 0.28× (functional) | exact |
| **DGEMM (`matmul`)** | $512 \times 512$, 5 iters (`C = A * B`) | `35.82 ms` | **`3.0 ms`** (Eshkol `matmul` BLAS dispatch) | **11.9× faster** | `134217728.0` (exact) |

## Reproduce

```sh
bash benchmarks/fortran_vs_eshkol/run_bench.sh build-verify-v2
```

## LLVM IR Aliasing & Vectorization Guarantee

`tests/hir/hir_fortran_parity_ir_test.cpp` verifies (FileCheck-style, on both ABI v1 and ABI v2) that `Eshkol-Core` HIR (`HirEraser` + `HirOptimizer` + `HirLowerLLVM`) emits unboxed `double`/`i64`/`ptr noalias nonnull align 16` (+ `readonly` for `BorrowedShared`) LLVM 21 IR with FMA (`tensor-fma`), dot-product (`tensor-dot`), and involution (`transpose`/`reverse`) fusion.
