# Metal ZGEMM precision contract

SAASKI v0.12.0 retains the same Metal arithmetic and acceptance tests for `std`, `gam` and `ncl`. Metal is experimental and off by default. The measured CPU configuration T uses no GPU arithmetic. Its BLAS and FFT libraries can change summation order. [Run-level checks](LIMITATIONS.md#gpu-and-validation-scope) cover energy, force and stress differences separately from this kernel contract.

The optional Metal path computes complex `C_new = α op(A) op(B) + β C`. Each real component uses a pair of IEEE binary32 numbers, `hi + lo`, giving about 48 bits of significand precision. The host scales each matrix by a power of two before splitting it. The kernel uses compensated sums and products and compiles with Metal safe math mode and precise floating-point functions. The CPU routes use the arithmetic of their selected double-precision BLAS implementation.

## Elementwise error

For inner dimension `k`, define the scale from the original inputs and complex moduli. When `β = 0`, omit the term containing the original `C`.

```text
S_ij = |α| Σ_l |op(A)_il| |op(B)_lj| + |β| |C_ij|
S_max = max_ij S_ij
ATOL = 10⁻¹⁸ S_max
RTOL = 8 (k + 2) 2⁻⁴⁸
|C_GPU,ij − C_exact,ij| ≤ ATOL + RTOL S_ij
```

This target scales with the operands even when cancellation makes the result small. The C tests use an independent FP64 reference, and the Fortran ABI tests include a quad-precision reference. With `VMB_CHECK=1`, the run computes a separate OpenBLAS result on the original inputs and accepts the GPU result only when every element is within the specified tolerance of that reference. Non-finite values or differences and invalid scales fail the comparison. A zero tolerance requires exact agreement. A successful shadow check measures agreement with the OpenBLAS reference for that call. The exact-arithmetic bound above is the design target. [Public header](../include/vmb.h)

## Range and fallback

Before GPU submission, the host checks finite scalars and referenced matrix elements. Integer exponents bound the unscaled component products, partial sums, application of α, the βC term and their final sum. Write `E` for the upper exponent bound on these intermediates and `so` for the output power-of-two exponent. For a lower bound `L` on `S_max`, the host takes the larger of two terms. The first is the largest component magnitude of α times the largest matched product of A-column and B-row component maxima in `op(A)` and `op(B)`. The second, used when βC contributes, multiplies the largest component magnitudes of β and C.

```text
E ≤ 1000        so ≤ 1000        L finite and L ≥ 2⁻⁹⁰⁰
(k + 2) 2^(so − 110) ≤ 0.5 × (10⁻¹⁸ L)
```

The last inequality budgets binary32 underflow in the rescaled output. The overflow model covers conventional four-real-product complex multiplication. Algorithms such as 3M that first add operand components can form other intermediates outside this bound. These conservative tests can reject finite, computable products.

Both `auto` and `force` apply the range checks. An unavailable device, invalid or trivial call, exceeded work or memory limit, rejected range, failed GPU execution, non-finite GPU result or failed shadow check leaves the caller's `C` untouched by the GPU. Only a successful `vmb_zgemm_try` writes it. The interposed `zgemm_` serves declined or failed attempts through the configured CPU ZGEMM route, using Accelerate for matching shapes or OpenBLAS otherwise. The CPU fallback and the OpenBLAS shadow reference can therefore use different libraries. The report's `consumed` counts GPU results actually written, while `checked` counts shadow comparisons. [Configuration](CONFIGURATION.md) · [Numerical tests](../tests/test_zgemm.c)
