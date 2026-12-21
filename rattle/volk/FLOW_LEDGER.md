# Rattle DSP Flow Ledger — `volk`

- **Upstream:** `gnuradio/volk` (commit `a22b6de`), LGPL-3.0
- **Target hardware:** `x86_64-linux` (AVX-512F + AVX2 + FMA)
- **Locked numerical contract:** **Regime B** (`0 ULP` bit-exact IEEE-754 `f32`/`cpx32` FMA parity across all 6 VOLK kernels + AVX-512F reference within `2.384e-6`, `0` NaN/Inf).

## Stage 1 — Oracle Freeze
- **Status:** `done` (lead coordinator)
- **Build:** `gcc -O2 -fno-fast-math -mavx512f -mavx2 -mfma -I../upstream/include -I../upstream/kernels gen_oracle.c -lm`
- **Fixtures:** 3 inputs + 7 goldens under `dsp_flow/volk/oracle/` (`manifest.json`, `sha256sums.txt`), verified deterministic across 2 runs, `0` NaN/Inf (`max |generic - avx512f| = 2.384e-6`).

## Stage 2 — GEDK Pure-Rust Port
- **Status:** `done` (delegated to [stage2-gedk: volk](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Ae725d63d-bcf3-4301-a6f7-35d0da38c1d9))
- **Parity:** `7/7` tests passed; **`0 ULP` (`0.000e0`, `0` bit mismatches)** across all 6 generic goldens + AVX-512F ref match (`2.384e-6`), `0` NaN/Inf.
- **Snapshot:** `gedk_app/orig_snapshot/dsp.rs` (`cmp -s` verified).

## Stage 3 — Proved Rattle Baseline
- **Status:** `done` (lead coordinator)
- **Crates:** `prototypes/volk/base` (`volk_base`) + `prototypes/volk` (`volk_bridge`, `libvolk_rattle.so`), `#![total]`, **0 axioms**.
- **Algebraic `ℚ` Theorems (`prototypes/volk/base/proofs/VolkTheorems.antt`)**: 7 mechanized 0-axiom theorems (Brahmagupta-Fibonacci norm multiplicativity `|a*b|² = |a|²|b|²`, complex multiplication commutativity Re/Im, Hermitian dot symmetry Re & antisymmetry Im, Hermitian self-product `Re = |a|², Im = 0`, real-tap scaling norm squared).
- **Wiring:** `gedk_app/build.rs` builds both `//volk:volk_bridge` and `//volk:libvolk_rattle.so`; runtime selector `VOLK_RATTLE=rust|base|opt|all`.

## Stage 4 — Proved Rattle Optimization
- **Status:** `done` (lead coordinator)
- **Crate:** `prototypes/volk/opt` (`volk_opt`), `#![total]`, **0 axioms** — explicit `core::simd::f32x8` + `StdFloat::mul_add` + `StdFloat::sqrt` + `deinterleave`/`interleave` with exact lane-by-lane IEEE-754 FMA/sqrt proofs (`cmul_fma_f32x8`, `cmul_dot_fma_f32x8`, `magsq_fma_f32x8`, `mag_fma_f32x8`) plus batched dot-product entry points.
- **Planted-bug rejections (`bazel build` exit `1`, restored & `bazel test //volk/... --nocache_test_results` 2/2 PASSED)**:
  - `volk_base`: off-by-one loop bound `while i <= n` in `magsq_32fc_base` -> rejected (`rc=1`)
  - `volk_opt`: wrong operand `re.mul_add(im, im2)` in `magsq_fma_f32x8` -> rejected (`rc=1`)
- **`objdump -d` (`libvolk_rattle.so`)**: `789` `ymm` AVX2 ops, `3,144` `xmm` ops, `160` hardware `vfmadd`/`vfmsub` FMA ops, `0` `call`s to `_panic`/`_overflow`, `0` `ud2` in any kernel (only dead `_overflow`/`_panic` runtime stubs).

## Stage 5 — Backport & 3-Way Benchmark
- **Status:** `done` (lead coordinator)
- **Bucket A backported (`src/dsp.rs`)**: runtime-dispatched `#[target_feature(enable = "avx2,fma")]` (`is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`) loops with scalar fallback, eliminating per-element libm `fmaf@PLT` calls while preserving `0 ULP` Regime B parity and zero Rattle dependency.
- **Bucket B**: Formal 0-axiom AnTT + `x86-model` functional verdict, lane-by-lane IEEE-754 FMA/sqrt proofs, proof-discharged bounds-check elision (`0` `ud2`), and 7 algebraic `ℚ` theorems.
- **Unified seeded-shuffled 3-way benchmark (`taskset -c 0`, 15 rounds, seed `20261221`, saved in `dsp_flow/volk/bench/{timings.csv,run.json}`)**:

| Kernel | `gedk-rust-orig` (µs) | `gedk-rattle-opt` (µs) | `gedk-rust-backport` (µs) | Rattle / Orig | Backport / Orig | Capture % |
|---|---:|---:|---:|---:|---:|---:|
| `dot_32fc_32f (256x64)` | 6.883 | 10.890 | 7.003 | 0.63× | 0.98× | — |
| `dot_32fc_x2 (256x64)` | 90.300 | **13.285** | **10.430** | **6.80×** | **8.66×** | >100% |
| `conj_dot_32fc_x2 (256x64)` | 86.233 | **13.606** | **9.888** | **6.34×** | **8.72×** | >100% |
| `mul_32fc_x2_16k` | 83.758 | **4.960** | **4.278** | **16.89×** | **19.58×** | >100% |
| `mag_32fc_16k` | 40.196 | **2.555** | **2.455** | **15.73×** | **16.37×** | >100% |
| `magsq_32fc_16k` | 40.196 | **2.535** | **1.874** | **15.86×** | **21.45×** | >100% |

- **Gap attribution**: The dominant 6×–21× gain on all 5 FMA kernels came from replacing scalar glibc `fmaf@PLT` calls with hardware AVX2+FMA `vfmadd`/`vsqrtps`, which Bucket A captured >100% in zero-Rattle pure Rust. On `dot_32fc_32f (256x64)` (non-FMA multiply-add), calling the single-block FFI entry 256 times incurs `~4 µs` total PLT/adapter overhead vs inlined Rust (eliminated when using `volk_32fc_32f_dot_prod_32fc_batch`).

## Stage 6 — Final Check
- **Status:** `done` — `./dsp_flow/volk/check` passed exit `0` across zero-axiom check, `bazel test //volk/... --nocache_test_results` (`2/2`), `cargo fmt --check`, default zero-Rattle `cargo test --offline --release` (`7/7`), and all 4 `VOLK_RATTLE` selectors (`rust`, `base`, `opt`, `all`).
