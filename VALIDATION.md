# Verification, Numerical Accuracy & Benchmark Report (`VALIDATION.md`)

All measurements in this report were captured on **`moonc v1.0.0-rc3+59b6157b9`** (`moon 0.1.20261218`),
Node.js `v24.18.0`, Python `3.13.9`, NumPy `2.5.1`, and SciPy `1.18.1`.

---

## 1. Independent Numerical Oracle Parity (`verification/verify_oracle.py`)

Every decomposition, unfolding, singular value spectrum, and invariance property is verified against an independent Python 3 + NumPy/SciPy implementation (never relying solely on internal algebraic self-consistency):

| Verification Check | Fixture / Workload | Independent Oracle | Measured Error / Drift | Gate Threshold | Status |
|---|---|---|---|---|---|
| C-order `unfold` (all 3 modes) | `rank2_3d_exact.json` (`4x3x3`) | `numpy.moveaxis + reshape` | **`0.000e+00`** (max abs) | `< 1.0e-11` | PASS |
| 4-D mode singular values (all 4 modes) | `spatiotemporal_4d.json` (`4x3x3x4`) | `scipy.linalg.svd` | **`4.827e-13`** (max abs) | `< 1.0e-11` | PASS |
| 4-D Tucker HOSVD core norm | `spatiotemporal_4d.json`, ranks `[2,2,2,2]` | SciPy HOSVD | **`4.619e-13`** | `< 1.0e-11` | PASS |
| 4-D Tucker HOOI core norm | `spatiotemporal_4d.json`, ranks `[2,2,2,2]` | Independent Python HOOI | **`4.476e-13`** | `< 1.0e-10` | PASS |
| CP-ALS rank-2 exact recovery | `rank2_3d_exact.json`, `R=2` | NumPy `einsum` reconstruction | **`1.149e-12`** (rel Frob) | `< 1.0e-10` | PASS |
| Non-Negative CP (HALS) EEM recovery | `fluorescence_eems_v.tns`, `R=3` | NumPy `einsum` + min >= 0 | **`8.504e-11`** (rel Frob) | `< 1.0e-6` | PASS |
| 4-D TT-SVD error parity | `spatiotemporal_4d.json`, `[1,2,3,2,1]` | Python Oseledets TT-SVD | **`2.072e-13`** (err drift) | `< 1.0e-11` | PASS |
| 4-D TT-SVD core-level `tt_norm` parity | `spatiotemporal_4d.json`, `[1,2,3,2,1]` | Dense NumPy Frobenius norm | **`4.743e-13`** (norm drift) | `< 1.0e-11` | PASS |
| Physical unit-scaling invariance (`V` vs `mV`) | `fluorescence_eems_v.tns` vs `_mv.tns` | `diff` in physical space | **`2.198e-16`** (rel Frob) | `< 1.0e-13` | PASS |
| Vendor encoding invariance (UTF-8 vs UTF-16 LE BOM + CRLF) | `fluorescence_eems_v.tns` vs `_utf16le.tns` | Pure-MoonBit `parse_tensor_bytes` | **`0.000e+00`** (exact) | `< 1.0e-15` | PASS |
| Fortran `ORDER: F` to C-order parity | `fortran_order_3d.tns` (`3x4x2`) | NumPy `reshape(..., order="F")` | **`0.000e+00`** (max abs) | `< 1.0e-12` | PASS |
| Verbatim OSI Apache-2.0 `LICENSE` | `LICENSE` (11,358 B, LF) | SHA-256 `cfc7749b...` | Exact match | Exact match | PASS |

In addition, `verification/verify_tensorly.py` cross-checks `unfold`, `tucker`, `parafac`, and `tensor_train` directly against the upstream Python `tensorly` package in GitHub Actions CI (syntax-verified locally via `python -m py_compile`).

---

## 2. Three-Backend Parity & Test Suite Matrix

All tests execute with `--deny-warn` and zero compiler warnings across all three MoonBit targets:

| Target | `moon check --deny-warn` | `moon test --deny-warn` | `moon build --release --deny-warn` | `cmd/main` & `cmd/audit_suite` Parity | `examples/public_consumer` |
|---|---|---|---|---|---|
| **`js`** | PASS (0 warnings) | **77 / 77 PASS** (incl. 6 `README.mbt.md` doc-tests) | PASS | Byte-identical stdout | PASS (`PUBLIC_CONSUMER_OK=true`) |
| **`wasm-gc`** | PASS (0 warnings) | **77 / 77 PASS** (incl. 6 `README.mbt.md` doc-tests) | PASS | Byte-identical stdout | PASS (`PUBLIC_CONSUMER_OK=true`) |
| **`native`** | PASS (0 warnings) | **77 / 77 PASS** (incl. 6 `README.mbt.md` doc-tests) | PASS | Byte-identical stdout | PASS (`PUBLIC_CONSUMER_OK=true`) |

---

## 3. Release Performance Benchmarks (`tools/bench_perf.py`)

5-run median wall-clock latency (1 warmup + 5 timed Release runs per cell, Windows x64, `moonc v1.0.0-rc3+59b6157b9`):

| Workload | Native Median (ms) | Native Min–Max (ms) | Wasm-GC Median (ms) | Wasm-GC Min–Max (ms) | JS / Node Median (ms) | JS / Node Min–Max (ms) |
|---|---:|---|---:|---|---:|---|
| `cmd/main` (CP-ALS + Non-Negative CP + Tucker HOOI + TT-SVD + TT-Round + Audits) | **16.70** | 15.07–18.66 | **36.58** | 33.81–39.28 | **81.34** | 77.93–82.34 |
| `cmd/audit_suite` (Positive Audits + Tamper Controls + UTF-16LE Round-Trip) | **13.78** | 13.24–14.81 | **35.05** | 34.54–38.17 | **83.32** | 79.24–90.27 |

*(Timings include full OS process startup + runtime startup + numerical computation.)*

---

## 4. P0-5 Independent Audit & Negative-Control Tamper Detection (`audit_tamper_test.mbt`)

To eliminate self-consistent audit illusions, `audit_cp`, `audit_tucker`, and `audit_tt` never trust cached error claims: they independently reconstruct dense tensors and recompute residuals, factor orthogonality, Parseval/Pythagorean projection energy conservation, non-negativity, and TT core-vs-dense norm parity. Six dedicated negative-control tests prove subtle tampering fails closed (`certified == false`):

| # | Test Name (`audit_tamper_test.mbt`) | Tamper Injection | Caught By Invariant | Result |
|---|---|---|---|---|
| 1 | `p0_5_negative_control_cp_forged_error_claim` | Forge `claimed_error = 0.0` on rank-2 CP approximation of rank-3 EEM tensor | `error_claim_consistency` (`disc > 1e-3`) | REJECTED (`certified=false`) |
| 2 | `p0_5_negative_control_cp_tampered_factor_entry` | Perturb single CP factor entry `factors[0][0,0] += 0.025` | `error_claim_consistency` (`disc > 1e-4`) | REJECTED (`certified=false`) |
| 3 | `p0_5_negative_control_ncp_negative_factor_entry` | Set single NCP factor entry to `-0.002` **and** update `claimed_error` to exact residual | `non_negativity` (`min_entry < -1e-12`) | REJECTED (`certified=false`) |
| 4 | `p0_5_negative_control_tucker_core_tamper` | Scale Tucker core by `1.015` **and** update `claimed_error` to exact residual | `pythagorean_energy_conservation` (`defect > 1e-3`) | REJECTED (`certified=false`) |
| 5 | `p0_5_negative_control_tucker_non_orthogonal_factor` | Perturb `U_0[0,0] += 0.01` **and** update `claimed_error` to exact residual | `factor_orthogonality` (`||U^T U - I||_F > 1e-3`) | REJECTED (`certified=false`) |
| 6 | `p0_5_negative_control_tt_core_tamper_and_forged_error` | Perturb TT core 1 entry `+= 0.05` while preserving original `claimed_error` | `error_claim_consistency` (`disc > 1e-4`) | REJECTED (`certified=false`) |

---

## 5. CLI Contract, Encoding & Package Mutant Gates

- **CLI Contract Suite (`tools/ci-consumers.py`)**: **34 / 34 PASS** across all 11 subcommands (`info`, `unfold`, `cp`, `ncp`, `tucker`, `tt`, `tt-round`, `audit`, `diff`, `render-svg`, `render-html`), verifying exit codes `0`/`2`/`3`, `--stdin`, `--out`, `--exclusive` atomic write collision rejection, 16 MiB size cap, UTF-8/UTF-8 BOM/UTF-16 LE BOM/UTF-16 BE BOM acceptance, overlong UTF-8/NUL/odd-length UTF-16 rejection, non-ASCII/space paths, and cross-CWD invocation.
- **Package Integrity & Adversarial Mutant Gate (`tools/ci-package.py`)**: Real `moon package` archive PASS (all 8 required compliance/docs/bench artifacts present, verbatim Apache-2.0 SHA-256 verified, zero `.git`/`_build`/`verification` leakage); **9 / 9 adversarial ZIP mutants rejected**.
- **Static Safety Audit (all non-test `.mbt` files)**: **0** `.unwrap()`, **0** `panic()`, **0** `abort()`, **0** `todo()`, **0** `Err(_) => ()`, **0** `_ => ()`.

---

## 6. Out-of-Spec Non-Goals (Explicit Boundary)

The following capabilities lie outside the core pure-MoonBit dense multilinear decomposition scope of `v0.1.0` and are intentionally excluded rather than silently stubbed:

- GPU / CUDA / PyTorch / JAX / CuPy autograd backend dispatch (this package is a zero-FFI pure-MoonBit numerical core running natively across JS, Wasm-GC, and Native).
- Native compressed sparse storage kernels (CSF/HiCOO) for billion-entry sparse tensors (`# FORMAT: coo` currently validates and materializes into bounded dense tensors within `max_tensor_elements`).
- Randomized sketching, coupled matrix-tensor factorization (CMTF), and distributed out-of-core cluster solvers.
- Interactive desktop GUI viewers (visualization is delivered via zero-dependency offline SVG and HTML5).
