# Verification, Numerical Accuracy & Benchmark Report (`VALIDATION.md`)

All measurements in this report were captured on **`moonc v1.0.0-rc3+59b6157b9`** (`moonc >= 1.0.0-rc3`, `moon 0.1.20261218`),
Node.js `v24.18.0`, Python `3.13.9`, NumPy `2.5.1`, and SciPy `1.18.1` for `lixiaolongmao/tensorly@0.2.3`.

---

## 1. Independent Numerical Oracle Parity (`verification/verify_oracle.py`)

Every decomposition, unfolding, singular value spectrum, masked completion, and invariance property is verified against an independent Python 3 + NumPy/SciPy implementation (never relying solely on internal algebraic self-consistency):

| Verification Check | Fixture / Workload | Independent Oracle | Measured Error / Drift | Gate Threshold | Status |
|---|---|---|---|---|---|
| C-order `unfold` (all 3 modes) | `rank2_3d_exact.json` (`4x3x3`) | `numpy.moveaxis + reshape` | **`0.000e+00`** (max abs) | `< 1.0e-11` | PASS |
| 4-D mode singular values (all 4 modes) | `spatiotemporal_4d.json` (`4x3x3x4`) | `scipy.linalg.svd` | **`4.827e-13`** (max abs) | `< 1.0e-11` | PASS |
| 4-D Tucker HOSVD core norm | `spatiotemporal_4d.json`, ranks `[2,2,2,2]` | SciPy HOSVD | **`4.619e-13`** | `< 1.0e-11` | PASS |
| 4-D Tucker HOOI core norm | `spatiotemporal_4d.json`, ranks `[2,2,2,2]` | Independent Python HOOI | **`4.476e-13`** | `< 1.0e-10` | PASS |
| CP-ALS rank-2 exact recovery | `rank2_3d_exact.json`, `R=2` | NumPy `einsum` reconstruction | **`1.149e-12`** (rel Frob) | `< 1.0e-10` | PASS |
| Non-Negative CP (HALS) EEM recovery | `fluorescence_eems_v.tns`, `R=3` | NumPy `einsum` + min >= 0 | **`8.504e-11`** (rel Frob) | `< 1.0e-6` | PASS |
| Non-Negative Tucker (HALS+FISTA) 12×10×8 cube | `hyperspectral_cube_3d.tns`, `[3,3,3]` | NumPy `einsum` + `>= 0` + `tucker_norm` | **`2.204e-04`** / **`1.255e-13`** norm | `< 1.0e-3` / `< 1e-11` | PASS |
| Masked CP-ALS held-out missing recovery (16/80 unseen) | `sensor_masked_3d.json` + `sensor_mask_3d.json` | Held-out ground truth + `cp_norm` | **`1.780e-12`** / **`2.886e-14`** norm | `< 1.0e-8` / `< 1e-11` | PASS |
| 4-D TT-SVD error parity | `spatiotemporal_4d.json`, `[1,2,3,2,1]` | Python Oseledets TT-SVD | **`2.072e-13`** (err drift) | `< 1.0e-11` | PASS |
| 4-D TT-SVD core-level `tt_norm` parity | `spatiotemporal_4d.json`, `[1,2,3,2,1]` | Dense NumPy Frobenius norm | **`4.743e-13`** (norm drift) | `< 1.0e-11` | PASS |
| Physical unit-scaling invariance (`V` vs `mV`) | `fluorescence_eems_v.tns` vs `_mv.tns` | `diff` in physical space | **`7.918e-17`** (rel Frob) | `< 1.0e-13` | PASS |
| Vendor encoding invariance (UTF-8 vs UTF-16 LE BOM + CRLF) | `fluorescence_eems_v.tns` vs `_utf16le.tns` | Pure-MoonBit `parse_tensor_bytes` | **`0.000e+00`** (exact) | `< 1.0e-15` | PASS |
| Fortran `ORDER: F` to C-order parity | `fortran_order_3d.tns` (`3x4x2`) | NumPy `reshape(..., order="F")` | **`0.000e+00`** (max abs) | `< 1.0e-12` | PASS |
| Verbatim OSI Apache-2.0 `LICENSE` | `LICENSE` (11,358 B, LF) | SHA-256 `cfc7749b...` | Exact match | Exact match | PASS |

In addition, `verification/verify_tensorly.py` cross-checks `unfold`, `tucker`, `non_negative_tucker_hals`, `parafac`, `non_negative_parafac`, `parafac(..., mask=mask)`, `tensor_train`, `congruence_coefficient`, `cp_norm`, and `tucker_norm` directly against the upstream Python `tensorly` package in GitHub Actions CI.

---

## 2. Three-Backend Parity & Test Suite Matrix

All tests execute with `--deny-warn` and zero compiler warnings across all three MoonBit targets, using pure IEEE-754 arithmetic (zero `@math.` transcendental imports across the entire library) for bit-exact Linux/Windows cross-backend reproducibility:

| Target | `moon check --deny-warn` | `moon test` (debug & `--release`, `--deny-warn`) | `moon build --release --deny-warn` | `cmd/main` & `cmd/audit_suite` Parity | `examples/public_consumer` |
|---|---|---|---|---|---|
| **`js`** | PASS (0 warnings) | **97 / 97 PASS** ×2 (incl. 8 `README.mbt.md` doc-tests) | PASS | Byte-identical stdout | PASS (`PUBLIC_CONSUMER_OK=true`) |
| **`wasm-gc`** | PASS (0 warnings) | **97 / 97 PASS** ×2 (incl. 8 `README.mbt.md` doc-tests) | PASS | Byte-identical stdout | PASS (`PUBLIC_CONSUMER_OK=true`) |
| **`native`** | PASS (0 warnings) | **97 / 97 PASS** ×2 (incl. 8 `README.mbt.md` doc-tests) | PASS | Byte-identical stdout | PASS (`PUBLIC_CONSUMER_OK=true`) |

---

## 3. Release Performance Benchmarks (`tools/bench_perf.py`)

5-run median wall-clock latency (1 warmup + 5 timed Release runs per cell, Windows x64, `moonc v1.0.0-rc3+59b6157b9`):

| Workload | Native Median (ms) | Native Min–Max (ms) | Wasm-GC Median (ms) | Wasm-GC Min–Max (ms) | JS / Node Median (ms) | JS / Node Min–Max (ms) |
|---|---:|---|---:|---|---:|---|
| `cmd/main` (CP-ALS + NCP + Congruence + Masked CP + Tucker HOOI + Non-Negative Tucker + TT-SVD + TT-Round + Audits) | **64.06** | 61.81–69.44 | **65.39** | 64.65–67.83 | **142.00** | 139.04–142.17 |
| `cmd/audit_suite` (Positive Audits + Tamper Controls + NTucker Audit + UTF-16LE Round-Trip) | **60.57** | 59.83–63.22 | **63.14** | 61.72–64.22 | **128.56** | 125.91–129.53 |

*(Timings include full OS process startup + runtime startup + numerical computation across all 5 decomposition families.)*

---

## 4. P0-5 Independent Audit & Negative-Control Tamper Detection (`audit_tamper_test.mbt`)

To eliminate self-consistent audit illusions, `audit_cp`, `audit_cp_masked`, `audit_tucker`, `audit_non_negative_tucker`, and `audit_tt` never trust cached error claims: they independently reconstruct dense tensors and recompute residuals, compressed-vs-dense norm parity (`cp_norm` / `tucker_norm` / `tt_norm`), factor orthogonality, Parseval/Pythagorean projection energy conservation, binary mask integrity, and non-negativity. Ten dedicated negative-control tests prove subtle tampering fails closed (`certified == false`):

| # | Test Name (`audit_tamper_test.mbt`) | Tamper Injection | Caught By Invariant | Result |
|---|---|---|---|---|
| 1 | `p0_5_negative_control_cp_forged_error_claim` | Forge `claimed_error = 0.0` on rank-2 CP approximation of rank-3 EEM tensor | `error_claim_consistency` (`disc > 1e-3`) | REJECTED (`certified=false`) |
| 2 | `p0_5_negative_control_cp_tampered_factor_entry` | Perturb single CP factor entry `factors[0][0,0] += 0.025` | `error_claim_consistency` (`disc > 1e-4`) | REJECTED (`certified=false`) |
| 3 | `p0_5_negative_control_ncp_negative_factor_entry` | Set single NCP factor entry to `-0.002` **and** update `claimed_error` to exact residual | `non_negativity` (`min_entry < -1e-12`) | REJECTED (`certified=false`) |
| 4 | `p0_5_negative_control_tucker_core_tamper` | Scale Tucker core by `1.015` **and** update `claimed_error` to exact residual | `pythagorean_energy_conservation` (`defect > 1e-3`) | REJECTED (`certified=false`) |
| 5 | `p0_5_negative_control_tucker_non_orthogonal_factor` | Perturb `U_0[0,0] += 0.01` **and** update `claimed_error` to exact residual | `factor_orthogonality` (`||U^T U - I||_F > 1e-3`) | REJECTED (`certified=false`) |
| 6 | `p0_5_negative_control_tt_core_tamper_and_forged_error` | Perturb TT core 1 entry `+= 0.05` while preserving original `claimed_error` | `error_claim_consistency` (`disc > 1e-4`) | REJECTED (`certified=false`) |
| 7 | `p0_5_negative_control_ntucker_negative_core_entry` | Set single NTucker core entry to `-0.001` **and** update `claimed_error` to exact residual | `core_non_negativity` (`min_core < -1e-12`) | REJECTED (`certified=false`) |
| 8 | `p0_5_negative_control_ntucker_negative_factor_entry` | Set single NTucker factor entry to `-0.002` **and** update `claimed_error` to exact residual | `factor_non_negativity` (`min_factor < -1e-12`) | REJECTED (`certified=false`) |
| 9 | `p0_5_negative_control_masked_cp_forged_error` | Forge `claimed_error = 0.0` on incomplete rank-1 masked CP completion | `error_claim_consistency` (`disc > 1e-3`) | REJECTED (`certified=false`) |
| 10 | `p0_5_negative_control_masked_cp_non_binary_mask` | Pass non-binary mask entry `0.5` into `audit_cp_masked` | `mask_valid` (strict binary `{0, 1}`) | REJECTED (`certified=false`) |

---

## 5. CLI Contract, Encoding & Package Mutant Gates

- **CLI Contract Suite (`tools/ci-consumers.py`)**: **44 / 44 PASS** across all 13 subcommands (`info`, `unfold`, `cp`, `ncp`, `tucker`, `ntucker`, `complete`, `tt`, `tt-round`, `audit`, `diff`, `render-svg`, `render-html`), verifying exit codes `0`/`2`/`3`, `--stdin`, `--mask`, `--out`, `--exclusive` atomic write collision rejection, 16 MiB size cap, duplicate `.tns` directive / duplicate JSON key / conflicting JSON `shape`-vs-nested-`data` rejection, UTF-8/UTF-8 BOM/UTF-16 LE BOM/UTF-16 BE BOM acceptance, overlong UTF-8/NUL/odd-length UTF-16 rejection, non-ASCII/space paths, and cross-CWD invocation.
- **Package Integrity & Adversarial Mutant Gate (`tools/ci-package.py`)**: Real `moon package` archive PASS (all 11 required compliance/docs/manifest/bench artifacts present, verbatim Apache-2.0 SHA-256 and verbatim upstream BSD-3-Clause `NOTICE` verified, zero `.git`/`_build`/`verification` leakage); **10 / 10 adversarial ZIP mutants rejected**.
- **Static Safety Audit (all non-test `.mbt` files)**: **0** `.unwrap()`, **0** `panic()`, **0** `abort()`, **0** `todo()`, **0** `Err(_) => ()`, **0** `_ => ()`.

---

## 6. Out-of-Spec Non-Goals (Explicit Boundary)

The following capabilities lie outside the core pure-MoonBit dense multilinear decomposition scope of `v0.2.3` and are intentionally excluded rather than silently stubbed:

- GPU / CUDA / PyTorch / JAX / CuPy autograd backend dispatch (this package is a zero-FFI pure-MoonBit numerical core running natively across JS, Wasm-GC, and Native).
- Native compressed sparse storage kernels (CSF/HiCOO) for billion-entry sparse tensors (`# FORMAT: coo` currently validates and materializes into bounded dense tensors within `max_tensor_elements`).
- Randomized sketching, coupled matrix-tensor factorization (CMTF), and distributed out-of-core cluster solvers.
- Interactive desktop GUI viewers (visualization is delivered via zero-dependency offline SVG and HTML5).
