# moonbit-tensorly (`lixiaolongmao/tensorly`)

**Clean-room pure MoonBit multi-way tensor decomposition & multilinear algebra library** inspired by [TensorLy](https://github.com/tensorly/tensorly) (BSD-3-Clause), engineered for zero-dependency execution across **`js`**, **`wasm-gc`**, and **`native`** on MoonBit 1.0 (**`moonc >= 1.0.0-rc3`**, verified on `moonc v1.0.0-rc3+59b6157b9`).

> **Install & Live Package**: [`lixiaolongmao/tensorly@0.2.3`](https://mooncakes.io/docs/lixiaolongmao/tensorly) on `mooncakes.io` · GitHub Actions [CI Run 52773211828](https://github.com/lixiaolongmao/moonbit-tensorly/actions/runs/52773211828) (`js` / `wasm-gc` / `native` debug + `--release` `--deny-warn`) · Verbatim OSI **Apache-2.0**

```bash
moon add lixiaolongmao/tensorly@0.2.3
```

`lixiaolongmao/tensorly` provides arbitrary-order N-D dense tensors, exact TensorLy C-order mode unfolding/folding, `mode_dot`, general multi-axis `tensordot` & `outer_product`, pure-MoonBit high-precision numerical linear algebra (QR-preconditioned One-Sided Hestenes-Jacobi SVD, Householder QR, symmetric Jacobi eigensolver, pivoted linear solver with SVD pseudoinverse fallback, pure IEEE-754 `nth_root` for bit-exact cross-backend parity), **CP / PARAFAC ALS**, **Masked CP-ALS Tensor Completion**, **Non-Negative CP (HALS)**, **Tucker HOSVD & HOOI**, **Non-Negative Tucker (HALS + Adaptive-Restart FISTA)**, **Tensor-Train (TT-SVD, Oseledets TT-Rounding)**, compressed-space algebra (`cp_norm`/`cp_inner`/`cp_mode_dot`, `tucker_norm`/`tucker_inner`/`tucker_mode_dot`, `tt_norm`/`tt_inner`/`tt_add`), exact Hungarian-matched **Tucker Congruence Coefficient**, fail-closed UTF-8/UTF-16 byte parsing with physical unit-scaling invariance, independent audit certificates, and offline SVG/HTML5 reporting.

---

## Feature Matrix

| Capability | MoonBit Public API | CLI Subcommand | Verification & Oracle |
|---|---|---|---|
| **N-D Multilinear Core & Contractions** | `Tensor`, `unfold`/`fold`, `mode_dot`, `tensordot`, `outer_product`, `kronecker`, `khatri_rao`, `mttkrp` | `info`, `unfold` | `0.000e+00` vs NumPy & `tensorly.unfold` |
| **Pure-MoonBit Numerical Linear Algebra** | `qr_thin`, `svd_thin`, `truncated_svd`, `sym_eigen`, `solve_linear`, `solve_regularized_or_pinv` | `info` (mode spectra) | `4.827e-13` vs `scipy.linalg.svd` |
| **CP / PARAFAC & Kruskal Algebra** | `parafac_als`, `cp_normalize`, `cp_sort_components`, `cp_norm`, `cp_inner`, `cp_mode_dot`, `congruence_coefficient` | `cp` | `1.149e-12` recon, `1.000000` congruence vs TensorLy |
| **Masked CP-ALS Tensor Completion** | `parafac_als_masked`, `audit_cp_masked` | `complete --mask` | `1.780e-12` held-out recovery (16/80 unseen) |
| **Non-Negative CP (HALS)** | `non_negative_parafac`, `audit_cp(..., true)` | `ncp` | `8.504e-11` recon, `1.000000` congruence vs `non_negative_parafac_hals` |
| **Tucker HOSVD / HOOI & Energy Ranks** | `hosvd`, `tucker_hooi`, `tucker_energy_ranks`, `tucker_norm`, `tucker_inner`, `tucker_mode_dot` | `tucker --hosvd\|--hooi` | `4.476e-13` core norm drift, `< 1e-14` orthogonality |
| **Non-Negative Tucker (HALS + FISTA)** | `non_negative_tucker`, `audit_non_negative_tucker` | `ntucker` | `2.204e-04` on 12×10×8 cube vs `non_negative_tucker_hals` |
| **Tensor-Train (TT-SVD & Rounding)** | `tt_svd`, `tt_round`, `tt_norm`, `tt_inner`, `tt_add`, `tt_scale` | `tt`, `tt-round` | `2.072e-13` err drift vs `tensorly.decomposition.tensor_train` |
| **Fail-Closed I/O, Audit & Offline Viz** | `parse_tensor_bytes`, 5× `audit_*`, `render_decomposition_svg`, `render_audit_html` | `audit`, `diff`, `render-svg`, `render-html` | `7.918e-17` `V`/`mV` drift, `0.0` UTF-16LE drift, 10 P0-5 tamper controls |

---

## Key Capabilities

- **Multilinear Core, General Contractions & Linear Algebra (`tensor.mbt`, `tenalg.mbt`, `linalg.mbt`)**: Arbitrary-order row-major `Tensor`, validated strides, overflow-safe Frobenius norm, exact `unfold`/`fold`, `mode_dot`/`multi_mode_dot`, general multi-axis `tensordot`, `outer_product`, `kronecker`, `khatri_rao` (`skip_matrix`), direct `mttkrp`, compressed-space `cp_norm`/`cp_inner`/`cp_mode_dot`/`cp_sort_components` & `tucker_norm`/`tucker_inner`/`tucker_mode_dot`, exact $O(R^3)$ Hungarian-matched `congruence_coefficient`, Householder `qr_thin`, QR-preconditioned One-Sided Jacobi `svd_thin`, `truncated_svd`, `sym_eigen`, and `solve_linear`.
- **CP / PARAFAC, Masked Tensor Completion & Non-Negative CP (`cp.mbt`)**: `parafac_als` (SVD and deterministic SplitMix64 initialization, regularized Gramian solves, `cp_normalize`, `cp_to_tensor`), missing-data EM-ALS `parafac_als_masked` (strict binary mask validation, observed-mean init, exact recovery of unseen entries), and `non_negative_parafac` via HALS (`>= 0.0`, failing closed on negative inputs).
- **Tucker HOSVD/HOOI & Non-Negative Tucker (`tucker.mbt`, `ntucker.mbt`)**: Exact Higher-Order SVD (`hosvd`), monotone Higher-Order Orthogonal Iteration (`tucker_hooi`) with orthonormal factors (`||U_k^T U_k - I||_F < 1e-14`), automatic energy-threshold rank selection (`tucker_energy_ranks`), and `non_negative_tucker` (HALS factor updates + adaptive-restart FISTA core solver, strictly `core >= 0` & `factors >= 0`).
- **Tensor-Train (`tt.mbt`)**: Exact Oseledets `tt_svd` (explicit rank caps and/or relative error budget $\varepsilon$), Oseledets Algorithm 2 `tt_round` in core space, and exact core-level `tt_norm`, `tt_inner`, `tt_add`, and `tt_scale` without exponential dense expansion.
- **Fail-Closed I/O, Audit Certificates & Visualization (`encoding.mbt`, `parser.mbt`, `diagnostics.mbt`, `svg.mbt`, `report.mbt`)**: Pure-MoonBit strict `Bytes` decoder (`UTF-8`, `UTF-8 BOM`, `UTF-16 LE BOM`, `UTF-16 BE BOM`, `16 MiB` cap), strict `.tns` & RFC 8259 `.json` parsers (rejecting duplicate directives/keys, shape-vs-nested-data conflicts, and lone surrogates while decoding valid surrogate pairs and canonicalizing scaled SI units on round-trip), independent fail-closed `audit_cp` / `audit_cp_masked` / `audit_tucker` / `audit_non_negative_tucker` / `audit_tt`, offline 3-panel SVG, and self-contained HTML5 dashboard.

---

## Architecture & Repository Layout

```text
Raw Bytes (UTF-8 / UTF-8 BOM / UTF-16 LE|BE BOM, <= 16 MiB)
   -> encoding.mbt (strict validator) -> parser.mbt (.tns / .json, unit & C/F scaling)
   -> tensor.mbt + linalg.mbt (unfold/fold, mode_dot, mttkrp, QR, One-Sided Jacobi SVD)
   -> Decompositions: cp.mbt (ALS/HALS) | tucker.mbt (HOSVD/HOOI) | tt.mbt (TT-SVD/Round)
   -> diagnostics.mbt (mode spectra & independent fail-closed audit certificates)
   -> svg.mbt + report.mbt (deterministic JSON v1, offline SVG & HTML5 dashboard)
   -> Entrypoints: cmd/{main,audit_suite,render_svg,render_html} | js/ -> tools/tensorly.cjs
```

| Path | Responsibility |
|---|---|
| `error.mbt`, `tensor.mbt`, `tenalg.mbt`, `linalg.mbt` | Fail-closed `TensorError`, N-D `Tensor`, `tensordot`, `outer_product`, compressed-space norms/inners, Hungarian `congruence_coefficient`, QR, One-Sided Jacobi SVD, eigensolver |
| `cp.mbt`, `tucker.mbt`, `ntucker.mbt`, `tt.mbt` | CP/PARAFAC ALS, Masked CP Completion, Non-Negative CP (HALS), Tucker HOSVD/HOOI, Non-Negative Tucker (HALS+FISTA), TT-SVD, TT-Rounding, core-space algebra |
| `encoding.mbt`, `parser.mbt`, `diagnostics.mbt` | Pure-MoonBit UTF-8/UTF-16 decoder, strict `.tns`/RFC 8259 `.json` parser, mode spectra, 5 independent `AuditCertificate` verifiers |
| `svg.mbt`, `report.mbt` | Deterministic cross-backend formatting, versioned JSON serializers, offline SVG & HTML5 renderers |
| `cmd/{main,audit_suite,render_svg,render_html}` | 4 runnable executables across `js`, `wasm-gc`, and `native` |
| `js/` & `tools/tensorly.cjs` | CJS `foreign_library` (`#export_name`) + thin Node CLI (13 subcommands, 16 MiB cap, `--stdin`, `--mask`, `--out --exclusive`) |
| `examples/` | 10 fixtures (rank-2 JSON, fluorescence EEM `V`/`mV`/`UTF-16LE` twins, 4-D field, sparse COO, Fortran `ORDER: F`, 20%-missing sensor array + mask, 12×10×8 hyperspectral cube) |
| `examples/public_consumer/` | Standalone external consumer verified against the real packaged ZIP on all 3 backends |
| `tensorly_test.mbt`, `v02_test.mbt`, `audit_tamper_test.mbt`, `README.mbt.md` | 97 tests × 3 backends (incl. 10 P0-5 tamper negative controls, 1D/2D/5D coverage, and 8 `mbt check` doc-tests) |
| `tools/*.py`, `verification/*.py` | Compiler floor, 10-mutant package gate, 44 CLI contract tests, benchmarks, NumPy/SciPy & TensorLy oracles |

---

## Quickstart (Build, Test & Run from Source)

> **Live Package & Green CI**: Published live on [mooncakes.io/docs/lixiaolongmao/tensorly](https://mooncakes.io/docs/lixiaolongmao/tensorly) (`moon add lixiaolongmao/tensorly@0.2.3`). Verified green on GitHub Actions [CI Run 52773211828](https://github.com/lixiaolongmao/moonbit-tensorly/actions/runs/52773211828) (`moonc >= 1.0.0-rc3`).

### Prerequisites
- MoonBit toolchain (**`moonc >= 1.0.0-rc3`**; verified on `moonc v1.0.0-rc3+59b6157b9`)
- Node.js `>= 20` (for JS backend & `tools/tensorly.cjs`)
- Python `>= 3.11` with `numpy` and `scipy` (for verification & benchmarks)

### Check, Test (Debug & Release) & Build Across All 3 Backends

```bash
python3 tools/check-moonc-version.py
moon fmt --check
moon info --target wasm-gc
moon check --target all --deny-warn
moon test --target js --deny-warn
moon test --target wasm-gc --deny-warn
moon test --target native --deny-warn
moon test --target js --release --deny-warn
moon test --target wasm-gc --release --deny-warn
moon test --target native --release --deny-warn
moon build --target js --release --deny-warn
moon build --target wasm-gc --release --deny-warn
moon build --target native --release --deny-warn
```

### Run Built-In Executables

```bash
moon run cmd/main --target wasm-gc
moon run cmd/audit_suite --target wasm-gc
moon run cmd/render_svg --target wasm-gc > diagnostics.svg
moon run cmd/render_html --target wasm-gc > dashboard.html
```

### Library Usage Example

See [examples/public_consumer/](examples/public_consumer/main.mbt) for a complete standalone consumer and [README.mbt.md](README.mbt.md) for 8 executable `mbt check` doc-tests:

```moonbit
// moon.pkg: import { "lixiaolongmao/tensorly" @tensorly }
match @tensorly.demo_fluorescence_document() {
  Ok(doc) => {
    let x = doc.tensor()
    match @tensorly.tucker_hooi(x, @tensorly.TuckerConfig::new([3, 3, 3])) {
      Ok(tuck) => {
        let cert = @tensorly.audit_tucker(x, tuck, 1.0e-10)
        println("certified=" + cert.certified().to_string())
      }
      Err(e) => println(e.message())
    }
  }
  Err(e) => println(e.message())
}
```

---

## Public MoonBit API Reference

All fallible entrypoints return `Result[T, TensorError]` with stable `code()` and 1-based line-numbered `message()`.

### Core Tensor & Numerical Linear Algebra (`tensor.mbt`, `linalg.mbt`)

| Symbol | Purpose |
|---|---|
| `Tensor::from_array`, `zeros`, `ones`, `full`, `eye`, `matrix`, `vector` | Validated N-D dense C-order constructors (rejects empty/non-positive dims & NaN/Inf) |
| `ndim`, `size`, `shape`, `dim`, `strides`, `to_array`, `get`, `get_flat`, `get_mat`, `with_value` | Immutable accessors & copy-on-write element update |
| `reshape`, `transpose_2d`, `permute`, `add`, `sub`, `scale`, `hadamard` | Shape transforms & element-wise arithmetic |
| `frobenius_norm`, `inner_product`, `relative_error`, `max_abs`, `min_value` | Overflow-safe norms & relative Frobenius distance |
| `unfold`, `fold`, `mode_dot`, `multi_mode_dot`, `tensordot`, `outer_product`, `matmul`, `matmul_at_b`, `matmul_a_bt` | Exact TensorLy C-order mode matricization, $n$-mode & general multi-axis contractions |
| `kronecker`, `khatri_rao`, `mttkrp`, `congruence_coefficient` | Kronecker, column-wise Khatri-Rao (`skip_matrix`), direct MTTKRP, exact Hungarian-matched Tucker congruence |
| `qr_thin`, `svd_thin`, `truncated_svd`, `sym_eigen`, `solve_linear`, `solve_regularized_or_pinv`, `orthogonality_defect` | Pure-MoonBit Householder QR, One-Sided Jacobi SVD, symmetric eigensolver, pivoted LU + SVD pinv |

### Multi-Way Decompositions (`cp.mbt`, `tucker.mbt`, `ntucker.mbt`, `tt.mbt`, `tenalg.mbt`)

| Symbol | Purpose |
|---|---|
| `CpConfig::new(rank)` + `with_init`, `with_max_iter`, `with_tol`, `with_ridge`, `with_normalize` | Configuration builder (`SvdInit` or `DeterministicInit(seed)`) |
| `parafac_als`, `parafac_als_masked`, `non_negative_parafac`, `cp_to_tensor`, `cp_normalize`, `cp_sort_components`, `cp_norm`, `cp_inner`, `cp_mode_dot`, `cp_compression_ratio`, `CpTensor::from_parts` | CP/PARAFAC ALS, Masked Tensor Completion, Non-Negative CP (HALS), Kruskal-space algebra & canonical sorting |
| `TuckerConfig::new(ranks)`, `NonNegativeTuckerConfig::new(ranks)` + builders | Configuration builders for HOSVD/HOOI and Non-Negative Tucker |
| `hosvd`, `tucker_hooi`, `non_negative_tucker`, `tucker_energy_ranks`, `tucker_to_tensor`, `tucker_norm`, `tucker_inner`, `tucker_mode_dot`, `tucker_compression_ratio`, `TuckerTensor::from_parts` | Exact HOSVD, HOOI, HALS+FISTA Non-Negative Tucker, and core-space algebra |
| `tt_svd`, `tt_round`, `tt_to_tensor`, `tt_norm`, `tt_inner`, `tt_add`, `tt_scale`, `tt_relative_distance`, `tt_compression_ratio`, `TtTensor::from_parts` | Oseledets TT-SVD, TT-Rounding, and core-space algebra without dense expansion |

### Strict I/O, Audit Certificates & Reporting (`encoding.mbt`, `parser.mbt`, `diagnostics.mbt`, `svg.mbt`, `report.mbt`)

| Symbol | Purpose |
|---|---|
| `decode_text_bytes`, `decode_text_bytes_with_encoding`, `encode_utf8_bytes`, `encode_utf16_bom_bytes` | Strict pure-MoonBit UTF-8/UTF-16 BOM codec (`max_input_bytes = 16 MiB`) |
| `parse_tensor_bytes`, `parse_tensor_auto`, `parse_tensor_text`, `parse_tensor_json`, `serialize_tensor_text`, `serialize_tensor_json` | Fail-closed `.tns` & RFC 8259 `.json` codecs honoring unit scale, C/F order, COO inputs & SI unit canonicalization |
| `compute_mode_spectra`, `audit_cp`, `audit_cp_masked`, `audit_tucker`, `audit_non_negative_tucker`, `audit_tt` | Mode singular-value spectra & 5 independent fail-closed `AuditCertificate` verifiers |
| `render_decomposition_svg`, `render_audit_html`, `format_fixed`, `format_sci` | Deterministic offline SVG, HTML5 audit dashboard & cross-backend float formatting |

---

## CLI Reference (`tools/tensorly.cjs`)

`tools/tensorly.cjs` loads `_build/js/release/build/js/js.js` and passes raw `Uint8Array` bytes straight into MoonBit's `parse_tensor_bytes` (zero encoding coercion or numerical computation in Node.js).

```bash
# Inspect metadata & mode singular-value spectra (UTF-8 / UTF-16 LE BOM / JSON / COO / Fortran)
node tools/tensorly.cjs info examples/fluorescence_eems_utf16le.tns

# Mode-n C-order matricization
node tools/tensorly.cjs unfold examples/rank2_3d_exact.json --mode 1

# CP-ALS (SVD or deterministic seeded init) & Non-Negative CP (HALS)
node tools/tensorly.cjs cp examples/rank2_3d_exact.json --rank 2 --init svd --max-iter 200 --tol 1e-12
node tools/tensorly.cjs ncp examples/fluorescence_eems_v.tns --rank 3 --max-iter 300 --tol 1e-9

# Tucker HOSVD, HOOI & Non-Negative Tucker (HALS+FISTA)
node tools/tensorly.cjs tucker examples/spatiotemporal_4d.json --ranks 2,2,2,2 --hosvd
node tools/tensorly.cjs tucker examples/hyperspectral_cube_3d.tns --ranks 3,3,3 --hooi --tol 1e-12
node tools/tensorly.cjs ntucker examples/hyperspectral_cube_3d.tns --ranks 3,3,3 --max-iter 400 --tol 1e-9

# Missing-data Masked CP-ALS Tensor Completion (20% unobserved sensor array)
node tools/tensorly.cjs complete examples/sensor_masked_3d.json --mask examples/sensor_mask_3d.json --rank 2 --max-iter 400 --tol 1e-12

# Tensor-Train TT-SVD & core-space TT-Rounding
node tools/tensorly.cjs tt examples/spatiotemporal_4d.json --tol 0.05
node tools/tensorly.cjs tt-round examples/fluorescence_eems_v.tns --ranks 1,3,3,1 --tol 1e-12

# Independent CI audit gate & physical-space diff (V vs mV unit invariance)
node tools/tensorly.cjs audit examples/fluorescence_eems_v.tns --method all --rank 3 --max-error 1e-6
node tools/tensorly.cjs diff examples/fluorescence_eems_v.tns examples/fluorescence_eems_mv.tns --tol 1e-13

# Offline SVG & HTML5 dashboard with atomic --out and collision-safe --exclusive
node tools/tensorly.cjs render-svg examples/fluorescence_eems_v.tns --rank 3 --out report.svg --exclusive
node tools/tensorly.cjs render-html examples/fluorescence_eems_v.tns --rank 3 --out report.html --exclusive

# Streaming raw bytes via --stdin (16 MiB fail-closed cap)
cat examples/rank2_3d_exact.json | node tools/tensorly.cjs info --stdin
```

- **Schema & Exit Codes**: JSON responses emit `"schema": "lixiaolongmao.tensorly.v1"`. Exit `0` = success / certified / diff passed; Exit `2` = CLI arg, I/O, `> 16 MiB`, encoding/BOM/NUL/surrogate, parse, or `--exclusive` collision error; Exit `3` = audit failure (`certified: false`) or `diff` threshold exceeded.
- **Fail-Closed Formats**: `.tns` enforces `# SHAPE:`, `# UNITS:` (`V`/`mV`/`uV`/`kV`/`m`/`cm`/`mm`/`um`/`km`/`in`/`Pa`/`kPa`/`MPa`/`dimensionless`), `# SCALE:`, `# ORDER: C|F`, `# FORMAT: dense|coo` (rejecting unknown directives or unrecognized units without explicit `# SCALE:` with 1-based line numbers). `.json` accepts structured objects (`format: "tensorly-v1"`) or rectangular nested numeric arrays.

---

## Verified Numerical Accuracy & Release Benchmarks

Full breakdowns and out-of-spec Non-Goals are documented in [VALIDATION.md](VALIDATION.md).

### Independent Python 3.13.9 + NumPy 2.5.1 / SciPy 1.18.1 Oracle (`verification/verify_oracle.py`)

| Verification Check | Measured Error / Drift | Threshold |
|---|---|---|
| C-order `unfold` vs NumPy (all 3 modes) | **`0.000e+00`** | `< 1e-11` |
| 4-D mode singular values vs SciPy SVD | **`4.827e-13`** | `< 1e-11` |
| 4-D Tucker HOSVD core norm vs SciPy | **`4.619e-13`** | `< 1e-11` |
| 4-D Tucker HOOI core norm vs Python HOOI | **`4.476e-13`** | `< 1e-10` |
| CP-ALS rank-2 independent NumPy reconstruction | **`1.149e-12`** | `< 1e-10` |
| Non-Negative CP (HALS) EEM NumPy reconstruction | **`8.504e-11`** | `< 1e-6` |
| Non-Negative Tucker (HALS+FISTA) 12×10×8 hyperspectral cube | **`2.204e-04`** (`1.255e-13` norm) | `< 1e-3` |
| Masked CP-ALS held-out recovery (16/80 unseen entries) | **`1.780e-12`** (`2.886e-14` norm) | `< 1e-8` |
| 4-D TT-SVD error drift / core `tt_norm` drift | **`2.072e-13`** / **`4.743e-13`** | `< 1e-11` |
| Unit-scaling invariance (`V` vs `mV`) | **`7.918e-17`** | `< 1e-13` |
| Encoding invariance (UTF-8 vs UTF-16 LE BOM + CRLF) | **`0.000e+00`** | `< 1e-15` |
| Fortran `ORDER: F` vs NumPy | **`0.000e+00`** | `< 1e-12` |
| 3-backend stdout parity (`js == wasm-gc == native`) | **Byte-identical** | Exact |

### 5-Run Median Release Timings (`tools/bench_perf.py`)

Measured on `moonc v1.0.0-rc3+59b6157b9` (1 warmup + 5 timed Release runs, full process wall-clock):

| Workload | Native (ms) | Wasm-GC (ms) | JS / Node (ms) |
|---|---:|---:|---:|
| `cmd/main` (CP-ALS + NCP + Congruence + Masked CP + Tucker HOOI + Non-Negative Tucker + TT-SVD + TT-Round + Audits) | **64.06** | **65.39** | **142.00** |
| `cmd/audit_suite` (Positive Audits + NTucker Audit + Tamper Controls + UTF-16LE Round-Trip) | **60.57** | **63.14** | **128.56** |

---

## Fail-Closed Safety, Verification & Licensing

- **Zero Static Safety Violations & Zero Platform `@math.` Transcendental Drift** across all non-test `.mbt` files: **0** `.unwrap()`, **0** `panic()`, **0** `abort()`, **0** `todo()`, **0** `Err(_) => ()`, **0** `_ => ()`, **0** `@math.` calls (`moon.pkg` has zero imports).
- **97 / 97 MoonBit Tests × 3 Backends** (`--deny-warn`), including **10 P0-5 negative-control tamper tests** (`audit_tamper_test.mbt`), **1-D/2-D/4-D/5-D** arbitrary-order & public-API guard tests (`v02_test.mbt`), plus **8 `README.mbt.md` `mbt check` doc-tests**.
- **44 / 44 CLI Contract Tests** (`tools/ci-consumers.py`), **10 / 10 Adversarial ZIP Mutants Rejected** (`tools/ci-package.py`), and **3-Backend Public Consumer Parity** (`tools/ci-public-consumer.py`).
- **License & Provenance**: Verbatim OSI **Apache-2.0** ([LICENSE](LICENSE), SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`); verbatim upstream TensorLy BSD-3-Clause license text & non-endorsement attribution in [NOTICE](NOTICE); 3-tier fixture & literature provenance in [SOURCES.md](SOURCES.md); full verification & non-goals in [VALIDATION.md](VALIDATION.md); 1-page proposal in [PROPOSAL.md](PROPOSAL.md).
