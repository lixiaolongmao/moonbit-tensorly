# moonbit-tensorly (`moonport/tensorly`)

**Clean-room pure MoonBit multi-way tensor decomposition & multilinear algebra library** inspired by [TensorLy](https://github.com/tensorly/tensorly) (BSD-3-Clause), engineered for zero-dependency execution across **`js`**, **`wasm-gc`**, and **`native`** targets on MoonBit 1.0 (`moonc >= 1.0.0-rc1`, verified on `moonc v1.0.0-rc3+59b6157b9`).

`moonport/tensorly` implements arbitrary-order N-D dense tensors, exact mode unfolding/folding and `mode_dot` products, high-precision pure-MoonBit linear algebra (QR-preconditioned One-Sided Hestenes-Jacobi SVD, Householder QR, symmetric Jacobi eigensolver, pivoted linear solver with SVD pseudoinverse fallback), **CP / PARAFAC ALS**, **Non-Negative CP (HALS)**, **Tucker HOSVD & HOOI**, **Tensor-Train (TT-SVD, Oseledets TT-Rounding, core-space `tt_norm` / `tt_inner` / `tt_add`)**, fail-closed UTF-8/UTF-16 byte parsing with physical unit-scaling invariance, independent mathematical audit certificates, and offline SVG/HTML5 reporting.

---

## Table of Contents

1. [Key Capabilities](#key-capabilities)
2. [Architecture & Repository Layout](#architecture--repository-layout)
3. [Quickstart (Build, Test & Run from Source)](#quickstart-build-test--run-from-source)
4. [Public MoonBit API Reference](#public-moonbit-api-reference)
5. [CLI Reference (`tools/tensorly.cjs`)](#cli-reference-toolstensorlycjs)
6. [Tensor Text (`.tns`) & JSON Formats](#tensor-text-tns--json-formats)
7. [Verified Numerical Accuracy & Release Benchmarks](#verified-numerical-accuracy--release-benchmarks)
8. [Fail-Closed Safety & Independent Audit Guarantees](#fail-closed-safety--independent-audit-guarantees)
9. [Verification, Packaging & Licensing](#verification-packaging--licensing)

---

## Key Capabilities

- **General N-D Multilinear Core (`tensor.mbt`, `linalg.mbt`)**:
  - Arbitrary-order dense row-major (C-order) `Tensor` with validated strides, finite-value enforcement, overflow-safe Frobenius norm, axis permutation, Hadamard product, and inner product.
  - Exact TensorLy C-order `unfold(tensor, mode)` / `fold(matrix, mode, shape)`, `mode_dot` (2-D matrix & 1-D vector contraction), `multi_mode_dot` (with optional transpose), `kronecker`, `khatri_rao` (with `skip_matrix`), and direct memory-efficient `mttkrp`.
  - Pure-MoonBit **One-Sided Jacobi SVD** (with thin Householder QR preconditioning and re-orthogonalized Modified Gram-Schmidt nullspace completion) resolving singular values down to `1e-11 * s_0` without squaring condition numbers, plus `qr_thin`, `sym_eigen`, `truncated_svd`, and `solve_linear`.
- **Multi-Way Tensor Decompositions (`cp.mbt`, `tucker.mbt`, `tt.mbt`)**:
  - **CP / PARAFAC (`parafac_als`)**: SVD and deterministic SplitMix64 initialization, regularized Gramian solves with SVD pseudoinverse fallback, column norm rebalancing, `cp_normalize`, and `cp_to_tensor`.
  - **Non-Negative CP (`non_negative_parafac`)**: Exact Hierarchical Alternating Least Squares (HALS) enforcing non-negative weights and factors (`>= 0.0`) and failing closed on negative input tensors.
  - **Tucker (`hosvd`, `tucker_hooi`, `tucker_energy_ranks`)**: Exact Higher-Order SVD and monotone Higher-Order Orthogonal Iteration with strictly orthonormal factor matrices (`||U_k^T U_k - I||_F < 1e-14`), automatic energy-threshold rank selection, and exact `tucker_to_tensor`.
  - **Tensor-Train (`tt_svd`, `tt_round`, `tt_norm`, `tt_inner`, `tt_add`, `tt_scale`)**: Exact Oseledets TT-SVD with rank caps and/or relative tolerance $\varepsilon$ (`||X - X_hat||_F <= eps * ||X||_F`), right-to-left QR orthogonalization, core-space inner products and norms without dense expansion, and Oseledets Algorithm 2 TT-Rounding.
- **Fail-Closed I/O, Unit/Encoding Invariance & Diagnostics (`encoding.mbt`, `parser.mbt`, `diagnostics.mbt`, `svg.mbt`, `report.mbt`)**:
  - Pure-MoonBit strict byte decoder (`decode_text_bytes`, `parse_tensor_bytes`) supporting **UTF-8**, **UTF-8 BOM**, **UTF-16 LE BOM**, and **UTF-16 BE BOM** with a `16 MiB` (`max_input_bytes`) cap; fails closed on invalid/overlong UTF-8, lone surrogates, truncated odd-length UTF-16, and NUL bytes.
  - Physical unit scaling (`# UNITS: V|mV|uV|m|cm|mm|in`, `# SCALE:`), C/Fortran order (`# ORDER: C|F`), dense/COO sparse formats (`# FORMAT: dense|coo`), Fortran `D` exponents, and strict JSON objects/nested arrays.
  - Independent fail-closed auditors (`audit_cp`, `audit_tucker`, `audit_tt`) verifying residuals, claim consistency, factor orthogonality, Parseval/Pythagorean projection energy conservation, non-negativity, and TT core-vs-dense norm parity.
  - Offline 3-panel SVG visualization (`render_decomposition_svg`) and self-contained HTML5 audit dashboard (`render_audit_html`).

---

## Architecture & Repository Layout

```text
+-----------------------------------------------------------------------------+
|  Input Bytes (UTF-8 / UTF-8 BOM / UTF-16 LE BOM / UTF-16 BE BOM, <=16 MiB)  |
|        encoding.mbt (strict byte validation) -> parser.mbt (.tns / .json)   |
+-------------------------------------+---------------------------------------+
                                      | canonical physical C-order Tensor
                                      v
+-----------------------------------------------------------------------------+
|  Multilinear Core & Linear Algebra (tensor.mbt, linalg.mbt, error.mbt)      |
|  unfold/fold | mode_dot/multi_mode_dot | kronecker/khatri_rao/mttkrp        |
|  qr_thin (Householder) | svd_thin (QR + One-Sided Jacobi) | sym_eigen       |
+-----------------+-------------------+-------------------+-------------------+
                  |                   |                   |
                  v                   v                   v
        +-----------------+ +-------------------+ +--------------------+
        |     cp.mbt      | |    tucker.mbt     | |       tt.mbt       |
        |  parafac_als    | |  hosvd            | |  tt_svd            |
        |  non_negative_  | |  tucker_hooi      | |  tt_round          |
        |    parafac      | |  tucker_energy_   | |  tt_norm / tt_inner|
        |  cp_normalize   | |    ranks          | |  tt_add / tt_scale |
        +--------+--------+ +---------+---------+ +----------+---------+
                 |                    |                      |
                 +--------------------+----------------------+
                                      v
+-----------------------------------------------------------------------------+
|  Independent Fail-Closed Audit & Offline Visualization                      |
|  diagnostics.mbt (audit_cp / audit_tucker / audit_tt / compute_mode_spectra)|
|  svg.mbt (3-panel scree/convergence/benchmark SVG)                          |
|  report.mbt (deterministic JSON schema v1 & offline HTML5 audit dashboard)  |
+-------------------------------------+---------------------------------------+
                                      |
          +---------------------------+---------------------------+
          v                           v                           v
   cmd/{main,audit_suite,      js/ (CJS foreign_library)     examples/public_consumer
   render_svg,render_html}     -> tools/tensorly.cjs (CLI)   (standalone 3-backend app)
```

| Path | Role |
|---|---|
| `error.mbt`, `tensor.mbt`, `linalg.mbt` | Fail-closed `TensorError`, N-D `Tensor`, multilinear primitives, Householder QR, One-Sided Jacobi SVD, symmetric eigensolver, pivoted linear solver |
| `cp.mbt`, `tucker.mbt`, `tt.mbt` | CP/PARAFAC ALS, Non-Negative CP (HALS), Tucker HOSVD & HOOI, Tensor-Train TT-SVD, TT-Rounding, core-space norm/inner/addition |
| `encoding.mbt`, `parser.mbt`, `diagnostics.mbt` | Pure-MoonBit UTF-8/UTF-16 BOM decoder, `.tns`/`.json` parser, mode spectra, independent `AuditCertificate` checks |
| `svg.mbt`, `report.mbt` | Deterministic cross-backend formatting, versioned JSON serializers, offline SVG & HTML5 dashboard renderers |
| `cmd/main`, `cmd/audit_suite`, `cmd/render_svg`, `cmd/render_html` | 4 runnable MoonBit executables targeting `js`, `wasm-gc`, and `native` |
| `js/` & `tools/tensorly.cjs` | MoonBit JS CJS foreign library (`#export_name`) and thin Node.js CLI wrapper (11 subcommands, 16 MiB cap, `--stdin`, `--out --exclusive`) |
| `examples/` | 7 fixtures covering exact rank-2 JSON, fluorescence EEM (`V`, `mV` unit twin, UTF-16 LE BOM twin), 4-D field, sparse COO, and Fortran `ORDER: F` |
| `examples/public_consumer/` | Standalone external MoonBit consumer compiled against the packaged library across all 3 backends |
| `tensorly_test.mbt`, `audit_tamper_test.mbt`, `README.mbt.md` | 77 MoonBit tests × 3 backends (including 6 P0-5 tamper negative controls and 6 executable `mbt check` doc-tests) |
| `tools/*.py` & `verification/*.py` | Compiler floor check, 9-mutant package gate, 34 CLI contract tests, 3-backend Release benchmark, independent NumPy/SciPy & upstream TensorLy oracles |

---

## Quickstart (Build, Test & Run from Source)

> **Publication Status Note**: This repository is currently in pre-publication hackathon review (`moonport/tensorly@0.1.0`). Use local source / `moon.work` workspace builds below until live `mooncakes.io` publication completes.

### Prerequisites
- MoonBit toolchain with `moonc >= 1.0.0-rc1` (verified on `moonc v1.0.0-rc3+59b6157b9`)
- Node.js `>= 20` (for JS backend & `tools/tensorly.cjs`)
- Python `>= 3.11` with `numpy` and `scipy` (for verification scripts & oracle)

### Verify Toolchain, Format, Type-Check & 3-Backend Tests

```bash
python3 tools/check-moonc-version.py
moon fmt --check
moon info --target wasm-gc
moon check --target all --deny-warn
moon test --target js --deny-warn
moon test --target wasm-gc --deny-warn
moon test --target native --deny-warn
```

### Build Release Binaries & Run Built-In Executables

```bash
moon build --target js --release --deny-warn
moon build --target wasm-gc --release --deny-warn
moon build --target native --release --deny-warn

moon run cmd/main --target wasm-gc
moon run cmd/audit_suite --target wasm-gc
moon run cmd/render_svg --target wasm-gc > diagnostics.svg
moon run cmd/render_html --target wasm-gc > dashboard.html
```

### Using `moonport/tensorly` in Another MoonBit Project

Add `moonport/tensorly@0.1.0` to your `moon.mod` alongside a `moon.work` pointing at your local checkout (see `examples/public_consumer/` for a complete 3-backend working template):

```moonbit
// moon.pkg
import {
  "moonport/tensorly" @tensorly,
}
```

```moonbit
let doc = @tensorly.demo_fluorescence_document()
match doc {
  Ok(d) => {
    let x = d.tensor()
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

Executable doc-tests for every core workflow live in [README.mbt.md](README.mbt.md) and are executed automatically by `moon test`.

---

## Public MoonBit API Reference

All fallible APIs return `Result[T, TensorError]` with structured error codes (`TensorError::code()`) and diagnostics (`TensorError::message()`).

### Core Tensor & Multilinear Algebra (`tensor.mbt`, `linalg.mbt`)

| Symbol | Description |
|---|---|
| `Tensor::from_array(shape, data)` | Validated N-D C-order tensor constructor (rejects empty/non-positive dims, length mismatch, NaN/Inf) |
| `Tensor::zeros`, `ones`, `full`, `eye`, `matrix`, `vector` | Convenience tensor constructors |
| `ndim`, `size`, `shape`, `dim`, `strides`, `to_array`, `get`, `get_flat`, `get_mat`, `with_value` | Safe immutable accessors and copy-on-write update |
| `reshape`, `transpose_2d`, `permute`, `add`, `sub`, `scale`, `hadamard` | Shape & element-wise tensor algebra |
| `frobenius_norm`, `inner_product`, `relative_error`, `max_abs`, `min_value` | Overflow-safe norms and distances |
| `unfold(tensor, mode)` / `fold(matrix, mode, shape)` | Exact TensorLy C-order mode-`n` matricization and inverse folding |
| `mode_dot(tensor, mat_or_vec, mode)` / `multi_mode_dot(tensor, mats, modes, transpose)` | Exact $n$-mode product and chained contraction |
| `matmul`, `matmul_at_b`, `matmul_a_bt`, `kronecker`, `khatri_rao`, `mttkrp` | Matrix products, Kronecker, column-wise Khatri-Rao (`skip_matrix`), direct MTTKRP |
| `qr_thin`, `svd_thin`, `truncated_svd`, `sym_eigen`, `solve_linear`, `solve_regularized_or_pinv`, `orthogonality_defect` | Pure-MoonBit high-precision numerical linear algebra kernels |

### Multi-Way Decompositions (`cp.mbt`, `tucker.mbt`, `tt.mbt`)

| Symbol | Description |
|---|---|
| `CpConfig::new(rank)` + `with_init`, `with_max_iter`, `with_tol`, `with_ridge`, `with_normalize` | Configuration builder for CP / PARAFAC (`SvdInit` or `DeterministicInit(seed)`) |
| `parafac_als(tensor, config)` | Alternating Least Squares CP decomposition |
| `non_negative_parafac(tensor, config)` | Non-Negative CP via HALS (fails closed on negative inputs) |
| `cp_to_tensor`, `cp_normalize`, `cp_compression_ratio`, `CpTensor::from_parts` | Kruskal tensor reconstruction, normalization, compression ratio, and explicit construction |
| `TuckerConfig::new(ranks)` + `with_max_iter`, `with_tol`, `with_hooi` | Configuration builder for Tucker HOSVD / HOOI |
| `hosvd(tensor, ranks)` / `tucker_hooi(tensor, config)` | Exact HOSVD and iterative HOOI with orthonormal factors |
| `tucker_energy_ranks(tensor, energy_threshold)` | Mode-wise singular-value squared-energy rank selector |
| `tucker_to_tensor`, `tucker_compression_ratio`, `TuckerTensor::from_parts` | Tucker reconstruction, compression ratio, and explicit construction |
| `tt_svd(tensor, max_ranks, rel_tol)` | Exact Oseledets TT-SVD with rank bounds and/or relative error budget $\varepsilon$ |
| `tt_round(tt, max_ranks, rel_tol)` | Oseledets Algorithm 2 TT-Rounding directly in core space |
| `tt_to_tensor`, `tt_norm`, `tt_inner`, `tt_add`, `tt_scale`, `tt_relative_distance`, `tt_compression_ratio`, `TtTensor::from_parts` | Full Tensor-Train algebra without exponential dense expansion |

### Strict I/O, Audit Certificates & Reporting (`encoding.mbt`, `parser.mbt`, `diagnostics.mbt`, `svg.mbt`, `report.mbt`)

| Symbol | Description |
|---|---|
| `decode_text_bytes(raw)` / `decode_text_bytes_with_encoding(raw)` | Pure-MoonBit strict UTF-8 / UTF-8 BOM / UTF-16 LE BOM / UTF-16 BE BOM decoder (`<= 16 MiB`) |
| `encode_utf8_bytes`, `encode_utf16_bom_bytes` | Strict byte encoders with optional BOM |
| `parse_tensor_bytes`, `parse_tensor_auto`, `parse_tensor_text`, `parse_tensor_json` | Fail-closed parsers honoring `# UNITS:`, `# SCALE:`, `# ORDER: C|F`, `# FORMAT: dense|coo` |
| `serialize_tensor_text`, `serialize_tensor_json` | Canonical C-order `.tns` and `.json` serializers |
| `compute_mode_spectra(tensor)` | Per-mode singular values, cumulative variance ratios, and numerical ranks |
| `audit_cp`, `audit_tucker`, `audit_tt` | Independent fail-closed `AuditCertificate` verifiers |
| `render_decomposition_svg`, `render_audit_html` | Zero-dependency offline SVG & HTML5 dashboard generators |

---

## CLI Reference (`tools/tensorly.cjs`)

`tools/tensorly.cjs` wraps the compiled MoonBit JS CJS library (`_build/js/release/build/js/js.js`). Raw file or `--stdin` bytes are passed directly as `Uint8Array` into MoonBit's `parse_tensor_bytes` — Node.js never coerces text encodings or performs numerical decomposition.

### Subcommands (11 Total)

```bash
# 1. Inspect metadata, norms, and mode singular-value spectra (JSON or .tns, UTF-8 or UTF-16 BOM)
node tools/tensorly.cjs info examples/fluorescence_eems_utf16le.tns

# 2. Mode-n C-order matricization
node tools/tensorly.cjs unfold examples/rank2_3d_exact.json --mode 1

# 3. CP / PARAFAC ALS (SVD or deterministic seeded init)
node tools/tensorly.cjs cp examples/rank2_3d_exact.json --rank 2 --init svd --max-iter 200 --tol 1e-12
node tools/tensorly.cjs cp examples/rank2_3d_exact.json --rank 2 --init det --seed 77 --tol 1e-12

# 4. Non-Negative CP (HALS)
node tools/tensorly.cjs ncp examples/fluorescence_eems_v.tns --rank 3 --max-iter 300 --tol 1e-9

# 5. Tucker HOSVD & HOOI
node tools/tensorly.cjs tucker examples/spatiotemporal_4d.json --ranks 2,2,2,2 --hosvd
node tools/tensorly.cjs tucker examples/spatiotemporal_4d.json --ranks 2,2,2,2 --hooi --tol 1e-12

# 6. Tensor-Train TT-SVD & core-space TT-Rounding
node tools/tensorly.cjs tt examples/spatiotemporal_4d.json --tol 0.05
node tools/tensorly.cjs tt-round examples/fluorescence_eems_v.tns --ranks 1,3,3,1 --tol 1e-12

# 7. Independent CI audit gate (exit 0 certified, exit 3 gate failure)
node tools/tensorly.cjs audit examples/fluorescence_eems_v.tns --method all --rank 3 --max-error 1e-6

# 8. Physical-space tensor diff (verifies V vs mV unit scaling & UTF-16LE encoding invariance)
node tools/tensorly.cjs diff examples/fluorescence_eems_v.tns examples/fluorescence_eems_mv.tns --tol 1e-13

# 9. Offline SVG & HTML5 dashboard with atomic --out and collision-safe --exclusive
node tools/tensorly.cjs render-svg examples/fluorescence_eems_v.tns --rank 3 --out report.svg --exclusive
node tools/tensorly.cjs render-html examples/fluorescence_eems_v.tns --rank 3 --out report.html --exclusive

# 10. Streaming raw bytes via --stdin (16 MiB cap enforced)
cat examples/rank2_3d_exact.json | node tools/tensorly.cjs info --stdin
```

### Deterministic Exit Codes & Schema

- **JSON Schema**: All structured JSON responses include `"schema": "moonport.tensorly.v1"`.
- **Exit `0`**: Command succeeded / audit `certified: true` / `diff` within tolerance.
- **Exit `2`**: CLI argument error, I/O error, `> 16 MiB` size limit exceeded, encoding/BOM/NUL/surrogate error, parse error, or `--out --exclusive` file collision.
- **Exit `3`**: Independent audit gate failed (`certified: false`) or `diff` exceeded `--tol`.

---

## Tensor Text (`.tns`) & JSON Formats

### Structured Tensor Text (`.tns`)

```text
# TENSORLY-V1
# NAME: fluorescence_eems_mv
# UNITS: mV
# SCALE: 0.001
# ORDER: C
# FORMAT: dense
# SHAPE: 6, 5, 4
...
```

- Supported directives: `# NAME:`, `# VERSION:`, `# SHAPE:` (required), `# UNITS:` (`V`, `mV`, `uV`, `kV`, `m`, `cm`, `mm`, `um`, `km`, `in`, `Pa`, `kPa`, `MPa`, `dimensionless`), `# SCALE:` (positive finite multiplier), `# ORDER: C|F`, `# FORMAT: dense|coo`.
- **Fail-Closed Rule**: Unknown `# KEY: VALUE` directives and unrecognized `# UNITS:` without an explicit `# SCALE:` are rejected with a 1-based line number (`PARSE_ERROR`).

### JSON Format (`.json`)

Accepts either a structured object (`{"format": "tensorly-v1", "name": "...", "shape": [...], "units": "...", "scale": 1.0, "order": "C", "data": [...]}`) or a rectangular nested numeric array (`[[[1, 2], [3, 4]], ...]`). Unknown keys, ragged arrays, NUL/surrogate escapes, and trailing tokens fail closed.

---

## Verified Numerical Accuracy & Release Benchmarks

Full methodology and per-test breakdowns are recorded in [VALIDATION.md](VALIDATION.md).

### Independent Python 3 + NumPy 2.5.1 / SciPy 1.18.1 Oracle (`verification/verify_oracle.py`)

| Check | Measured Drift / Error | Threshold |
|---|---|---|
| C-order `unfold` vs NumPy (all 3 modes) | **`0.000e+00`** | `< 1e-11` |
| 4-D mode singular values vs SciPy SVD | **`4.827e-13`** | `< 1e-11` |
| 4-D Tucker HOSVD core norm vs SciPy | **`4.619e-13`** | `< 1e-11` |
| 4-D Tucker HOOI core norm vs Python HOOI | **`4.476e-13`** | `< 1e-10` |
| CP-ALS rank-2 NumPy reconstruction error | **`1.149e-12`** | `< 1e-10` |
| Non-Negative CP (HALS) EEM NumPy reconstruction error | **`8.504e-11`** | `< 1e-6` |
| 4-D TT-SVD error drift / core `tt_norm` drift | **`2.072e-13`** / **`4.743e-13`** | `< 1e-11` |
| Unit-scaling invariance (`V` vs `mV`) | **`2.198e-16`** | `< 1e-13` |
| Encoding invariance (UTF-8 vs UTF-16 LE BOM + CRLF) | **`0.000e+00`** | `< 1e-15` |
| Fortran `ORDER: F` vs NumPy | **`0.000e+00`** | `< 1e-12` |
| 3-backend stdout parity (`js == wasm-gc == native`) | **Byte-identical** | Exact |

### 5-Run Median Release Timings (`tools/bench_perf.py`)

Measured on `moonc v1.0.0-rc3+59b6157b9` (1 warmup + 5 timed Release runs, full process wall-clock):

| Workload | Native (ms) | Wasm-GC (ms) | JS / Node (ms) |
|---|---:|---:|---:|
| `cmd/main` (CP-ALS + NCP + Tucker HOOI + TT-SVD + TT-Round + Audits) | **16.70** | **36.58** | **81.34** |
| `cmd/audit_suite` (Positive Audits + Tamper Controls + UTF-16LE Round-Trip) | **13.78** | **35.05** | **83.32** |

---

## Fail-Closed Safety & Independent Audit Guarantees

- **Zero Static Safety Violations** across all non-test `.mbt` files: **0** `.unwrap()`, **0** `panic()`, **0** `abort()`, **0** `todo()`, **0** `Err(_) => ()`, **0** `_ => ()`.
- **6 P0-5 Negative-Control Tamper Tests** (`audit_tamper_test.mbt`): Explicitly inject forged `final_error` claims, single-entry CP factor perturbations, subtle negative NCP entries (`-0.002`), subtle Tucker core scaling (`1.015x` with matching fake claimed error caught via Pythagorean projection energy conservation), non-orthogonal Tucker factors (`+0.01`), and TT core perturbations — all **6 / 6** fail closed (`certified = false`).
- **34 / 34 CLI Contract Tests** (`tools/ci-consumers.py`) and **9 / 9 Adversarial ZIP Mutants Rejected** (`tools/ci-package.py`).

---

## Verification, Packaging & Licensing

Run the complete local verification stack:

```bash
python3 tools/check-moonc-version.py
moon fmt --check
moon check --target all --deny-warn
moon test --target js --deny-warn
moon test --target wasm-gc --deny-warn
moon test --target native --deny-warn
python3 tools/ci-package.py
python3 tools/ci-consumers.py
python3 tools/ci-public-consumer.py
python3 verification/verify_oracle.py
python3 tools/bench_perf.py
```

- **License**: Verbatim OSI **Apache-2.0** ([LICENSE](LICENSE), SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`).
- **Attribution & Provenance**: Upstream TensorLy (BSD-3-Clause) attribution is preserved in [NOTICE](NOTICE); complete 3-tier fixture and literature provenance is documented in [SOURCES.md](SOURCES.md); detailed verification tables and non-goals are in [VALIDATION.md](VALIDATION.md); 1-page hackathon proposal is in [PROPOSAL.md](PROPOSAL.md).
