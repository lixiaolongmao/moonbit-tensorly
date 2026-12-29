# moonbit-tensorly (`lixiaolongmao/tensorly`)

**Clean-room pure MoonBit multi-way tensor decomposition & multilinear algebra library** inspired by [TensorLy](https://github.com/tensorly/tensorly) (BSD-3-Clause), engineered for zero-dependency execution across **`js`**, **`wasm-gc`**, and **`native`** on MoonBit 1.0 (`moonc >= 1.0.0-rc1`, verified on `moonc v1.0.0-rc3+59b6157b9`).

`lixiaolongmao/tensorly` provides arbitrary-order N-D dense tensors, exact TensorLy C-order mode unfolding/folding and `mode_dot`, pure-MoonBit high-precision numerical linear algebra (QR-preconditioned One-Sided Hestenes-Jacobi SVD, Householder QR, symmetric Jacobi eigensolver, pivoted linear solver with SVD pseudoinverse fallback), **CP / PARAFAC ALS**, **Non-Negative CP (HALS)**, **Tucker HOSVD & HOOI**, **Tensor-Train (TT-SVD, Oseledets TT-Rounding, core-space `tt_norm` / `tt_inner` / `tt_add`)**, fail-closed UTF-8/UTF-16 byte parsing with physical unit-scaling invariance, independent audit certificates, and offline SVG/HTML5 reporting.

---

## Key Capabilities

- **Multilinear Core & Linear Algebra (`tensor.mbt`, `linalg.mbt`)**: Arbitrary-order row-major `Tensor`, validated strides, overflow-safe Frobenius norm, exact `unfold`/`fold`, `mode_dot`/`multi_mode_dot`, `kronecker`, `khatri_rao` (`skip_matrix`), direct `mttkrp`, Householder `qr_thin`, QR-preconditioned One-Sided Jacobi `svd_thin` (resolving singular values down to `1e-11 * s_0` without normal-equation squaring), `truncated_svd`, `sym_eigen`, and `solve_linear`.
- **CP / PARAFAC & Non-Negative CP (`cp.mbt`)**: `parafac_als` (SVD and deterministic SplitMix64 initialization, regularized Gramian solves, `cp_normalize`, `cp_to_tensor`) and `non_negative_parafac` via Hierarchical Alternating Least Squares (HALS), enforcing strict non-negativity (`>= 0.0`) and failing closed on negative inputs.
- **Tucker HOSVD & HOOI (`tucker.mbt`)**: Exact Higher-Order SVD (`hosvd`), monotone Higher-Order Orthogonal Iteration (`tucker_hooi`) with orthonormal factors (`||U_k^T U_k - I||_F < 1e-14`), automatic energy-threshold rank selection (`tucker_energy_ranks`), and `tucker_to_tensor`.
- **Tensor-Train (`tt.mbt`)**: Exact Oseledets `tt_svd` (explicit rank caps and/or relative error budget $\varepsilon$), Oseledets Algorithm 2 `tt_round` in core space, and exact core-level `tt_norm`, `tt_inner`, `tt_add`, and `tt_scale` without exponential dense expansion.
- **Fail-Closed I/O, Audit Certificates & Visualization (`encoding.mbt`, `parser.mbt`, `diagnostics.mbt`, `svg.mbt`, `report.mbt`)**: Pure-MoonBit strict `Bytes` decoder (`UTF-8`, `UTF-8 BOM`, `UTF-16 LE BOM`, `UTF-16 BE BOM`, `16 MiB` cap), `.tns` (`# UNITS:`, `# SCALE:`, `# ORDER: C|F`, `# FORMAT: dense|coo`) & `.json` parsers, independent fail-closed `audit_cp` / `audit_tucker` / `audit_tt`, offline 3-panel SVG, and self-contained HTML5 dashboard.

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
| `error.mbt`, `tensor.mbt`, `linalg.mbt` | Fail-closed `TensorError`, N-D `Tensor`, multilinear products, Householder QR, One-Sided Jacobi SVD, symmetric eigensolver |
| `cp.mbt`, `tucker.mbt`, `tt.mbt` | CP/PARAFAC ALS, Non-Negative CP (HALS), Tucker HOSVD/HOOI, TT-SVD, TT-Rounding, core-space norm/inner/add |
| `encoding.mbt`, `parser.mbt`, `diagnostics.mbt` | Pure-MoonBit UTF-8/UTF-16 decoder, `.tns`/`.json` parser, mode spectra, independent `AuditCertificate` |
| `svg.mbt`, `report.mbt` | Deterministic cross-backend formatting, versioned JSON serializers, offline SVG & HTML5 renderers |
| `cmd/{main,audit_suite,render_svg,render_html}` | 4 runnable executables across `js`, `wasm-gc`, and `native` |
| `js/` & `tools/tensorly.cjs` | CJS `foreign_library` (`#export_name`) + thin Node CLI (11 subcommands, 16 MiB cap, `--stdin`, `--out --exclusive`) |
| `examples/` | 7 fixtures (rank-2 JSON, fluorescence EEM `V`/`mV`/`UTF-16LE` twins, 4-D field, sparse COO, Fortran `ORDER: F`) |
| `examples/public_consumer/` | Standalone external consumer verified against the real packaged ZIP on all 3 backends |
| `tensorly_test.mbt`, `audit_tamper_test.mbt`, `README.mbt.md` | 77 tests × 3 backends (incl. 6 P0-5 tamper negative controls and 6 `mbt check` doc-tests) |
| `tools/*.py`, `verification/*.py` | Compiler floor, 9-mutant package gate, 34 CLI contract tests, benchmarks, NumPy/SciPy & TensorLy oracles |

---

## Quickstart (Build, Test & Run from Source)

> **Live Package & Green CI**: Published live on [mooncakes.io/docs/lixiaolongmao/tensorly](https://mooncakes.io/docs/lixiaolongmao/tensorly) (`moon add lixiaolongmao/tensorly@0.1.0`). Verified green on GitHub Actions [CI Run 52542362490](https://github.com/lixiaolongmao/moonbit-tensorly/actions/runs/52542362490) (`moonc v1.0.0-rc3`).

### Prerequisites
- MoonBit toolchain (`moonc >= 1.0.0-rc1`; verified on `moonc v1.0.0-rc3+59b6157b9`)
- Node.js `>= 20` (for JS backend & `tools/tensorly.cjs`)
- Python `>= 3.11` with `numpy` and `scipy` (for verification & benchmarks)

### Check, Test & Build Across All 3 Backends

```bash
python3 tools/check-moonc-version.py
moon fmt --check
moon info --target wasm-gc
moon check --target all --deny-warn
moon test --target js --deny-warn
moon test --target wasm-gc --deny-warn
moon test --target native --deny-warn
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

See [examples/public_consumer/](examples/public_consumer/main.mbt) for a complete standalone consumer and [README.mbt.md](README.mbt.md) for 6 executable `mbt check` doc-tests:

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
| `unfold`, `fold`, `mode_dot`, `multi_mode_dot`, `matmul`, `matmul_at_b`, `matmul_a_bt` | Exact TensorLy C-order mode matricization & $n$-mode contractions |
| `kronecker`, `khatri_rao`, `mttkrp` | Kronecker, column-wise Khatri-Rao (`skip_matrix`), direct MTTKRP |
| `qr_thin`, `svd_thin`, `truncated_svd`, `sym_eigen`, `solve_linear`, `solve_regularized_or_pinv`, `orthogonality_defect` | Pure-MoonBit Householder QR, One-Sided Jacobi SVD, symmetric eigensolver, pivoted LU + SVD pinv |

### Multi-Way Decompositions (`cp.mbt`, `tucker.mbt`, `tt.mbt`)

| Symbol | Purpose |
|---|---|
| `CpConfig::new(rank)` + `with_init`, `with_max_iter`, `with_tol`, `with_ridge`, `with_normalize` | Configuration builder (`SvdInit` or `DeterministicInit(seed)`) |
| `parafac_als`, `non_negative_parafac`, `cp_to_tensor`, `cp_normalize`, `cp_compression_ratio`, `CpTensor::from_parts` | CP/PARAFAC ALS, Non-Negative CP (HALS), reconstruction & normalization |
| `TuckerConfig::new(ranks)` + `with_max_iter`, `with_tol`, `with_hooi` | Configuration builder for HOSVD / HOOI |
| `hosvd`, `tucker_hooi`, `tucker_energy_ranks`, `tucker_to_tensor`, `tucker_compression_ratio`, `TuckerTensor::from_parts` | Exact HOSVD, iterative HOOI, energy rank selection & reconstruction |
| `tt_svd`, `tt_round`, `tt_to_tensor`, `tt_norm`, `tt_inner`, `tt_add`, `tt_scale`, `tt_relative_distance`, `tt_compression_ratio`, `TtTensor::from_parts` | Oseledets TT-SVD, TT-Rounding, and core-space algebra without dense expansion |

### Strict I/O, Audit Certificates & Reporting (`encoding.mbt`, `parser.mbt`, `diagnostics.mbt`, `svg.mbt`, `report.mbt`)

| Symbol | Purpose |
|---|---|
| `decode_text_bytes`, `decode_text_bytes_with_encoding`, `encode_utf8_bytes`, `encode_utf16_bom_bytes` | Strict pure-MoonBit UTF-8/UTF-16 BOM codec (`max_input_bytes = 16 MiB`) |
| `parse_tensor_bytes`, `parse_tensor_auto`, `parse_tensor_text`, `parse_tensor_json`, `serialize_tensor_text`, `serialize_tensor_json` | Fail-closed `.tns` & `.json` codecs honoring unit scale, C/F order & COO sparse inputs |
| `compute_mode_spectra`, `audit_cp`, `audit_tucker`, `audit_tt` | Mode singular-value spectra & independent fail-closed `AuditCertificate` checks |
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

# Tucker HOSVD & HOOI
node tools/tensorly.cjs tucker examples/spatiotemporal_4d.json --ranks 2,2,2,2 --hosvd
node tools/tensorly.cjs tucker examples/spatiotemporal_4d.json --ranks 2,2,2,2 --hooi --tol 1e-12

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

## Fail-Closed Safety, Verification & Licensing

- **Zero Static Safety Violations** across all non-test `.mbt` files: **0** `.unwrap()`, **0** `panic()`, **0** `abort()`, **0** `todo()`, **0** `Err(_) => ()`, **0** `_ => ()`.
- **77 / 77 MoonBit Tests × 3 Backends** (`--deny-warn`), including **6 P0-5 negative-control tamper tests** (`audit_tamper_test.mbt`) proving forged errors, factor/core perturbations, non-orthogonal factors, and negative NCP entries fail closed, plus **6 `README.mbt.md` `mbt check` doc-tests**.
- **34 / 34 CLI Contract Tests** (`tools/ci-consumers.py`), **9 / 9 Adversarial ZIP Mutants Rejected** (`tools/ci-package.py`), and **3-Backend Public Consumer Parity** (`tools/ci-public-consumer.py`).
- **License & Provenance**: Verbatim OSI **Apache-2.0** ([LICENSE](LICENSE), SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`); upstream TensorLy (BSD-3-Clause) attribution in [NOTICE](NOTICE); 3-tier fixture & literature provenance in [SOURCES.md](SOURCES.md); full verification & non-goals in [VALIDATION.md](VALIDATION.md); 1-page proposal in [PROPOSAL.md](PROPOSAL.md).
