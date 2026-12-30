# Provenance, Licensing & Clean-Room Sources (`SOURCES.md`)

This document provides a complete three-tier provenance ledger for every algorithm,
test fixture, and verification reference in `moonbit-tensorly` (`lixiaolongmao/tensorly@0.2.2`).

---

## 1. License & Upstream Attribution Summary

| Component | License | Legal Provenance |
|---|---|---|
| `lixiaolongmao/tensorly` core MoonBit library, `cmd/*`, `js/*`, `tools/*`, `examples/*.{tns,json}` | **Apache-2.0** (verbatim OSI text, 11,358 B LF, SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`) | Original clean-room implementation by `lixiaolongmao` and `moonbit-tensorly` contributors |
| Standalone public consumer (`examples/public_consumer/*`) | **Apache-2.0** (excluded from published MoonBit package via `.moonignore`) | Original standalone external integration test verified in CI across `js`, `wasm-gc`, and `native` |
| Upstream API & multilinear convention inspiration (`TensorLy`) | **BSD-3-Clause** (`Copyright (c) 2016 The tensorly Developers. All rights reserved.`, `https://github.com/tensorly/tensorly/blob/main/LICENSE.txt`) | Public API conventions only; **zero** Python/C code or copyrighted datasets copied. Full verbatim upstream BSD 3-Clause text & non-endorsement notice preserved in `NOTICE`. |
| Offline verification oracles (`verification/verify_oracle.py`, `verification/verify_tensorly.py`) | **Apache-2.0** (excluded from published MoonBit package via `.moonignore`) | Invokes external NumPy/SciPy/TensorLy strictly as offline CI comparison processes; never linked into or distributed inside the MoonBit package archive. |

---

## 2. Three-Tier Test Fixture Provenance Ledger

| Fixture Path | Tier | License | Construction & Purpose |
|---|---|---|---|
| `examples/rank2_3d_exact.json` | **Tier 1 — Original Synthetic** | Apache-2.0 | Analytically constructed exact rank-2 $4 \times 3 \times 3$ Kruskal tensor ($w = [3.0, 1.7]$) for exact CP-ALS, HOSVD, and TT-SVD recovery verification. |
| `examples/fluorescence_eems_v.tns` | **Tier 1 — Original Synthetic** | Apache-2.0 | Synthetic 3-way non-negative fluorescence excitation-emission matrix (EEM) chemometrics benchmark ($6 \times 5 \times 4$, 3 fluorophore components, `# UNITS: V`, `# SCALE: 1.0`). |
| `examples/fluorescence_eems_mv.tns` | **Tier 1 — Original Synthetic** | Apache-2.0 | Exact physical unit-scaling invariance twin of `fluorescence_eems_v.tns` expressed in millivolts (`# UNITS: mV`, `# SCALE: 0.001`, raw values $\times 1000$). |
| `examples/fluorescence_eems_utf16le.tns` | **Tier 1 — Original Synthetic** | Apache-2.0 | Exact vendor encoding invariance twin of `fluorescence_eems_v.tns` encoded in UTF-16 LE with BOM (`FF FE`) and Windows CRLF line endings. |
| `examples/spatiotemporal_4d.json` | **Tier 1 — Original Synthetic** | Apache-2.0 | Synthetic 4-way spatio-temporal sensor field ($4 \times 3 \times 3 \times 4$) for arbitrary $N$-D Tucker HOSVD/HOOI, TT-SVD, TT-Rounding, `tt_norm`, and `tt_inner` verification. |
| `examples/sparse_coo_3d.tns` | **Tier 1 — Original Synthetic** | Apache-2.0 | Synthetic sparse coordinate (`# FORMAT: coo`) non-negative $5 \times 4 \times 3$ tensor testing COO parsing and non-negative tensor factorization. |
| `examples/fortran_order_3d.tns` | **Tier 1 — Original Synthetic** | Apache-2.0 | Synthetic Fortran column-major (`# ORDER: F`) $3 \times 4 \times 2$ tensor verifying exact F-order to internal C-order reordering parity with NumPy. |
| `examples/sensor_masked_3d.json` | **Tier 1 — Original Synthetic** | Apache-2.0 | Synthetic exact rank-2 $5 \times 4 \times 4$ sensor array (80 entries) with 20% (16/80) unobserved entries zeroed for masked CP-ALS completion (`complete`). |
| `examples/sensor_mask_3d.json` | **Tier 1 — Original Synthetic** | Apache-2.0 | Exact binary observation mask (`1` = observed, `0` = missing; 64 observed / 16 missing) paired with `sensor_masked_3d.json`. |
| `examples/hyperspectral_cube_3d.tns` | **Tier 1 — Original Synthetic** | Apache-2.0 | Synthetic $12 \times 10 \times 8$ (960 elements, `# UNITS: mV`, `# SCALE: 0.001`) non-negative 3-band hyperspectral/fluorescence cube demonstrating $> 8\times$ Tucker/NTucker compression. |

*Tier 2 (Public Domain) and Tier 3 (Third-Party Licensed / Literature Re-Encoded) fixtures*: **None** — all 10 shipped fixtures are 100% original synthetic Apache-2.0 data generated mathematically from first principles, eliminating third-party fixture copyright ambiguity.

---

## 3. Clean-Room Algorithmic References (Peer-Reviewed Literature)

All numerical kernels in `linalg.mbt`, `tensor.mbt`, `tenalg.mbt`, `cp.mbt`, `tucker.mbt`, `ntucker.mbt`, and `tt.mbt` are implemented from first principles in pure MoonBit based on standard mathematical literature:

1. **Multilinear Tensor Algebra & CP/PARAFAC ALS (incl. Missing-Data EM-ALS)**: T. G. Kolda and B. W. Bader, *"Tensor Decompositions and Applications"*, SIAM Review, 51(3):455–500, 2009 (DOI: `10.1137/07070111X`); E. Acar et al., *"Scalable Tensor Factorizations for Incomplete Data"*, Chemometrics and Intelligent Laboratory Systems, 106(1):41–56, 2011.
2. **Non-Negative CP & Non-Negative Tucker (HALS + FISTA)**: A. Cichocki and A.-H. Phan, *"Fast Local Algorithms for Large Scale Nonnegative Matrix and Tensor Factorizations"*, IEICE Transactions on Fundamentals, E92-A(3):708–721, 2009; B. O'Donoghue and E. Candès, *"Adaptive Restart for Accelerated Gradient Schemes"*, Found. Comput. Math., 15:715–732, 2015.
3. **Tucker HOSVD & HOOI**: L. De Lathauwer, B. De Moor, and J. Vandewalle, *"A Multilinear Singular Value Decomposition"* and *"On the Best Rank-(R1, R2, ..., RN) Approximation of Higher-Order Tensors"*, SIAM J. Matrix Anal. Appl., 21(4):1253–1278 & 1324–1342, 2000.
4. **Tensor-Train (TT-SVD & Algorithm 2 TT-Rounding)**: I. V. Oseledets, *"Tensor-Train Decomposition"*, SIAM J. Sci. Comput., 33(5):2295–2317, 2011 (DOI: `10.1137/090752286`).
5. **One-Sided Jacobi SVD, Householder QR & Hungarian Assignment**: G. H. Golub and C. F. Van Loan, *"Matrix Computations"* (4th ed.), Johns Hopkins University Press, 2013; M. R. Hestenes, J. SIAM, 6(1):51–90, 1958; H. W. Kuhn, *"The Hungarian Method for the Assignment Problem"*, Naval Research Logistics Quarterly, 2(1–2):83–97, 1955.
6. **TensorLy Public API Design Reference**: J. Kossaifi, Y. Panagakis, A. Anandkumar, and M. Pantic, *"TensorLy: Tensor Learning in Python"*, JMLR, 20(26):1–6, 2019 (`https://github.com/tensorly/tensorly`, BSD-3-Clause).

---

## 4. Packaging Isolation Guarantee

- `.moonignore` excludes `_build/`, `target/`, `.git/`, `.github/`, `.mooncakes/`, `verification/`, `examples/public_consumer/`, `__pycache__/`, and `node_modules/` from `moon package`.
- `tools/ci-package.py` verifies every real `moon package` archive via `tools/verify-package.py` and proves **10/10** adversarial ZIP mutants (missing/corrupted `LICENSE`, stripped upstream BSD-3-Clause `NOTICE`, missing compliance docs, leaked `verification/` or `.git/`) are rejected fail-closed.
