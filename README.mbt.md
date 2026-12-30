# `lixiaolongmao/tensorly` — Pure MoonBit Tensor Decompositions & Multilinear Algebra

- **Package**: [`lixiaolongmao/tensorly@0.2.3`](https://mooncakes.io/docs/lixiaolongmao/tensorly) (`Apache-2.0`, `moonc >= 1.0.0-rc3`)
- **Repository**: https://github.com/lixiaolongmao/moonbit-tensorly
- **Install**: `moon add lixiaolongmao/tensorly@0.2.3`

| Family | Key Public APIs |
|---|---|
| Multilinear Core | `Tensor`, `unfold`, `fold`, `mode_dot`, `multi_mode_dot`, `tensordot`, `outer_product`, `kronecker`, `khatri_rao`, `mttkrp`, `qr_thin`, `svd_thin`, `sym_eigen` |
| CP & Completion | `parafac_als`, `parafac_als_masked`, `non_negative_parafac`, `cp_norm`, `cp_inner`, `cp_mode_dot`, `cp_sort_components`, `congruence_coefficient` |
| Tucker | `hosvd`, `tucker_hooi`, `tucker_energy_ranks`, `non_negative_tucker`, `tucker_norm`, `tucker_inner`, `tucker_mode_dot` |
| Tensor-Train | `tt_svd`, `tt_round`, `tt_norm`, `tt_inner`, `tt_add`, `tt_scale`, `tt_relative_distance` |
| Fail-Closed I/O & Audit | `parse_tensor_bytes` (UTF-8/UTF-16 BOM, `.tns`/RFC 8259 `.json`), 5× `audit_*`, `render_decomposition_svg`, `render_audit_html` |

Quick local reproduction:
- Library & doc-tests (debug + `--release`): `moon test --target wasm-gc --deny-warn && moon test --target wasm-gc --release --deny-warn`
- Built-in demos & CLI: `moon run cmd/main --target wasm-gc` · `node tools/tensorly.cjs info examples/fluorescence_eems_utf16le.tns`

All 8 executable `mbt check` examples below are verified across `js`, `wasm-gc`, and `native` in both debug and `--release` modes with `--deny-warn`.

## 1. N-D Tensor Unfolding, Folding, and Mode-n Product

```mbt check
///|
test "doc_unfold_fold_mode_dot" {
  let t = match
    @tensorly.Tensor::from_array([2, 3, 2], [
      1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
    ]) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  let u1 = match @tensorly.unfold(t, 1) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_eq(u1.shape(), [3, 4])
  let back = match @tensorly.fold(u1, 1, t.shape()) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  let err = match t.relative_error(back) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_true(err < 1.0e-14)
}
```

## 2. CP / PARAFAC ALS Decomposition and Independent Audit

```mbt check
///|
test "doc_cp_parafac_als" {
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let cp = match
    @tensorly.parafac_als(
      x,
      @tensorly.CpConfig::new(3).with_max_iter(250).with_tol(1.0e-11),
    ) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  let cert = @tensorly.audit_cp(x, cp, 1.0e-6, false)
  assert_true(cert.certified())
  assert_true(cert.reconstructed_rel_error() < 1.0e-9)
}
```

## 3. Non-Negative CP (HALS) Decomposition

```mbt check
///|
test "doc_non_negative_cp" {
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let ncp = match
    @tensorly.non_negative_parafac(
      x,
      @tensorly.CpConfig::new(3).with_max_iter(300).with_tol(1.0e-9),
    ) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  let cert = @tensorly.audit_cp(x, ncp, 1.0e-4, true)
  assert_true(cert.certified())
}
```

## 4. Tucker HOSVD and HOOI with Orthogonality and Energy Audit

```mbt check
///|
test "doc_tucker_hosvd_hooi" {
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let tucker = match
    @tensorly.tucker_hooi(x, @tensorly.TuckerConfig::new([3, 3, 3])) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let cert = @tensorly.audit_tucker(x, tucker, 1.0e-10)
  assert_true(cert.certified())
  assert_true(cert.max_orthogonality_defect() < 1.0e-13)
  assert_true(cert.energy_defect() < 1.0e-13)
}
```

## 5. Tensor-Train TT-SVD, TT-Rounding, `tt_norm`, and `tt_inner`

```mbt check
///|
test "doc_tt_svd_and_rounding" {
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let tt = match @tensorly.tt_svd(x, [1, 3, 3, 1], 0.0) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let cert = @tensorly.audit_tt(x, tt, 1.0e-10)
  assert_true(cert.certified())
  let rounded = match @tensorly.tt_round(tt, [1, 3, 3, 1], 1.0e-12) {
    Ok(r) => r
    Err(e) => fail(e.message())
  }
  assert_true(rounded.final_error() < 1.0e-12)
}
```

## 6. Fail-Closed UTF-16 LE BOM Decoding and Physical Unit Scaling Invariance

```mbt check
///|
test "doc_utf16le_and_unit_scaling" {
  let txt_v = "# TENSORLY-V1\n# UNITS: V\n# SCALE: 1.0\n# SHAPE: 2, 2\n1.0, 2.0\n3.0, 4.0\n"
  let txt_mv = "# TENSORLY-V1\n# UNITS: mV\n# SCALE: 0.001\n# SHAPE: 2, 2\n1000.0, 2000.0\n3000.0, 4000.0\n"
  let utf16_bytes = @tensorly.encode_utf16_bom_bytes(txt_mv, true)
  let d_v = match @tensorly.parse_tensor_text(txt_v) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let d_mv = match @tensorly.parse_tensor_bytes(utf16_bytes) {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let drift = match d_v.tensor().relative_error(d_mv.tensor()) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_true(drift < 1.0e-14)
}
```

## 7. Non-Negative Tucker Decomposition and Core-Space Norm Audit

```mbt check
///|
test "doc_non_negative_tucker" {
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let ntuck = match
    @tensorly.non_negative_tucker(
      x,
      @tensorly.NonNegativeTuckerConfig::new([3, 3, 3])
      .with_max_iter(350)
      .with_tol(1.0e-8),
    ) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let cert = @tensorly.audit_non_negative_tucker(x, ntuck, 1.0e-3)
  assert_true(cert.certified())
}
```

## 8. Masked Tensor Completion, `tensordot`, and Factor Congruence Coefficient

```mbt check
///|
test "doc_masked_completion_tensordot_congruence" {
  let a = match @tensorly.Tensor::matrix(2, 2, [1.0, 2.0, 3.0, 4.0]) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let td = match @tensorly.tensordot(a, a, [1], [0]) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_eq(td.shape(), [2, 2])
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let mask = match @tensorly.Tensor::ones(x.shape()) {
    Ok(m) =>
      match m.with_value([0, 0, 0], 0.0) {
        Ok(m2) => m2
        Err(e) => fail(e.message())
      }
    Err(e) => fail(e.message())
  }
  let completed = match
    @tensorly.parafac_als_masked(
      x,
      mask,
      @tensorly.CpConfig::new(3).with_max_iter(250).with_tol(1.0e-10),
    ) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  assert_true(@tensorly.audit_cp_masked(x, mask, completed, 1.0e-6).certified())
  let (score, _) = match
    @tensorly.congruence_coefficient(completed.factors(), completed.factors()) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  assert_true((score - 1.0).abs() < 1.0e-12)
}
```
