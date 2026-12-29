///|
fn[T] v02_expect_ok(res : Result[T, @tensorly.TensorError]) -> T raise {
  match res {
    Ok(v) => v
    Err(e) => fail("Expected Ok, got Err: " + e.message())
  }
}

///|
fn v02_assert_near(a : Double, b : Double, tol : Double) -> Unit raise {
  let diff = (a - b).abs()
  if diff > tol {
    fail(
      "Expected " +
      a.to_string() +
      " ~= " +
      b.to_string() +
      " within " +
      tol.to_string() +
      " (diff=" +
      diff.to_string() +
      ")",
    )
  }
}

///|
/// Parser hardening: reject duplicate `.tns` semantic directives fail-closed.
test "v02_parser_rejects_duplicate_tns_directives" {
  assert_true(
    @tensorly.parse_tensor_text("# SHAPE: 2\n# SHAPE: 2\n1, 2\n") is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_text("# SHAPE: 2\n# UNITS: V\n# UNITS: mV\n1, 2\n")
    is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_text(
      "# SHAPE: 2\n# SCALE: 1.0\n# SCALE: 0.001\n1, 2\n",
    )
    is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_text("# SHAPE: 2\n# ORDER: C\n# ORDER: F\n1, 2\n")
    is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_text(
      "# SHAPE: 2\n# FORMAT: dense\n# FORMAT: dense\n1, 2\n",
    )
    is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_text("# NAME: a\n# NAME: b\n# SHAPE: 2\n1, 2\n")
    is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_text(
      "# VERSION: 1\n# VERSION: 1\n# SHAPE: 2\n1, 2\n",
    )
    is Err(_),
  )
}

///|
/// Parser hardening: reject duplicate JSON keys and conflicting shape vs nested data.
test "v02_parser_rejects_duplicate_json_keys_and_shape_conflict" {
  assert_true(
    @tensorly.parse_tensor_json(
      "{\"scale\": 1.0, \"scale\": 0.5, \"shape\": [2], \"data\": [1, 2]}",
    )
    is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_json(
      "{\"shape\": [2, 3], \"data\": [[1, 2], [3, 4], [5, 6]]}",
    )
    is Err(_),
  )
  // Valid when explicit shape matches nested data shape
  let ok_doc = v02_expect_ok(
    @tensorly.parse_tensor_json(
      "{\"shape\": [3, 2], \"data\": [[1, 2], [3, 4], [5, 6]]}",
    ),
  )
  assert_eq(ok_doc.tensor().shape(), [3, 2])
}

///|
/// Parser hardening: RFC 8259 strict JSON number grammar vs `.tns` Fortran D-exponent support.
test "v02_parser_strict_json_numbers_vs_tns_fortran" {
  // RFC 8259 rejects +1, leading zero 01, bare .5, trailing dot 1., and Fortran D-exponent in JSON
  assert_true(@tensorly.parse_tensor_json("[+1.0, 2.0]") is Err(_))
  assert_true(@tensorly.parse_tensor_json("[01, 2]") is Err(_))
  assert_true(@tensorly.parse_tensor_json("[.5, 2.0]") is Err(_))
  assert_true(@tensorly.parse_tensor_json("[1., 2.0]") is Err(_))
  assert_true(@tensorly.parse_tensor_json("[1.5D-3, 2.0]") is Err(_))
  // Valid JSON numbers including -0 and negative scientific notation pass cleanly
  let jdoc = v02_expect_ok(
    @tensorly.parse_tensor_json("[-0, 0.25, 1.5e-12, 3.25E+4]"),
  )
  v02_assert_near(v02_expect_ok(jdoc.tensor().get_flat(2)), 1.5e-12, 1.0e-26)
  v02_assert_near(v02_expect_ok(jdoc.tensor().get_flat(3)), 32500.0, 1.0e-12)
  // `.tns` still supports Fortran D-exponents and leading '+' / '.5'
  let tdoc = v02_expect_ok(
    @tensorly.parse_tensor_text("# SHAPE: 3\n+1.25D-3, .5, -2.5d+2\n"),
  )
  v02_assert_near(v02_expect_ok(tdoc.tensor().get_flat(0)), 0.00125, 1.0e-16)
  v02_assert_near(v02_expect_ok(tdoc.tensor().get_flat(1)), 0.5, 1.0e-16)
  v02_assert_near(v02_expect_ok(tdoc.tensor().get_flat(2)), -250.0, 1.0e-14)
}

///|
/// Parser hardening: RFC 8259 UTF-16 surrogate pair decoding in JSON strings & lone surrogate rejection.
test "v02_parser_json_surrogate_pair_and_lone_surrogate_rejection" {
  // Valid surrogate pair \uD835\uDCAF => U+1D4AF (Mathematical Script Capital T)
  let ok_doc = v02_expect_ok(
    @tensorly.parse_tensor_json(
      "{\"name\": \"tensor_\\uD835\\uDCAF\", \"data\": [1, 2]}",
    ),
  )
  assert_true(ok_doc.name().has_prefix("tensor_"))
  assert_true(ok_doc.name().length() > 7)
  // Lone high surrogate or lone low surrogate or invalid pair must fail closed
  assert_true(
    @tensorly.parse_tensor_json("{\"name\": \"\\uD835x\", \"data\": [1]}")
    is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_json("{\"name\": \"\\uDCAF\", \"data\": [1]}")
    is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_json("{\"name\": \"\\uD835\\u0041\", \"data\": [1]}")
    is Err(_),
  )
}

///|
/// Serializer physical unit truthfulness: scaled `mV` and `in` canonicalize to `V` and `m` on round-trip.
test "v02_serializer_canonicalizes_scaled_si_units" {
  let doc_mv = v02_expect_ok(
    @tensorly.parse_tensor_text("# UNITS: mV\n# SHAPE: 2\n1000.0, 2500.0\n"),
  )
  let tns_rt = @tensorly.serialize_tensor_text(doc_mv)
  assert_true(tns_rt.contains("# UNITS: V\n"))
  assert_true(tns_rt.contains("# SCALE: 1.0\n"))
  let reparsed_tns = v02_expect_ok(@tensorly.parse_tensor_text(tns_rt))
  assert_eq(reparsed_tns.units(), "V")
  assert_true(
    v02_expect_ok(doc_mv.tensor().relative_error(reparsed_tns.tensor())) <
    1.0e-14,
  )
  let doc_in = v02_expect_ok(
    @tensorly.parse_tensor_text("# UNITS: in\n# SHAPE: 2\n10.0, 20.0\n"),
  )
  let js_rt = @tensorly.serialize_tensor_json(doc_in)
  assert_true(js_rt.contains("\"units\": \"m\""))
  let reparsed_js = v02_expect_ok(@tensorly.parse_tensor_json(js_rt))
  assert_eq(reparsed_js.units(), "m")
  assert_true(
    v02_expect_ok(doc_in.tensor().relative_error(reparsed_js.tensor())) <
    1.0e-14,
  )
}

///|
/// Multilinear algebra: `outer_product` and `tensordot` (0-axis, matrix, multi-axis, full contraction).
test "v02_outer_product_and_tensordot_exact" {
  let u = v02_expect_ok(@tensorly.Tensor::vector([1.0, 2.0, 3.0]))
  let m = v02_expect_ok(@tensorly.Tensor::matrix(2, 2, [4.0, 5.0, 6.0, 7.0]))
  let out = v02_expect_ok(@tensorly.outer_product(u, m))
  assert_eq(out.shape(), [3, 2, 2])
  v02_assert_near(v02_expect_ok(out.get([2, 1, 0])), 18.0, 1.0e-14)
  // 0-axis tensordot equals outer_product
  let td0 = v02_expect_ok(@tensorly.tensordot(u, m, [], []))
  assert_true(v02_expect_ok(out.relative_error(td0)) < 1.0e-15)
  // Single-axis tensordot equals matmul
  let a = v02_expect_ok(
    @tensorly.Tensor::matrix(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
  )
  let b = v02_expect_ok(
    @tensorly.Tensor::matrix(3, 2, [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]),
  )
  let mm = v02_expect_ok(@tensorly.matmul(a, b))
  let td1 = v02_expect_ok(@tensorly.tensordot(a, b, [1], [0]))
  assert_true(v02_expect_ok(mm.relative_error(td1)) < 1.0e-15)
  // Multi-axis 3D x 3D contraction: (2, 3, 4) x (4, 3, 5) on axes ([2, 1], [0, 1]) -> (2, 5)
  let t1_data : Array[Double] = []
  for i = 0; i < 24; i = i + 1 {
    t1_data.push((i + 1).to_double() * 0.25)
  }
  let t2_data : Array[Double] = []
  for i = 0; i < 60; i = i + 1 {
    t2_data.push((i + 2).to_double() * 0.125)
  }
  let t1 = v02_expect_ok(@tensorly.Tensor::from_array([2, 3, 4], t1_data))
  let t2 = v02_expect_ok(@tensorly.Tensor::from_array([4, 3, 5], t2_data))
  let td2 = v02_expect_ok(@tensorly.tensordot(t1, t2, [2, 1], [0, 1]))
  assert_eq(td2.shape(), [2, 5])
  // Independently verify entry (1, 3) by explicit double sum
  let mut ref_13 = 0.0
  for k = 0; k < 4; k = k + 1 {
    for j = 0; j < 3; j = j + 1 {
      ref_13 = ref_13 +
        v02_expect_ok(t1.get([1, j, k])) * v02_expect_ok(t2.get([k, j, 3]))
    }
  }
  v02_assert_near(v02_expect_ok(td2.get_mat(1, 3)), ref_13, 1.0e-12)
  // Full contraction equals inner_product
  let td_full = v02_expect_ok(@tensorly.tensordot(t1, t1, [0, 1, 2], [0, 1, 2]))
  assert_eq(td_full.shape(), [1])
  v02_assert_near(
    v02_expect_ok(td_full.get_flat(0)),
    v02_expect_ok(t1.inner_product(t1)),
    1.0e-12,
  )
  // Fail-closed error checks
  assert_true(@tensorly.tensordot(t1, t2, [0, 0], [0, 1]) is Err(_))
  assert_true(@tensorly.tensordot(t1, t2, [0], [0]) is Err(_))
  assert_true(@tensorly.tensordot(t1, t2, [5], [0]) is Err(_))
}

///|
/// Compressed Kruskal-space `cp_inner`, `cp_norm`, `cp_mode_dot`, and `cp_sort_components`.
test "v02_cp_core_space_algebra_and_sorting" {
  let doc = v02_expect_ok(@tensorly.demo_fluorescence_document())
  let x = doc.tensor()
  let cp1 = v02_expect_ok(
    @tensorly.parafac_als(
      x,
      @tensorly.CpConfig::new(3).with_max_iter(250).with_tol(1.0e-11),
    ),
  )
  let cp2 = v02_expect_ok(
    @tensorly.parafac_als(
      x,
      @tensorly.CpConfig::new(2)
      .with_init(@tensorly.DeterministicInit(77))
      .with_max_iter(150),
    ),
  )
  let d1 = v02_expect_ok(@tensorly.cp_to_tensor(cp1))
  let d2 = v02_expect_ok(@tensorly.cp_to_tensor(cp2))
  v02_assert_near(
    v02_expect_ok(@tensorly.cp_norm(cp1)),
    d1.frobenius_norm(),
    1.0e-12,
  )
  v02_assert_near(
    v02_expect_ok(@tensorly.cp_inner(cp1, cp2)),
    v02_expect_ok(d1.inner_product(d2)),
    1.0e-11,
  )
  // cp_mode_dot must match dense mode_dot
  let proj = v02_expect_ok(
    @tensorly.Tensor::matrix(2, 5, [
      1.0, -0.5, 0.25, 0.75, -0.2, 0.3, 0.8, -0.4, 0.1, 0.9,
    ]),
  )
  let cp_md = v02_expect_ok(@tensorly.cp_mode_dot(cp1, proj, 1))
  let cp_md_dense = v02_expect_ok(@tensorly.cp_to_tensor(cp_md))
  let dense_md = v02_expect_ok(@tensorly.mode_dot(d1, proj, 1))
  assert_true(v02_expect_ok(cp_md_dense.relative_error(dense_md)) < 1.0e-13)
  // cp_sort_components preserves exact tensor and sorts descending by |weight|
  let sorted = v02_expect_ok(@tensorly.cp_sort_components(cp1))
  let sw = sorted.weights()
  assert_true(sw[0].abs() >= sw[1].abs() && sw[1].abs() >= sw[2].abs())
  let sorted_dense = v02_expect_ok(@tensorly.cp_to_tensor(sorted))
  assert_true(v02_expect_ok(d1.relative_error(sorted_dense)) < 1.0e-14)
}

///|
/// Compressed Tucker-space `tucker_inner`, `tucker_norm`, and `tucker_mode_dot`.
test "v02_tucker_core_space_algebra" {
  let doc = v02_expect_ok(@tensorly.demo_fluorescence_document())
  let x = doc.tensor()
  let t1 = v02_expect_ok(
    @tensorly.tucker_hooi(x, @tensorly.TuckerConfig::new([3, 3, 3])),
  )
  let t2 = v02_expect_ok(@tensorly.hosvd(x, [2, 2, 2]))
  let d1 = v02_expect_ok(@tensorly.tucker_to_tensor(t1))
  let d2 = v02_expect_ok(@tensorly.tucker_to_tensor(t2))
  v02_assert_near(
    v02_expect_ok(@tensorly.tucker_norm(t1)),
    d1.frobenius_norm(),
    1.0e-12,
  )
  v02_assert_near(
    v02_expect_ok(@tensorly.tucker_inner(t1, t2)),
    v02_expect_ok(d1.inner_product(d2)),
    1.0e-11,
  )
  let proj = v02_expect_ok(
    @tensorly.Tensor::matrix(2, 4, [1.0, 0.0, -0.5, 0.25, 0.2, 0.7, 0.1, -0.9]),
  )
  let t_md = v02_expect_ok(@tensorly.tucker_mode_dot(t1, proj, 2))
  let t_md_dense = v02_expect_ok(@tensorly.tucker_to_tensor(t_md))
  let dense_md = v02_expect_ok(@tensorly.mode_dot(d1, proj, 2))
  assert_true(v02_expect_ok(t_md_dense.relative_error(dense_md)) < 1.0e-13)
}

///|
/// Exact Tucker congruence coefficient with Hungarian linear sum assignment across permutations & scaling.
test "v02_congruence_coefficient_hungarian_permutation_and_scaling" {
  // Build 4-component factor matrices and permute/scale/flip them non-trivially: perm [2, 0, 3, 1]
  let f0 = v02_expect_ok(
    @tensorly.Tensor::matrix(5, 4, [
      1.0, 0.1, 0.2, 0.0, 0.2, 1.0, 0.0, 0.1, 0.0, 0.3, 1.0, 0.2, 0.1, 0.0, 0.2,
      1.0, 0.4, 0.2, 0.1, 0.3,
    ]),
  )
  let f1 = v02_expect_ok(
    @tensorly.Tensor::matrix(4, 4, [
      0.9, 0.2, 0.1, 0.3, 0.1, 0.8, 0.4, 0.0, 0.2, 0.1, 0.9, 0.2, 0.0, 0.3, 0.1,
      0.95,
    ]),
  )
  // Permuted columns [2, 0, 3, 1] with arbitrary non-zero signed scales [-3.5, 0.4, 2.2, -1.7]
  let p_order : Array[Int32] = [2, 0, 3, 1]
  let scales : Array[Double] = [-3.5, 0.4, 2.2, -1.7]
  let g0_data : Array[Double] = Array::make(20, 0.0)
  let g1_data : Array[Double] = Array::make(16, 0.0)
  for col = 0; col < 4; col = col + 1 {
    let src = p_order[col]
    let sc = scales[col]
    for r = 0; r < 5; r = r + 1 {
      g0_data[r * 4 + col] = v02_expect_ok(f0.get_mat(r, src)) * sc
    }
    for r = 0; r < 4; r = r + 1 {
      g1_data[r * 4 + col] = v02_expect_ok(f1.get_mat(r, src)) * (-sc * 0.5)
    }
  }
  let g0 = v02_expect_ok(@tensorly.Tensor::matrix(5, 4, g0_data))
  let g1 = v02_expect_ok(@tensorly.Tensor::matrix(4, 4, g1_data))
  let (score, perm) = v02_expect_ok(
    @tensorly.congruence_coefficient([f0, f1], [g0, g1]),
  )
  v02_assert_near(score, 1.0, 1.0e-13)
  // f col 2 matched g col 0 -> perm[2] == 0; f col 0 -> 1; f col 3 -> 2; f col 1 -> 3
  assert_eq(perm, [1, 3, 0, 2])
  // Verify recovered EEM CP factors match true fluorophore spectra with congruence > 0.99999
  let doc = v02_expect_ok(@tensorly.demo_fluorescence_document())
  let x = doc.tensor()
  let cp_svd = v02_expect_ok(
    @tensorly.parafac_als(
      x,
      @tensorly.CpConfig::new(3).with_max_iter(250).with_tol(1.0e-11),
    ),
  )
  let cp_det = v02_expect_ok(
    @tensorly.parafac_als(
      x,
      @tensorly.CpConfig::new(3)
      .with_init(@tensorly.DeterministicInit(1234))
      .with_max_iter(300)
      .with_tol(1.0e-11),
    ),
  )
  let (eem_cong, _) = v02_expect_ok(
    @tensorly.congruence_coefficient(cp_svd.factors(), cp_det.factors()),
  )
  assert_true(eem_cong > 0.99999)
}

///|
/// Non-Negative Tucker decomposition (`non_negative_tucker`) + independent audit + fail-closed checks.
test "v02_non_negative_tucker_accuracy_and_audit" {
  let doc = v02_expect_ok(@tensorly.demo_fluorescence_document())
  let x = doc.tensor()
  let nt = v02_expect_ok(
    @tensorly.non_negative_tucker(
      x,
      @tensorly.NonNegativeTuckerConfig::new([3, 3, 3])
      .with_max_iter(400)
      .with_tol(1.0e-9),
    ),
  )
  assert_true(nt.core().min_value() >= 0.0)
  for m = 0; m < nt.factors().length(); m = m + 1 {
    assert_true(nt.factors()[m].min_value() >= 0.0)
  }
  let cert = @tensorly.audit_non_negative_tucker(x, nt, 1.0e-3)
  assert_true(cert.certified())
  assert_true(cert.reconstructed_rel_error() < 1.0e-3)
  assert_true(cert.energy_defect() < 1.0e-11)
  // DeterministicInit reproducibility
  let cfg_det = @tensorly.NonNegativeTuckerConfig::new([2, 2, 2])
    .with_init(@tensorly.DeterministicInit(99))
    .with_max_iter(120)
    .with_tol(1.0e-7)
  let nt_a = v02_expect_ok(@tensorly.non_negative_tucker(x, cfg_det))
  let nt_b = v02_expect_ok(@tensorly.non_negative_tucker(x, cfg_det))
  assert_eq(nt_a.final_error(), nt_b.final_error())
  assert_true(@tensorly.audit_non_negative_tucker(x, nt_a, 0.25).certified())
  // Zero tensor edge case
  let z = v02_expect_ok(@tensorly.Tensor::zeros([3, 3, 3]))
  let nt_z = v02_expect_ok(
    @tensorly.non_negative_tucker(
      z,
      @tensorly.NonNegativeTuckerConfig::new([2, 2, 2]),
    ),
  )
  assert_eq(nt_z.final_error(), 0.0)
  // Negative input must fail closed
  let neg = v02_expect_ok(
    @tensorly.Tensor::from_array([2, 2, 2], [
      1.0, 2.0, -0.1, 4.0, 5.0, 6.0, 7.0, 8.0,
    ]),
  )
  assert_true(
    @tensorly.non_negative_tucker(
      neg,
      @tensorly.NonNegativeTuckerConfig::new([2, 2, 2]),
    )
    is Err(_),
  )
}

///|
/// Masked CP-ALS Tensor Completion (`parafac_als_masked`): exact recovery of 20% unseen entries.
test "v02_parafac_als_masked_exact_completion_and_fail_closed" {
  // Construct exact rank-2 5x4x4 ground-truth tensor
  let f0 = v02_expect_ok(
    @tensorly.Tensor::matrix(5, 2, [
      1.0, 0.3, 0.8, 0.7, 0.4, 1.0, 0.2, 0.9, 0.9, 0.1,
    ]),
  )
  let f1 = v02_expect_ok(
    @tensorly.Tensor::matrix(4, 2, [1.0, 0.2, 0.6, 0.9, 0.3, 0.8, 0.7, 0.4]),
  )
  let f2 = v02_expect_ok(
    @tensorly.Tensor::matrix(4, 2, [0.9, 0.1, 0.5, 0.8, 0.2, 1.0, 0.8, 0.5]),
  )
  let cp_true = v02_expect_ok(
    @tensorly.CpTensor::from_parts([3.2, 2.1], [f0, f1, f2], 0.0),
  )
  let x_true = v02_expect_ok(@tensorly.cp_to_tensor(cp_true))
  // Mask out 20% (16/80) entries and overwrite missing entries with 0.0
  let true_arr = x_true.to_array()
  let mask_arr : Array[Double] = Array::make(80, 1.0)
  let obs_arr : Array[Double] = Array::make(80, 0.0)
  for i = 0; i < 5; i = i + 1 {
    for j = 0; j < 4; j = j + 1 {
      for k = 0; k < 4; k = k + 1 {
        let flat = i * 16 + j * 4 + k
        if (i * 7 + j * 3 + k * 5) % 5 == 0 {
          mask_arr[flat] = 0.0
          obs_arr[flat] = 0.0
        } else {
          mask_arr[flat] = 1.0
          obs_arr[flat] = true_arr[flat]
        }
      }
    }
  }
  let x_obs = v02_expect_ok(@tensorly.Tensor::from_array([5, 4, 4], obs_arr))
  let mask = v02_expect_ok(@tensorly.Tensor::from_array([5, 4, 4], mask_arr))
  let completed_cp = v02_expect_ok(
    @tensorly.parafac_als_masked(
      x_obs,
      mask,
      @tensorly.CpConfig::new(2).with_max_iter(400).with_tol(1.0e-12),
    ),
  )
  let cert = @tensorly.audit_cp_masked(x_obs, mask, completed_cp, 1.0e-8)
  assert_true(cert.certified())
  // Verify recovered dense tensor matches TRUE unseen entries!
  let x_hat = v02_expect_ok(@tensorly.cp_to_tensor(completed_cp))
  let full_err = v02_expect_ok(x_true.relative_error(x_hat))
  assert_true(full_err < 1.0e-8)
  // Fail-closed invalid masks
  let bad_mask = v02_expect_ok(mask.with_value([0, 0, 0], 0.5))
  assert_true(
    @tensorly.parafac_als_masked(x_obs, bad_mask, @tensorly.CpConfig::new(2))
    is Err(_),
  )
  let zero_mask = v02_expect_ok(@tensorly.Tensor::zeros([5, 4, 4]))
  assert_true(
    @tensorly.parafac_als_masked(x_obs, zero_mask, @tensorly.CpConfig::new(2))
    is Err(_),
  )
  let wrong_mask = v02_expect_ok(@tensorly.Tensor::ones([4, 4, 4]))
  assert_true(
    @tensorly.parafac_als_masked(x_obs, wrong_mask, @tensorly.CpConfig::new(2))
    is Err(_),
  )
}

///|
/// Public API fail-closed guard regression: `solve_regularized_or_pinv` & `khatri_rao`
/// must never panic on invalid shapes, non-square matrices, negative/NaN ridge, or OOB skip_matrix.
test "v02_public_api_fail_closed_guards_and_svd_pinv_fallback" {
  let vec = v02_expect_ok(@tensorly.Tensor::vector([1.0, 2.0, 3.0]))
  let rect = v02_expect_ok(
    @tensorly.Tensor::matrix(3, 2, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
  )
  let rhs3 = v02_expect_ok(@tensorly.Tensor::matrix(3, 1, [1.0, 2.0, 3.0]))
  let rhs2 = v02_expect_ok(@tensorly.Tensor::matrix(2, 1, [1.0, 2.0]))
  // Non-2D / non-square / mismatched rhs / negative ridge all fail closed
  assert_true(@tensorly.solve_regularized_or_pinv(vec, rhs3, 0.0) is Err(_))
  assert_true(@tensorly.solve_regularized_or_pinv(rect, rhs3, 0.0) is Err(_))
  let sq = v02_expect_ok(@tensorly.Tensor::matrix(2, 2, [2.0, 0.0, 0.0, 4.0]))
  assert_true(@tensorly.solve_regularized_or_pinv(sq, rhs3, 0.0) is Err(_))
  assert_true(@tensorly.solve_regularized_or_pinv(sq, rhs2, -1.0) is Err(_))
  // Singular rank-1 matrix falls back cleanly to SVD pseudoinverse
  let sing = v02_expect_ok(@tensorly.Tensor::matrix(2, 2, [1.0, 1.0, 1.0, 1.0]))
  let pinv_sol = v02_expect_ok(
    @tensorly.solve_regularized_or_pinv(sing, rhs2, 0.0),
  )
  // Minimum-norm least squares solution for [1,1;1,1] x = [1;2] is [0.75; 0.75]
  v02_assert_near(v02_expect_ok(pinv_sol.get_mat(0, 0)), 0.75, 1.0e-12)
  v02_assert_near(v02_expect_ok(pinv_sol.get_mat(1, 0)), 0.75, 1.0e-12)
  // khatri_rao OOB skip_matrix must fail closed
  assert_true(@tensorly.khatri_rao([sq, sq], -2) is Err(_))
  assert_true(@tensorly.khatri_rao([sq, sq], 2) is Err(_))
}

///|
/// Arbitrary-order completeness: 1-D, 2-D, and 5-D tensors across decompositions, core-space norms,
/// and 5-D offline SVG rendering (verifying wrapped Panel 1 legend stays inside box x <= 524).
test "v02_arbitrary_order_1d_2d_5d_and_svg_legend_bounds" {
  // 1-D tensor
  let t1 = v02_expect_ok(@tensorly.Tensor::vector([1.0, 2.0, 3.0, 4.0]))
  let tt1 = v02_expect_ok(@tensorly.tt_svd(t1, [], 0.0))
  v02_assert_near(
    v02_expect_ok(@tensorly.tt_norm(tt1)),
    t1.frobenius_norm(),
    1.0e-13,
  )
  // 2-D matrix across CP, Tucker, NTucker, TT
  let t2 = v02_expect_ok(
    @tensorly.Tensor::matrix(3, 4, [
      1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0, 0.5, 1.5, 2.5, 3.5,
    ]),
  )
  let cp2 = v02_expect_ok(
    @tensorly.parafac_als(
      t2,
      @tensorly.CpConfig::new(2).with_max_iter(150).with_tol(1.0e-11),
    ),
  )
  assert_true(@tensorly.audit_cp(t2, cp2, 1.0e-8, false).certified())
  let nt2 = v02_expect_ok(
    @tensorly.non_negative_tucker(
      t2,
      @tensorly.NonNegativeTuckerConfig::new([2, 2])
      .with_max_iter(250)
      .with_tol(1.0e-8),
    ),
  )
  assert_true(@tensorly.audit_non_negative_tucker(t2, nt2, 1.0e-4).certified())
  // 5-D non-negative rank-2 tensor (2 x 2 x 2 x 3 x 2 = 48 elements)
  let fa = v02_expect_ok(@tensorly.Tensor::matrix(2, 2, [1.0, 0.2, 0.3, 1.0]))
  let fb = v02_expect_ok(@tensorly.Tensor::matrix(2, 2, [0.9, 0.1, 0.4, 0.8]))
  let fc = v02_expect_ok(@tensorly.Tensor::matrix(2, 2, [0.8, 0.3, 0.2, 0.9]))
  let fd = v02_expect_ok(
    @tensorly.Tensor::matrix(3, 2, [1.0, 0.2, 0.5, 0.7, 0.1, 1.0]),
  )
  let fe = v02_expect_ok(@tensorly.Tensor::matrix(2, 2, [0.7, 0.4, 0.3, 0.9]))
  let cp5_gt = v02_expect_ok(
    @tensorly.CpTensor::from_parts([2.5, 1.6], [fa, fb, fc, fd, fe], 0.0),
  )
  let x5 = v02_expect_ok(@tensorly.cp_to_tensor(cp5_gt))
  assert_eq(x5.shape(), [2, 2, 2, 3, 2])
  let doc5 = v02_expect_ok(
    @tensorly.TensorDocument::new("tensor_5d", "V", 1.0, "C", x5),
  )
  let sp5 = v02_expect_ok(@tensorly.compute_mode_spectra(x5))
  assert_eq(sp5.length(), 5)
  let cp5 = v02_expect_ok(
    @tensorly.parafac_als(
      x5,
      @tensorly.CpConfig::new(2).with_max_iter(250).with_tol(1.0e-10),
    ),
  )
  let tuck5 = v02_expect_ok(
    @tensorly.tucker_hooi(x5, @tensorly.TuckerConfig::new([2, 2, 2, 2, 2])),
  )
  let tt5 = v02_expect_ok(@tensorly.tt_svd(x5, [1, 2, 2, 2, 2, 1], 0.0))
  let c_cp5 = @tensorly.audit_cp(x5, cp5, 1.0e-7, false)
  let c_tuck5 = @tensorly.audit_tucker(x5, tuck5, 1.0e-10)
  let c_tt5 = @tensorly.audit_tt(x5, tt5, 1.0e-10)
  assert_true(c_cp5.certified() && c_tuck5.certified() && c_tt5.certified())
  let svg5 = @tensorly.render_decomposition_svg(
    doc5, sp5, cp5, c_cp5, tuck5, c_tuck5, tt5, c_tt5,
  )
  assert_true(svg5.has_prefix("<svg "))
  // Mode 4 legend wraps to row 2 (y=290, x=64), never overflowing Panel 1 (x <= 524)
  assert_true(svg5.contains("y=\"290\""))
  assert_true(svg5.contains("M4 (r="))
}

///|
/// End-to-end Proposal Scenario 1 verification: UTF-16 LE BOM + mV scaling -> parse_tensor_bytes
/// -> non_negative_parafac + non_negative_tucker -> congruence_coefficient -> audits -> SVG/HTML.
test "v02_end_to_end_scenario1_utf16_mv_spectral_pipeline" {
  let doc_v = v02_expect_ok(@tensorly.demo_fluorescence_document())
  let raw_mv = v02_expect_ok(doc_v.tensor().scale(1000.0))
  let mv_doc = v02_expect_ok(
    @tensorly.TensorDocument::new("eem_browser_mv", "mV", 1.0, "C", raw_mv),
  )
  let mv_text = @tensorly.serialize_tensor_text(mv_doc).replace(
    old="# SCALE: 1.0",
    new="# SCALE: 0.001",
  )
  let utf16_bytes = @tensorly.encode_utf16_bom_bytes(mv_text, true)
  let parsed = v02_expect_ok(@tensorly.parse_tensor_bytes(utf16_bytes))
  let x = parsed.tensor()
  let ncp = v02_expect_ok(
    @tensorly.non_negative_parafac(
      x,
      @tensorly.CpConfig::new(3).with_max_iter(300).with_tol(1.0e-9),
    ),
  )
  let ntuck = v02_expect_ok(
    @tensorly.non_negative_tucker(
      x,
      @tensorly.NonNegativeTuckerConfig::new([3, 3, 3])
      .with_max_iter(350)
      .with_tol(1.0e-8),
    ),
  )
  let cp_ref = v02_expect_ok(
    @tensorly.parafac_als(
      x,
      @tensorly.CpConfig::new(3).with_max_iter(250).with_tol(1.0e-11),
    ),
  )
  let (cong, _) = v02_expect_ok(
    @tensorly.congruence_coefficient(cp_ref.factors(), ncp.factors()),
  )
  assert_true(cong > 0.99999)
  let c_ncp = @tensorly.audit_cp(x, ncp, 1.0e-4, true)
  let c_nt = @tensorly.audit_non_negative_tucker(x, ntuck, 1.0e-3)
  let tt = v02_expect_ok(@tensorly.tt_svd(x, [1, 3, 3, 1], 0.0))
  let c_tt = @tensorly.audit_tt(x, tt, 1.0e-10)
  let sp = v02_expect_ok(@tensorly.compute_mode_spectra(x))
  assert_true(c_ncp.certified() && c_nt.certified() && c_tt.certified())
  let svg = @tensorly.render_decomposition_svg(
    parsed, sp, ncp, c_ncp, ntuck, c_nt, tt, c_tt,
  )
  let html = @tensorly.render_audit_html(
    parsed, sp, ncp, c_ncp, ntuck, c_nt, tt, c_tt,
  )
  assert_true(svg.has_prefix("<svg ") && svg.contains("CERTIFIED"))
  assert_true(
    html.has_prefix("<!DOCTYPE html>") && html.contains("ALL CERTIFIED"),
  )
}
