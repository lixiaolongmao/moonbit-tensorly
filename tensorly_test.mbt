///|
fn assert_near(actual : Double, expected : Double, tol : Double) -> Unit raise {
  let diff = (actual - expected).abs()
  if diff > tol {
    fail(
      "Expected " +
      expected.to_string() +
      " (+/- " +
      tol.to_string() +
      "), got " +
      actual.to_string() +
      " (diff=" +
      diff.to_string() +
      ")",
    )
  }
}

///|
fn[T] expect_ok(res : Result[T, @tensorly.TensorError]) -> T raise {
  match res {
    Ok(v) => v
    Err(e) => fail("Unexpected TensorError: " + e.message())
  }
}

///|
fn make_analytic_rank2_3d() -> @tensorly.Tensor raise {
  let f0 = expect_ok(
    @tensorly.Tensor::matrix(4, 2, [1.0, 0.5, -0.5, 1.2, 0.8, -0.7, 0.3, 0.9]),
  )
  let f1 = expect_ok(
    @tensorly.Tensor::matrix(3, 2, [0.9, -0.4, 0.2, 1.1, -0.8, 0.6]),
  )
  let f2 = expect_ok(
    @tensorly.Tensor::matrix(3, 2, [1.1, 0.3, -0.6, 0.8, 0.5, -0.9]),
  )
  let cp = expect_ok(
    @tensorly.CpTensor::from_parts([3.0, 1.7], [f0, f1, f2], 0.0),
  )
  expect_ok(@tensorly.cp_to_tensor(cp))
}

///|
fn make_spatiotemporal_4d() -> @tensorly.Tensor raise {
  let data : Array[Double] = Array::make(4 * 3 * 3 * 4, 0.0)
  let mut idx = 0
  for i0 = 0; i0 < 4; i0 = i0 + 1 {
    for i1 = 0; i1 < 3; i1 = i1 + 1 {
      for i2 = 0; i2 < 3; i2 = i2 + 1 {
        for i3 = 0; i3 < 4; i3 = i3 + 1 {
          let a = (i0 + 1).to_double() * 0.4 + (i1 + 1).to_double() * 0.25
          let b = (i2 + 1).to_double() * 0.3 - (i3 + 1).to_double() * 0.15
          let c = ((i0 * 2 + i3) % 5).to_double() * 0.12
          data[idx] = a * b + 0.35 * c + 0.05 * (i1 * i2).to_double()
          idx = idx + 1
        }
      }
    }
  }
  expect_ok(@tensorly.Tensor::from_array([4, 3, 3, 4], data))
}

///|
test "tensor_constructors_and_accessors" {
  let t = expect_ok(
    @tensorly.Tensor::from_array([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
  )
  assert_eq(t.ndim(), 2)
  assert_eq(t.size(), 6)
  assert_eq(t.shape(), [2, 3])
  assert_eq(t.strides(), [3, 1])
  assert_near(expect_ok(t.get([1, 2])), 6.0, 1.0e-15)
  assert_near(expect_ok(t.get_mat(0, 2)), 3.0, 1.0e-15)
  let t2 = expect_ok(t.with_value([0, 1], -9.5))
  assert_near(expect_ok(t2.get([0, 1])), -9.5, 1.0e-15)
  assert_near(expect_ok(t.get([0, 1])), 2.0, 1.0e-15)
}

///|
test "tensor_rejects_invalid_shape_and_nonfinite" {
  assert_true(@tensorly.Tensor::from_array([], []) is Err(_))
  assert_true(@tensorly.Tensor::from_array([2, 0], []) is Err(_))
  assert_true(@tensorly.Tensor::from_array([2, 2], [1.0, 2.0, 3.0]) is Err(_))
  let nan_val = 0.0 / 0.0
  let inf_val = 1.0 / 0.0
  assert_true(@tensorly.Tensor::from_array([1], [nan_val]) is Err(_))
  assert_true(@tensorly.Tensor::from_array([1], [inf_val]) is Err(_))
  let t = expect_ok(@tensorly.Tensor::zeros([2, 2]))
  assert_true(t.get([2, 0]) is Err(_))
  assert_true(t.get([0]) is Err(_))
}

///|
test "tensor_arithmetic_and_norms" {
  let a = expect_ok(@tensorly.Tensor::from_array([2, 2], [1.0, 2.0, 3.0, 4.0]))
  let b = expect_ok(@tensorly.Tensor::from_array([2, 2], [2.0, -1.0, 0.5, 4.0]))
  let sum = expect_ok(a.add(b))
  assert_near(expect_ok(sum.get([0, 0])), 3.0, 1.0e-15)
  let diff = expect_ok(a.sub(b))
  assert_near(expect_ok(diff.get([0, 1])), 3.0, 1.0e-15)
  let had = expect_ok(a.hadamard(b))
  assert_near(expect_ok(had.get([1, 0])), 1.5, 1.0e-15)
  let scaled = expect_ok(a.scale(2.5))
  assert_near(scaled.frobenius_norm(), 2.5 * a.frobenius_norm(), 1.0e-13)
  assert_near(expect_ok(a.inner_product(b)), 17.5, 1.0e-14)
}

///|
test "tensor_overflow_safe_frobenius_norm" {
  let huge = expect_ok(@tensorly.Tensor::from_array([2], [3.0e200, 4.0e200]))
  assert_near(huge.frobenius_norm() / 1.0e200, 5.0, 1.0e-13)
  let tiny = expect_ok(@tensorly.Tensor::from_array([2], [3.0e-200, 4.0e-200]))
  assert_near(tiny.frobenius_norm() / 1.0e-200, 5.0, 1.0e-13)
}

///|
test "tensor_permute_and_transpose" {
  let t = expect_ok(
    @tensorly.Tensor::from_array([2, 3, 2], [
      1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
    ]),
  )
  let p = expect_ok(t.permute([2, 0, 1]))
  assert_eq(p.shape(), [2, 2, 3])
  assert_near(expect_ok(p.get([1, 0, 2])), expect_ok(t.get([0, 2, 1])), 1.0e-15)
  assert_true(t.permute([0, 0, 1]) is Err(_))
  let m = expect_ok(
    @tensorly.Tensor::matrix(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
  )
  let mt = expect_ok(m.transpose_2d())
  assert_eq(mt.shape(), [3, 2])
  assert_near(expect_ok(mt.get_mat(2, 1)), 6.0, 1.0e-15)
}

///|
test "unfold_fold_roundtrip_all_modes_3d_and_4d" {
  let data : Array[Double] = Array::make(24, 0.0)
  for i = 0; i < 24; i = i + 1 {
    data[i] = (i + 1).to_double()
  }
  let t3 = expect_ok(@tensorly.Tensor::from_array([2, 3, 4], data))
  for mode = 0; mode < 3; mode = mode + 1 {
    let unf = expect_ok(@tensorly.unfold(t3, mode))
    assert_eq(unf.shape()[0], t3.shape()[mode])
    let refolded = expect_ok(@tensorly.fold(unf, mode, t3.shape()))
    assert_near(expect_ok(t3.relative_error(refolded)), 0.0, 1.0e-15)
  }
  // Verify exact TensorLy C-order unfolding values for mode 1 of shape [2, 3, 4]
  let u1 = expect_ok(@tensorly.unfold(t3, 1))
  assert_eq(u1.shape(), [3, 8])
  assert_near(expect_ok(u1.get_mat(1, 0)), 5.0, 1.0e-15)
  assert_near(expect_ok(u1.get_mat(1, 4)), 17.0, 1.0e-15)
  // 4-D roundtrip
  let t4 = make_spatiotemporal_4d()
  for mode = 0; mode < 4; mode = mode + 1 {
    let unf = expect_ok(@tensorly.unfold(t4, mode))
    let refolded = expect_ok(@tensorly.fold(unf, mode, t4.shape()))
    assert_near(expect_ok(t4.relative_error(refolded)), 0.0, 1.0e-15)
  }
}

///|
test "mode_dot_matrix_and_vector_and_multi_mode_dot" {
  let x = make_analytic_rank2_3d()
  let m0 = expect_ok(
    @tensorly.Tensor::matrix(2, 4, [1.0, 0.5, -0.25, 0.75, -0.5, 1.0, 0.25, 0.5]),
  )
  let m2 = expect_ok(
    @tensorly.Tensor::matrix(5, 3, [
      1.0, 0.0, -1.0, 0.5, 0.5, 0.0, 0.0, 1.0, 0.5, -0.5, 0.5, 1.0, 0.2, 0.3, 0.4,
    ]),
  )
  let y_seq = expect_ok(
    @tensorly.mode_dot(expect_ok(@tensorly.mode_dot(x, m0, 0)), m2, 2),
  )
  let y_multi = expect_ok(@tensorly.multi_mode_dot(x, [m0, m2], [0, 2], false))
  assert_eq(y_multi.shape(), [2, 3, 5])
  assert_near(expect_ok(y_seq.relative_error(y_multi)), 0.0, 1.0e-14)
  // Vector contraction along mode 1
  let v1 = expect_ok(@tensorly.Tensor::vector([1.0, -2.0, 0.5]))
  let contracted = expect_ok(@tensorly.mode_dot(x, v1, 1))
  assert_eq(contracted.shape(), [4, 3])
  let expected_00 = expect_ok(x.get([0, 0, 0])) * 1.0 +
    expect_ok(x.get([0, 1, 0])) * -2.0 +
    expect_ok(x.get([0, 2, 0])) * 0.5
  assert_near(expect_ok(contracted.get([0, 0])), expected_00, 1.0e-14)
}

///|
test "kronecker_khatri_rao_and_mttkrp_exact_equivalence" {
  let a = expect_ok(@tensorly.Tensor::matrix(2, 2, [1.0, 2.0, 3.0, 4.0]))
  let b = expect_ok(@tensorly.Tensor::matrix(2, 2, [0.0, 5.0, 6.0, 7.0]))
  let kron = expect_ok(@tensorly.kronecker([a, b]))
  assert_eq(kron.shape(), [4, 4])
  assert_near(expect_ok(kron.get_mat(0, 1)), 5.0, 1.0e-15)
  assert_near(expect_ok(kron.get_mat(3, 3)), 28.0, 1.0e-15)
  let x = make_analytic_rank2_3d()
  let f0 = expect_ok(
    @tensorly.Tensor::matrix(4, 2, [0.5, 1.0, -0.3, 0.7, 1.2, -0.2, 0.4, 0.9]),
  )
  let f1 = expect_ok(
    @tensorly.Tensor::matrix(3, 2, [1.0, -0.5, 0.4, 0.8, -0.6, 0.3]),
  )
  let f2 = expect_ok(
    @tensorly.Tensor::matrix(3, 2, [0.2, 0.9, -0.7, 0.5, 1.1, -0.4]),
  )
  let factors = [f0, f1, f2]
  for mode = 0; mode < 3; mode = mode + 1 {
    let direct = expect_ok(@tensorly.mttkrp(x, factors, mode))
    let unf = expect_ok(@tensorly.unfold(x, mode))
    let kr = expect_ok(@tensorly.khatri_rao(factors, mode))
    let via_mat = expect_ok(@tensorly.matmul(unf, kr))
    assert_near(expect_ok(direct.relative_error(via_mat)), 0.0, 1.0e-14)
  }
}

///|
test "qr_thin_square_and_tall_orthogonality" {
  let a = expect_ok(
    @tensorly.Tensor::matrix(5, 3, [
      1.0, -2.0, 0.5, 3.0, 1.5, -1.0, -2.0, 4.0, 2.0, 0.5, -1.0, 3.5, 2.5, 0.5, -2.5,
    ]),
  )
  let qr = expect_ok(@tensorly.qr_thin(a))
  assert_eq(qr.q().shape(), [5, 3])
  assert_eq(qr.r().shape(), [3, 3])
  assert_true(expect_ok(@tensorly.orthogonality_defect(qr.q())) < 1.0e-14)
  let recon = expect_ok(@tensorly.matmul(qr.q(), qr.r()))
  assert_true(expect_ok(a.relative_error(recon)) < 1.0e-14)
  // Upper triangular + non-negative diagonal
  assert_true(expect_ok(qr.r().get_mat(2, 0)).abs() < 1.0e-14)
  assert_true(expect_ok(qr.r().get_mat(0, 0)) >= 0.0)
}

///|
test "sym_eigen_accuracy_and_non_symmetric_rejection" {
  let sym = expect_ok(
    @tensorly.Tensor::matrix(3, 3, [
      4.0, 1.0, -2.0, 1.0, 3.0, 0.5, -2.0, 0.5, 5.0,
    ]),
  )
  let eig = expect_ok(@tensorly.sym_eigen(sym))
  let vals = eig.eigenvalues()
  assert_true(vals[0] >= vals[1] && vals[1] >= vals[2])
  let v = eig.eigenvectors()
  assert_true(expect_ok(@tensorly.orthogonality_defect(v)) < 1.0e-14)
  // Verify A * V == V * diag(vals)
  let av = expect_ok(@tensorly.matmul(sym, v))
  let diag = expect_ok(
    @tensorly.Tensor::matrix(3, 3, [
      vals[0],
      0.0,
      0.0,
      0.0,
      vals[1],
      0.0,
      0.0,
      0.0,
      vals[2],
    ]),
  )
  let vd = expect_ok(@tensorly.matmul(v, diag))
  assert_true(expect_ok(av.relative_error(vd)) < 1.0e-14)
  let asym = expect_ok(@tensorly.Tensor::matrix(2, 2, [1.0, 2.0, 0.0, 1.0]))
  assert_true(@tensorly.sym_eigen(asym) is Err(_))
}

///|
test "svd_thin_square_tall_wide_and_rank_deficient" {
  // Tall (7 x 3 -> triggers QR preconditioning)
  let tall_data : Array[Double] = Array::make(21, 0.0)
  for i = 0; i < 7; i = i + 1 {
    tall_data[i * 3] = (i + 1).to_double() * 0.7 - 1.5
    tall_data[i * 3 + 1] = (i * 3 % 5).to_double() - 2.0
    tall_data[i * 3 + 2] = (i * i).to_double() * 0.1 - 1.0
  }
  let tall = expect_ok(@tensorly.Tensor::matrix(7, 3, tall_data))
  let svd_t = expect_ok(@tensorly.svd_thin(tall))
  assert_true(expect_ok(@tensorly.orthogonality_defect(svd_t.u())) < 1.0e-14)
  let s_t = svd_t.singular_values()
  let smat_t = expect_ok(
    @tensorly.Tensor::matrix(3, 3, [
      s_t[0],
      0.0,
      0.0,
      0.0,
      s_t[1],
      0.0,
      0.0,
      0.0,
      s_t[2],
    ]),
  )
  let recon_t = expect_ok(
    @tensorly.matmul(expect_ok(@tensorly.matmul(svd_t.u(), smat_t)), svd_t.vt()),
  )
  assert_true(expect_ok(tall.relative_error(recon_t)) < 1.0e-14)
  // Wide (3 x 6)
  let wide = expect_ok(
    @tensorly.Tensor::matrix(3, 6, [
      1.0, -0.5, 2.0, 0.3, -1.2, 0.8, 0.4, 1.5, -0.7, 2.1, 0.6, -0.9, -1.1, 0.2,
      0.9, -0.4, 1.8, 1.3,
    ]),
  )
  let svd_w = expect_ok(@tensorly.svd_thin(wide))
  assert_true(expect_ok(@tensorly.orthogonality_defect(svd_w.u())) < 1.0e-14)
  let s_w = svd_w.singular_values()
  let smat_w = expect_ok(
    @tensorly.Tensor::matrix(3, 3, [
      s_w[0],
      0.0,
      0.0,
      0.0,
      s_w[1],
      0.0,
      0.0,
      0.0,
      s_w[2],
    ]),
  )
  let recon_w = expect_ok(
    @tensorly.matmul(expect_ok(@tensorly.matmul(svd_w.u(), smat_w)), svd_w.vt()),
  )
  assert_true(expect_ok(wide.relative_error(recon_w)) < 1.0e-14)
  // Rank-1 matrix (4 x 3): trailing U columns must still be strictly orthonormal!
  let rank1 = expect_ok(
    @tensorly.Tensor::matrix(4, 3, [
      1.0, 2.0, 3.0, 2.0, 4.0, 6.0, -1.0, -2.0, -3.0, 0.5, 1.0, 1.5,
    ]),
  )
  let svd_r1 = expect_ok(@tensorly.svd_thin(rank1))
  assert_true(expect_ok(@tensorly.orthogonality_defect(svd_r1.u())) < 1.0e-14)
  assert_true(svd_r1.singular_values()[1] < 1.0e-13)
}

///|
test "truncated_svd_and_solve_linear" {
  let a = expect_ok(
    @tensorly.Tensor::matrix(3, 3, [
      3.0, 2.0, -1.0, 2.0, -2.0, 4.0, -1.0, 0.5, -1.0,
    ]),
  )
  let b = expect_ok(@tensorly.Tensor::matrix(3, 1, [1.0, -2.0, 0.0]))
  let x = expect_ok(@tensorly.solve_linear(a, b))
  assert_near(expect_ok(x.get_mat(0, 0)), 1.0, 1.0e-13)
  assert_near(expect_ok(x.get_mat(1, 0)), -2.0, 1.0e-13)
  assert_near(expect_ok(x.get_mat(2, 0)), -2.0, 1.0e-13)
  let sing = expect_ok(@tensorly.Tensor::matrix(2, 2, [1.0, 2.0, 2.0, 4.0]))
  assert_true(
    @tensorly.solve_linear(
      sing,
      expect_ok(@tensorly.Tensor::matrix(2, 1, [1.0, 2.0])),
    )
    is Err(_),
  )
  let tsvd = expect_ok(@tensorly.truncated_svd(a, 2))
  assert_eq(tsvd.u().shape(), [3, 2])
  assert_eq(tsvd.vt().shape(), [2, 3])
  assert_eq(tsvd.singular_values().length(), 2)
}

///|
test "cp_als_exact_rank2_recovery_svd_and_deterministic_init" {
  let x = make_analytic_rank2_3d()
  let cp_svd = expect_ok(
    @tensorly.parafac_als(
      x,
      @tensorly.CpConfig::new(2).with_max_iter(200).with_tol(1.0e-12),
    ),
  )
  assert_true(cp_svd.final_error() < 1.0e-10)
  assert_true(cp_svd.weights()[0].abs() >= cp_svd.weights()[1].abs())
  let cp_det1 = expect_ok(
    @tensorly.parafac_als(
      x,
      @tensorly.CpConfig::new(2)
      .with_init(@tensorly.DeterministicInit(1337))
      .with_max_iter(200)
      .with_tol(1.0e-12),
    ),
  )
  let cp_det2 = expect_ok(
    @tensorly.parafac_als(
      x,
      @tensorly.CpConfig::new(2)
      .with_init(@tensorly.DeterministicInit(1337))
      .with_max_iter(200)
      .with_tol(1.0e-12),
    ),
  )
  assert_true(cp_det1.final_error() < 1.0e-10)
  assert_near(cp_det1.final_error(), cp_det2.final_error(), 1.0e-15)
  assert_near(cp_det1.weights()[0], cp_det2.weights()[0], 1.0e-15)
}

///|
test "cp_als_fluorescence_eem_and_zero_tensor" {
  let doc = expect_ok(@tensorly.demo_fluorescence_document())
  let x = doc.tensor()
  let cp = expect_ok(
    @tensorly.parafac_als(
      x,
      @tensorly.CpConfig::new(3).with_max_iter(250).with_tol(1.0e-11),
    ),
  )
  assert_true(cp.final_error() < 1.0e-9)
  assert_true(@tensorly.cp_compression_ratio(cp) > 2.0)
  let zero_t = expect_ok(@tensorly.Tensor::zeros([3, 3, 3]))
  let cp_zero = expect_ok(
    @tensorly.parafac_als(zero_t, @tensorly.CpConfig::new(2)),
  )
  assert_near(cp_zero.final_error(), 0.0, 1.0e-15)
}

///|
test "non_negative_parafac_hals_recovery_and_negative_rejection" {
  let doc = expect_ok(@tensorly.demo_fluorescence_document())
  let x = doc.tensor()
  let ncp = expect_ok(
    @tensorly.non_negative_parafac(
      x,
      @tensorly.CpConfig::new(3).with_max_iter(350).with_tol(1.0e-10),
    ),
  )
  assert_true(ncp.final_error() < 1.0e-6)
  for w in ncp.weights() {
    assert_true(w >= 0.0)
  }
  for f in ncp.factors() {
    assert_true(f.min_value() >= 0.0)
  }
  let signed = make_analytic_rank2_3d()
  assert_true(
    @tensorly.non_negative_parafac(signed, @tensorly.CpConfig::new(2)) is Err(_),
  )
}

///|
test "cp_als_4d_tensor" {
  let x4 = make_spatiotemporal_4d()
  let cp4 = expect_ok(
    @tensorly.parafac_als(
      x4,
      @tensorly.CpConfig::new(4).with_max_iter(180).with_tol(1.0e-8),
    ),
  )
  let cert = @tensorly.audit_cp(x4, cp4, 0.05, false)
  assert_true(cert.certified())
}

///|
test "tucker_hosvd_exact_full_and_low_rank" {
  let x = make_analytic_rank2_3d()
  let t_full = expect_ok(@tensorly.hosvd(x, [4, 3, 3]))
  assert_true(t_full.final_error() < 1.0e-14)
  let t_r2 = expect_ok(@tensorly.hosvd(x, [2, 2, 2]))
  assert_true(t_r2.final_error() < 1.0e-14)
  let cert = @tensorly.audit_tucker(x, t_r2, 1.0e-12)
  assert_true(cert.certified())
  assert_true(cert.max_orthogonality_defect() < 1.0e-13)
  assert_true(cert.energy_defect() < 1.0e-13)
}

///|
test "tucker_hooi_improves_or_matches_hosvd_and_4d" {
  let x4 = make_spatiotemporal_4d()
  let h_only = expect_ok(@tensorly.hosvd(x4, [2, 2, 2, 2]))
  let hooi = expect_ok(
    @tensorly.tucker_hooi(
      x4,
      @tensorly.TuckerConfig::new([2, 2, 2, 2])
      .with_max_iter(80)
      .with_tol(1.0e-12),
    ),
  )
  assert_true(hooi.final_error() <= h_only.final_error() + 1.0e-13)
  assert_true(
    hooi.core().frobenius_norm() >= h_only.core().frobenius_norm() - 1.0e-13,
  )
  let cert = @tensorly.audit_tucker(x4, hooi, 0.15)
  assert_true(cert.certified())
}

///|
test "tucker_energy_ranks_and_tall_mode_completion" {
  let doc = expect_ok(@tensorly.demo_fluorescence_document())
  let x = doc.tensor()
  let auto_ranks = expect_ok(@tensorly.tucker_energy_ranks(x, 0.999999))
  assert_eq(auto_ranks, [3, 3, 3])
  // Tall mode edge case: shape [5, 2, 2], mode-0 unfolding is 5 x 4, requesting full rank [5, 2, 2]
  let data : Array[Double] = Array::make(20, 0.0)
  for i = 0; i < 20; i = i + 1 {
    data[i] = ((i * 7 + 3) % 11).to_double() * 0.25
  }
  let tall_t = expect_ok(@tensorly.Tensor::from_array([5, 2, 2], data))
  let tuck_full = expect_ok(@tensorly.hosvd(tall_t, [5, 2, 2]))
  let cert = @tensorly.audit_tucker(tall_t, tuck_full, 1.0e-13)
  assert_true(cert.certified())
  assert_true(@tensorly.hosvd(tall_t, [6, 2, 2]) is Err(_))
}

///|
test "tt_svd_exact_and_tolerance_bounded_3d_and_4d" {
  let x4 = make_spatiotemporal_4d()
  let tt_exact = expect_ok(@tensorly.tt_svd(x4, [], 0.0))
  assert_true(tt_exact.final_error() < 1.0e-13)
  let eps = 0.05
  let tt_tol = expect_ok(@tensorly.tt_svd(x4, [], eps))
  assert_true(tt_tol.final_error() <= eps + 1.0e-12)
  let cert = @tensorly.audit_tt(x4, tt_tol, eps + 1.0e-12)
  assert_true(cert.certified())
  // Reject invalid boundary ranks
  assert_true(@tensorly.tt_svd(x4, [2, 2, 2, 2, 1], 0.0) is Err(_))
}

///|
test "tt_norm_tt_inner_tt_add_and_tt_round_core_space" {
  let x4 = make_spatiotemporal_4d()
  let tt_a = expect_ok(@tensorly.tt_svd(x4, [], 0.0))
  let scaled_x4 = expect_ok(x4.scale(0.5))
  let tt_b = expect_ok(@tensorly.tt_svd(scaled_x4, [], 0.0))
  // Core-level norm & inner product vs dense
  let dense_norm = x4.frobenius_norm()
  let core_norm = expect_ok(@tensorly.tt_norm(tt_a))
  assert_near(core_norm, dense_norm, 1.0e-12)
  let dense_ip = expect_ok(x4.inner_product(scaled_x4))
  let core_ip = expect_ok(@tensorly.tt_inner(tt_a, tt_b))
  assert_near(core_ip, dense_ip, 1.0e-11)
  // Core-level addition doubles ranks; tt_round compresses back without error!
  let tt_sum = expect_ok(@tensorly.tt_add(tt_a, tt_b))
  assert_true(tt_sum.ranks()[1] > tt_a.ranks()[1])
  let rounded = expect_ok(@tensorly.tt_round(tt_sum, [], 1.0e-12))
  assert_true(rounded.final_error() < 1.0e-11)
  assert_true(rounded.ranks()[1] <= tt_a.ranks()[1])
  let sum_dense = expect_ok(@tensorly.tt_to_tensor(rounded))
  let expected_dense = expect_ok(x4.scale(1.5))
  assert_true(expect_ok(expected_dense.relative_error(sum_dense)) < 1.0e-12)
}

///|
test "encoding_strict_utf8_utf16le_utf16be_and_fail_closed" {
  let sample = "# TENSORLY-V1\n# NAME: enc_test\n# SHAPE: 2, 2\n1.0, 2.0\n3.0, 4.0\n"
  let b_utf8 = @tensorly.encode_utf8_bytes(sample, false)
  let b_utf8_bom = @tensorly.encode_utf8_bytes(sample, true)
  let b_u16le = @tensorly.encode_utf16_bom_bytes(sample, true)
  let b_u16be = @tensorly.encode_utf16_bom_bytes(sample, false)
  let (s1, e1) = expect_ok(@tensorly.decode_text_bytes_with_encoding(b_utf8))
  let (s2, e2) = expect_ok(
    @tensorly.decode_text_bytes_with_encoding(b_utf8_bom),
  )
  let (s3, e3) = expect_ok(@tensorly.decode_text_bytes_with_encoding(b_u16le))
  let (s4, e4) = expect_ok(@tensorly.decode_text_bytes_with_encoding(b_u16be))
  assert_eq(e1, @tensorly.Utf8)
  assert_eq(e2, @tensorly.Utf8Bom)
  assert_eq(e3, @tensorly.Utf16LeBom)
  assert_eq(e4, @tensorly.Utf16BeBom)
  assert_eq(s1, s2)
  assert_eq(s1, s3)
  assert_eq(s1, s4)
  // Reject NUL byte
  assert_true(
    @tensorly.decode_text_bytes(Bytes::from_array([b'a', (0).to_byte(), b'b']))
    is Err(_),
  )
  // Reject overlong 2-byte UTF-8 (0xC0 0xAF)
  assert_true(
    @tensorly.decode_text_bytes(
      Bytes::from_array([(0xC0).to_byte(), (0xAF).to_byte()]),
    )
    is Err(_),
  )
  // Reject UTF-8 encoded surrogate U+D800 (ED A0 80)
  assert_true(
    @tensorly.decode_text_bytes(
      Bytes::from_array([(0xED).to_byte(), (0xA0).to_byte(), (0x80).to_byte()]),
    )
    is Err(_),
  )
  // Reject odd-length UTF-16 LE BOM
  assert_true(
    @tensorly.decode_text_bytes(
      Bytes::from_array([(0xFF).to_byte(), (0xFE).to_byte(), (0x41).to_byte()]),
    )
    is Err(_),
  )
  // Reject lone high surrogate in UTF-16 LE BOM (FF FE 00 D8 41 00)
  assert_true(
    @tensorly.decode_text_bytes(
      Bytes::from_array([
        (0xFF).to_byte(),
        (0xFE).to_byte(),
        (0x00).to_byte(),
        (0xD8).to_byte(),
        (0x41).to_byte(),
        (0x00).to_byte(),
      ]),
    )
    is Err(_),
  )
  // Reject lone low surrogate in UTF-16 BE BOM (FE FF DC 00)
  assert_true(
    @tensorly.decode_text_bytes(
      Bytes::from_array([
        (0xFE).to_byte(),
        (0xFF).to_byte(),
        (0xDC).to_byte(),
        (0x00).to_byte(),
      ]),
    )
    is Err(_),
  )
}

///|
test "parser_unit_scaling_invariance_explicit_and_implicit" {
  let doc_v = expect_ok(
    @tensorly.parse_tensor_text(
      "# TENSORLY-V1\n# NAME: volt\n# UNITS: V\n# SCALE: 1.0\n# SHAPE: 2, 2, 2\n1.5, 2.5, 3.0, 4.0\n5.0, 6.0, 7.5, 8.5\n",
    ),
  )
  let doc_mv_explicit = expect_ok(
    @tensorly.parse_tensor_text(
      "# TENSORLY-V1\n# NAME: millivolt\n# UNITS: mV\n# SCALE: 0.001\n# SHAPE: 2, 2, 2\n1500.0, 2500.0, 3000.0, 4000.0\n5000.0, 6000.0, 7500.0, 8500.0\n",
    ),
  )
  let doc_mv_implicit = expect_ok(
    @tensorly.parse_tensor_text(
      "# TENSORLY-V1\n# NAME: millivolt_auto\n# UNITS: mV\n# SHAPE: 2, 2, 2\n1.5D+3, 2.5D+3, 3.0D+3, 4.0D+3\n5.0D+3, 6.0D+3, 7.5D+3, 8.5D+3\n",
    ),
  )
  assert_true(
    expect_ok(doc_v.tensor().relative_error(doc_mv_explicit.tensor())) < 1.0e-14,
  )
  assert_true(
    expect_ok(doc_v.tensor().relative_error(doc_mv_implicit.tensor())) < 1.0e-14,
  )
  // Unrecognized unit without explicit SCALE must fail closed!
  assert_true(
    @tensorly.parse_tensor_text(
      "# TENSORLY-V1\n# UNITS: furlongs\n# SHAPE: 2\n1.0, 2.0\n",
    )
    is Err(_),
  )
}

///|
test "parser_fortran_order_coo_and_fail_closed_directives" {
  // C-order [2, 3]: [[1, 2, 3], [4, 5, 6]] -> F-order flat: 1, 4, 2, 5, 3, 6
  let doc_c = expect_ok(
    @tensorly.parse_tensor_text("# SHAPE: 2, 3\n# ORDER: C\n1, 2, 3, 4, 5, 6\n"),
  )
  let doc_f = expect_ok(
    @tensorly.parse_tensor_text("# SHAPE: 2, 3\n# ORDER: F\n1, 4, 2, 5, 3, 6\n"),
  )
  assert_near(
    expect_ok(doc_c.tensor().relative_error(doc_f.tensor())),
    0.0,
    1.0e-15,
  )
  // COO format
  let doc_coo = expect_ok(
    @tensorly.parse_tensor_text(
      "# SHAPE: 2, 2, 2\n# FORMAT: coo\n0, 0, 1, 3.5\n1, 1, 0, -2.0\n",
    ),
  )
  assert_near(expect_ok(doc_coo.tensor().get([0, 0, 1])), 3.5, 1.0e-15)
  assert_near(expect_ok(doc_coo.tensor().get([1, 1, 0])), -2.0, 1.0e-15)
  assert_near(expect_ok(doc_coo.tensor().get([0, 0, 0])), 0.0, 1.0e-15)
  // Reject unknown directive, bad ORDER, duplicate COO, OOB COO
  assert_true(
    @tensorly.parse_tensor_text("# SHAPE: 2\n# ENDIAN: big\n1, 2\n") is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_text("# SHAPE: 2\n# ORDER: X\n1, 2\n") is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_text(
      "# SHAPE: 2, 2\n# FORMAT: coo\n0, 0, 1.0\n0, 0, 2.0\n",
    )
    is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_text("# SHAPE: 2, 2\n# FORMAT: coo\n0, 5, 1.0\n")
    is Err(_),
  )
}

///|
test "parser_json_object_nested_and_roundtrip" {
  let doc = expect_ok(@tensorly.demo_fluorescence_document())
  let js_str = @tensorly.serialize_tensor_json(doc)
  let reparsed = expect_ok(@tensorly.parse_tensor_json(js_str))
  assert_true(
    expect_ok(doc.tensor().relative_error(reparsed.tensor())) < 1.0e-14,
  )
  // Nested array auto shape inference
  let nested = expect_ok(
    @tensorly.parse_tensor_json("[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]"),
  )
  assert_eq(nested.tensor().shape(), [2, 2, 2])
  assert_near(expect_ok(nested.tensor().get([1, 1, 0])), 7.0, 1.0e-15)
  // Fail closed on ragged array, unknown JSON key, trailing garbage
  assert_true(@tensorly.parse_tensor_json("[[1, 2], [3]]") is Err(_))
  assert_true(
    @tensorly.parse_tensor_json(
      "{\"shape\": [2], \"data\": [1, 2], \"endian\": \"le\"}",
    )
    is Err(_),
  )
  assert_true(@tensorly.parse_tensor_json("[1, 2] trailing") is Err(_))
}

///|
test "mode_spectra_diagnostics" {
  let x = make_analytic_rank2_3d()
  let spectra = expect_ok(@tensorly.compute_mode_spectra(x))
  assert_eq(spectra.length(), 3)
  for m = 0; m < 3; m = m + 1 {
    assert_eq(spectra[m].numerical_rank(), 2)
    assert_near(spectra[m].frobenius_norm(), x.frobenius_norm(), 1.0e-13)
    assert_near(spectra[m].cumulative_energy()[1], 1.0, 1.0e-12)
  }
}

///|
test "cp_from_parts_validation_and_normalization" {
  let f0 = expect_ok(
    @tensorly.Tensor::matrix(3, 2, [3.0, 0.0, 4.0, 0.0, 0.0, 2.0]),
  )
  let f1 = expect_ok(@tensorly.Tensor::matrix(2, 2, [0.0, 3.0, -2.0, 0.0]))
  let cp = expect_ok(@tensorly.CpTensor::from_parts([1.0, 5.0], [f0, f1], 0.0))
  let norm = expect_ok(@tensorly.cp_normalize(cp))
  let r1 = expect_ok(@tensorly.cp_to_tensor(cp))
  let r2 = expect_ok(@tensorly.cp_to_tensor(norm))
  assert_true(expect_ok(r1.relative_error(r2)) < 1.0e-14)
  assert_true(norm.weights()[0].abs() >= norm.weights()[1].abs())
  // Mismatched rank fails closed
  let bad_f = expect_ok(
    @tensorly.Tensor::matrix(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
  )
  assert_true(
    @tensorly.CpTensor::from_parts([1.0, 2.0], [f0, bad_f], 0.0) is Err(_),
  )
}

///|
test "tt_from_parts_validation_and_scale" {
  let c0 = expect_ok(
    @tensorly.Tensor::from_array([1, 2, 2], [1.0, 0.0, 0.0, 1.0]),
  )
  let c1 = expect_ok(
    @tensorly.Tensor::from_array([2, 2, 1], [2.0, 3.0, 4.0, 5.0]),
  )
  let tt = expect_ok(@tensorly.TtTensor::from_parts([c0, c1], 0.0))
  let dense = expect_ok(@tensorly.tt_to_tensor(tt))
  assert_eq(dense.shape(), [2, 2])
  assert_near(expect_ok(dense.get([0, 0])), 2.0, 1.0e-15)
  assert_near(expect_ok(dense.get([1, 1])), 5.0, 1.0e-15)
  let scaled = expect_ok(@tensorly.tt_scale(tt, -3.0))
  let s_dense = expect_ok(@tensorly.tt_to_tensor(scaled))
  assert_near(expect_ok(s_dense.get([1, 1])), -15.0, 1.0e-15)
  // Broken bond linkage fails closed
  let bad_c1 = expect_ok(
    @tensorly.Tensor::from_array([3, 2, 1], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
  )
  assert_true(@tensorly.TtTensor::from_parts([c0, bad_c1], 0.0) is Err(_))
}

///|
test "format_fixed_and_format_sci_determinism" {
  assert_eq(@tensorly.format_fixed(3.14159265, 4), "3.1416")
  assert_eq(@tensorly.format_fixed(-0.0, 3), "0.000")
  assert_eq(@tensorly.format_fixed(-12.5, 2), "-12.50")
  assert_eq(@tensorly.format_sci(0.0, 3), "0.000e+00")
  assert_eq(@tensorly.format_sci(1234.5, 3), "1.235e+03")
  assert_eq(@tensorly.format_sci(-0.00456, 2), "-4.56e-03")
}

///|
test "error_codes_and_messages_exhaustive" {
  let e1 = @tensorly.EmptyShape("x")
  let e2 = @tensorly.ParseError(7, "bad")
  let e3 = @tensorly.SizeLimitExceeded(20, 16)
  let e4 = @tensorly.EncodingError("utf8")
  assert_eq(e1.code(), "EMPTY_SHAPE")
  assert_eq(e2.code(), "PARSE_ERROR")
  assert_true(e2.message().contains("Line 7"))
  assert_eq(e3.code(), "SIZE_LIMIT_EXCEEDED")
  assert_eq(e4.code(), "ENCODING_ERROR")
  let js = @tensorly.error_to_json(e2)
  assert_true(js.contains("lixiaolongmao.tensorly.v1"))
  assert_true(js.contains("PARSE_ERROR"))
}

///|
test "cp_1d_and_overcomplete_rank" {
  let v = expect_ok(@tensorly.Tensor::vector([3.0, -4.0, 5.0]))
  let cp1 = expect_ok(@tensorly.parafac_als(v, @tensorly.CpConfig::new(2)))
  assert_near(cp1.final_error(), 0.0, 1.0e-14)
  // Overcomplete rank R=4 on a 3 x 3 x 3 tensor
  let data : Array[Double] = Array::make(27, 0.0)
  for i = 0; i < 27; i = i + 1 {
    data[i] = ((i * 5 + 1) % 7).to_double() - 3.0
  }
  let t3 = expect_ok(@tensorly.Tensor::from_array([3, 3, 3], data))
  let cp_over = expect_ok(
    @tensorly.parafac_als(
      t3,
      @tensorly.CpConfig::new(4).with_max_iter(120).with_tol(1.0e-7),
    ),
  )
  let cert = @tensorly.audit_cp(t3, cp_over, 0.35, false)
  assert_true(cert.certified())
}

///|
test "tucker_from_parts_validation_and_1d" {
  let v = expect_ok(@tensorly.Tensor::vector([2.0, -3.0, 6.0]))
  let t1 = expect_ok(@tensorly.hosvd(v, [1]))
  assert_true(t1.final_error() < 1.0e-14)
  let core = expect_ok(
    @tensorly.Tensor::from_array([2, 2], [1.0, 0.0, 0.0, 1.0]),
  )
  let f0 = expect_ok(@tensorly.Tensor::eye(2))
  let bad_f1 = expect_ok(@tensorly.Tensor::eye(3))
  assert_true(
    @tensorly.TuckerTensor::from_parts(core, [f0, bad_f1], 0.0) is Err(_),
  )
}

///|
test "tt_1d_and_wide_core_orthogonalization" {
  let v = expect_ok(@tensorly.Tensor::vector([1.5, -2.5, 3.5]))
  let tt1 = expect_ok(@tensorly.tt_svd(v, [1, 1], 0.0))
  assert_near(expect_ok(@tensorly.tt_norm(tt1)), v.frobenius_norm(), 1.0e-14)
  // Over-parameterized TT where r_k > I_k * r_{k+1} (tests SVD fallback in tt_right_orthogonalize)
  let c0 = expect_ok(
    @tensorly.Tensor::from_array([1, 2, 4], [
      1.0, 0.5, -0.2, 0.3, 0.4, -0.6, 0.8, 0.1,
    ]),
  )
  let c1 = expect_ok(
    @tensorly.Tensor::from_array([4, 2, 1], [
      0.5, -0.3, 1.0, 0.2, -0.4, 0.7, 0.3, 0.9,
    ]),
  )
  let wide_tt = expect_ok(@tensorly.TtTensor::from_parts([c0, c1], 0.0))
  let dense = expect_ok(@tensorly.tt_to_tensor(wide_tt))
  assert_near(
    expect_ok(@tensorly.tt_norm(wide_tt)),
    dense.frobenius_norm(),
    1.0e-13,
  )
  let rounded = expect_ok(@tensorly.tt_round(wide_tt, [], 1.0e-12))
  assert_true(rounded.ranks()[1] <= 2)
  assert_true(rounded.final_error() < 1.0e-12)
}

///|
test "tensor_json_and_text_parse_auto_dispatch" {
  let txt = "# TENSORLY-V1\n# NAME: auto_t\n# SHAPE: 2, 2\n1, 2\n3, 4\n"
  let js = "{\"name\": \"auto_j\", \"shape\": [2, 2], \"data\": [1, 2, 3, 4]}"
  let d1 = expect_ok(@tensorly.parse_tensor_auto(txt))
  let d2 = expect_ok(@tensorly.parse_tensor_auto(js))
  assert_near(expect_ok(d1.tensor().relative_error(d2.tensor())), 0.0, 1.0e-15)
  assert_true(@tensorly.parse_tensor_auto("   \n  ") is Err(_))
}

///|
test "tensor_info_unfold_cp_tucker_tt_diff_json_schemas" {
  let doc = expect_ok(@tensorly.demo_fluorescence_document())
  let x = doc.tensor()
  let spectra = expect_ok(@tensorly.compute_mode_spectra(x))
  let info_js = @tensorly.tensor_info_to_json(doc, spectra)
  assert_true(info_js.contains("lixiaolongmao.tensorly.v1"))
  assert_true(info_js.contains("\"command\": \"info\""))
  let unf = expect_ok(@tensorly.unfold(x, 0))
  let unf_js = @tensorly.unfold_to_json(doc, 0, unf)
  assert_true(unf_js.contains("\"command\": \"unfold\""))
  let cp = expect_ok(
    @tensorly.parafac_als(x, @tensorly.CpConfig::new(3).with_max_iter(150)),
  )
  let cp_cert = @tensorly.audit_cp(x, cp, 1.0e-4, false)
  assert_true(
    @tensorly.cp_to_json(doc, cp, cp_cert, false).contains(
      "\"command\": \"cp\"",
    ),
  )
  let tuck = expect_ok(@tensorly.hosvd(x, [3, 3, 3]))
  let tuck_cert = @tensorly.audit_tucker(x, tuck, 1.0e-10)
  assert_true(
    @tensorly.tucker_to_json(doc, tuck, tuck_cert, false).contains(
      "\"algorithm\": \"hosvd\"",
    ),
  )
  let tt = expect_ok(@tensorly.tt_svd(x, [1, 3, 3, 1], 0.0))
  let tt_cert = @tensorly.audit_tt(x, tt, 1.0e-10)
  assert_true(
    @tensorly.tt_to_json(doc, tt, tt_cert, "tt").contains("\"command\": \"tt\""),
  )
  let diff_js = @tensorly.diff_to_json(doc, doc, 0.0, 0.0, 1.0e-12, true)
  assert_true(diff_js.contains("\"passed\": true"))
}

///|
test "linalg_svd_zero_matrix_and_ridge_pinv_fallback" {
  let z = expect_ok(@tensorly.Tensor::zeros([3, 2]))
  let svd_z = expect_ok(@tensorly.svd_thin(z))
  assert_near(svd_z.singular_values()[0], 0.0, 1.0e-15)
  assert_true(expect_ok(@tensorly.orthogonality_defect(svd_z.u())) < 1.0e-14)
  // Rank-deficient Gramian solved cleanly via SVD pseudoinverse fallback
  let gram = expect_ok(@tensorly.Tensor::matrix(2, 2, [1.0, 1.0, 1.0, 1.0]))
  let rhs = expect_ok(@tensorly.Tensor::matrix(2, 1, [2.0, 2.0]))
  let sol = expect_ok(@tensorly.solve_regularized_or_pinv(gram, rhs, 0.0))
  let check = expect_ok(@tensorly.matmul(gram, sol))
  assert_true(expect_ok(rhs.relative_error(check)) < 1.0e-12)
}

///|
test "tensor_full_ones_eye_and_shape_mismatches" {
  let f = expect_ok(@tensorly.Tensor::full([2, 3], 4.5))
  assert_near(expect_ok(f.get([1, 2])), 4.5, 1.0e-15)
  let o = expect_ok(@tensorly.Tensor::ones([2, 2]))
  let e = expect_ok(@tensorly.Tensor::eye(2))
  assert_near(expect_ok(o.inner_product(e)), 2.0, 1.0e-15)
  assert_true(f.add(o) is Err(_))
  assert_true(f.sub(o) is Err(_))
  assert_true(f.hadamard(o) is Err(_))
  assert_true(f.inner_product(o) is Err(_))
  assert_true(@tensorly.matmul(o, f) is Ok(_))
  assert_true(@tensorly.matmul(f, o) is Err(_))
}

///|
test "parser_rejects_bad_numeric_tokens_and_missing_shape" {
  assert_true(@tensorly.parse_tensor_text("1.0, 2.0\n") is Err(_))
  assert_true(@tensorly.parse_tensor_text("# SHAPE: 2\n1.0, NaN\n") is Err(_))
  assert_true(
    @tensorly.parse_tensor_text("# SHAPE: 2\n1.0, 2.0abc\n") is Err(_),
  )
  assert_true(@tensorly.parse_tensor_text("# SHAPE: 2\n1.0, 2e\n") is Err(_))
  assert_true(
    @tensorly.parse_tensor_text("# SHAPE: 2\n# SCALE: -1.0\n1.0, 2.0\n")
    is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_text("# SHAPE: 2\n# VERSION: 99\n1.0, 2.0\n")
    is Err(_),
  )
}

///|
test "json_parser_escapes_and_strict_rejections" {
  let doc = expect_ok(
    @tensorly.parse_tensor_json(
      "{\"format\": \"tensorly-v1\", \"name\": \"line1\\n\\\"quoted\\\"\\u0041\", \"units\": \"cm\", \"shape\": [2], \"data\": [100, 200]}",
    ),
  )
  assert_true(doc.name().contains("quoted"))
  assert_true(doc.name().contains("A"))
  // cm -> 0.01 m scaling
  assert_near(expect_ok(doc.tensor().get([0])), 1.0, 1.0e-14)
  assert_near(expect_ok(doc.tensor().get([1])), 2.0, 1.0e-14)
  // Reject invalid JSON escapes, NUL escape, surrogate escape, missing data
  assert_true(
    @tensorly.parse_tensor_json("{\"name\": \"\\u0000\", \"data\": [1]}")
    is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_json("{\"name\": \"\\uD800\", \"data\": [1]}")
    is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_json("{\"name\": \"x\", \"shape\": [1]}") is Err(_),
  )
  assert_true(
    @tensorly.parse_tensor_json("{\"shape\": [1.5], \"data\": [1]}") is Err(_),
  )
}

///|
test "mode_dot_error_boundaries_and_1d_dot" {
  let v1 = expect_ok(@tensorly.Tensor::vector([1.0, 2.0, 3.0]))
  let v2 = expect_ok(@tensorly.Tensor::vector([4.0, 5.0, 6.0]))
  let dot = expect_ok(@tensorly.mode_dot(v1, v2, 0))
  assert_eq(dot.shape(), [1])
  assert_near(expect_ok(dot.get([0])), 32.0, 1.0e-14)
  assert_true(@tensorly.mode_dot(v1, v2, 1) is Err(_))
  let bad_v = expect_ok(@tensorly.Tensor::vector([1.0, 2.0]))
  assert_true(@tensorly.mode_dot(v1, bad_v, 0) is Err(_))
}

///|
test "tensor_bytes_utf16_be_and_crlf_normalization" {
  let crlf_text = "# TENSORLY-V1\r\n# NAME: crlf_win\r\n# UNITS: mm\r\n# SHAPE: 2, 2\r\n1000, 2000\r\n3000, 4000\r\n"
  let be_bytes = @tensorly.encode_utf16_bom_bytes(crlf_text, false)
  let doc = expect_ok(@tensorly.parse_tensor_bytes(be_bytes))
  assert_eq(doc.name(), "crlf_win")
  assert_near(expect_ok(doc.tensor().get([0, 0])), 1.0, 1.0e-14)
  assert_near(expect_ok(doc.tensor().get([1, 1])), 4.0, 1.0e-14)
}

///|
test "kronecker_and_khatri_rao_error_boundaries" {
  let m2 = expect_ok(@tensorly.Tensor::matrix(2, 2, [1.0, 2.0, 3.0, 4.0]))
  let m3 = expect_ok(
    @tensorly.Tensor::matrix(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
  )
  let v = expect_ok(@tensorly.Tensor::vector([1.0, 2.0]))
  assert_true(@tensorly.kronecker([]) is Err(_))
  assert_true(@tensorly.kronecker([v]) is Err(_))
  assert_true(@tensorly.khatri_rao([m2], 0) is Err(_))
  assert_true(@tensorly.khatri_rao([m2, m3], -1) is Err(_))
}

///|
test "tucker_hosvd_and_hooi_parameter_validation" {
  let x = make_analytic_rank2_3d()
  assert_true(@tensorly.hosvd(x, [2, 2]) is Err(_))
  assert_true(@tensorly.hosvd(x, [0, 2, 2]) is Err(_))
  assert_true(
    @tensorly.tucker_hooi(
      x,
      @tensorly.TuckerConfig::new([2, 2, 2]).with_max_iter(0),
    )
    is Err(_),
  )
  assert_true(
    @tensorly.tucker_hooi(
      x,
      @tensorly.TuckerConfig::new([2, 2, 2]).with_tol(-1.0),
    )
    is Err(_),
  )
  assert_true(@tensorly.tucker_energy_ranks(x, 0.0) is Err(_))
  assert_true(@tensorly.tucker_energy_ranks(x, 1.5) is Err(_))
}

///|
test "cp_config_validation_and_accessors" {
  let cfg = @tensorly.CpConfig::new(3)
    .with_init(@tensorly.DeterministicInit(7))
    .with_max_iter(50)
    .with_tol(1.0e-6)
    .with_ridge(1.0e-10)
    .with_normalize(false)
  assert_eq(cfg.rank(), 3)
  assert_eq(cfg.init(), @tensorly.DeterministicInit(7))
  assert_eq(cfg.n_iter_max(), 50)
  assert_near(cfg.tol(), 1.0e-6, 1.0e-15)
  assert_near(cfg.ridge(), 1.0e-10, 1.0e-15)
  assert_eq(cfg.normalize_factors(), false)
  let x = make_analytic_rank2_3d()
  assert_true(@tensorly.parafac_als(x, @tensorly.CpConfig::new(0)) is Err(_))
  assert_true(
    @tensorly.parafac_als(x, @tensorly.CpConfig::new(2).with_max_iter(0))
    is Err(_),
  )
  assert_true(
    @tensorly.parafac_als(x, @tensorly.CpConfig::new(2).with_ridge(-1.0))
    is Err(_),
  )
}

///|
test "tt_config_validation_and_error_boundaries" {
  let x = make_analytic_rank2_3d()
  assert_true(@tensorly.tt_svd(x, [1, 2, 1], 0.0) is Err(_))
  assert_true(@tensorly.tt_svd(x, [1, 0, 2, 1], 0.0) is Err(_))
  assert_true(@tensorly.tt_svd(x, [], -0.1) is Err(_))
  let tt1 = expect_ok(@tensorly.tt_svd(x, [], 0.0))
  let y = expect_ok(@tensorly.Tensor::ones([2, 2, 2]))
  let tt2 = expect_ok(@tensorly.tt_svd(y, [], 0.0))
  assert_true(@tensorly.tt_inner(tt1, tt2) is Err(_))
  assert_true(@tensorly.tt_add(tt1, tt2) is Err(_))
  assert_true(@tensorly.tt_round(tt1, [], -1.0) is Err(_))
}

///|
test "tensor_reshape_and_dim_and_get_flat" {
  let t = expect_ok(
    @tensorly.Tensor::from_array([2, 3], [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
  )
  assert_eq(expect_ok(t.dim(0)), 2)
  assert_eq(expect_ok(t.dim(1)), 3)
  assert_true(t.dim(2) is Err(_))
  assert_near(expect_ok(t.get_flat(4)), 50.0, 1.0e-15)
  assert_true(t.get_flat(6) is Err(_))
  let r = expect_ok(t.reshape([3, 2]))
  assert_eq(r.shape(), [3, 2])
  assert_near(expect_ok(r.get([2, 0])), 50.0, 1.0e-15)
  assert_true(t.reshape([2, 2]) is Err(_))
}

///|
test "tucker_config_accessors_and_hosvd_mode" {
  let cfg = @tensorly.TuckerConfig::new([2, 2, 2])
    .with_max_iter(40)
    .with_tol(1.0e-9)
    .with_hooi(false)
  assert_eq(cfg.ranks(), [2, 2, 2])
  assert_eq(cfg.n_iter_max(), 40)
  assert_near(cfg.tol(), 1.0e-9, 1.0e-15)
  assert_eq(cfg.use_hooi(), false)
  let x = make_analytic_rank2_3d()
  let res = expect_ok(@tensorly.tucker_hooi(x, cfg))
  assert_eq(res.iterations(), 1)
  assert_true(res.final_error() < 1.0e-13)
}

///|
test "matmul_variants_and_orthogonality_defect_errors" {
  let a = expect_ok(
    @tensorly.Tensor::matrix(3, 2, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
  )
  let b = expect_ok(
    @tensorly.Tensor::matrix(3, 2, [2.0, 0.0, 1.0, -1.0, 0.5, 3.0]),
  )
  let atb = expect_ok(@tensorly.matmul_at_b(a, b))
  assert_eq(atb.shape(), [2, 2])
  let abt = expect_ok(@tensorly.matmul_a_bt(a, b))
  assert_eq(abt.shape(), [3, 3])
  let v = expect_ok(@tensorly.Tensor::vector([1.0, 2.0]))
  assert_true(@tensorly.orthogonality_defect(v) is Err(_))
}

///|
test "encoding_utf8_3byte_and_4byte_unicode_roundtrip" {
  let uni = "# TENSORLY-V1\n# NAME: 张量_αβγ_🧮\n# SHAPE: 2\n1.25, 2.75\n"
  for enc_mode = 0; enc_mode < 4; enc_mode = enc_mode + 1 {
    let raw = match enc_mode {
      0 => @tensorly.encode_utf8_bytes(uni, false)
      1 => @tensorly.encode_utf8_bytes(uni, true)
      2 => @tensorly.encode_utf16_bom_bytes(uni, true)
      _ => @tensorly.encode_utf16_bom_bytes(uni, false)
    }
    let doc = expect_ok(@tensorly.parse_tensor_bytes(raw))
    assert_eq(doc.name(), "张量_αβγ_🧮")
    assert_near(expect_ok(doc.tensor().get([0])), 1.25, 1.0e-15)
    assert_near(expect_ok(doc.tensor().get([1])), 2.75, 1.0e-15)
  }
}

///|
test "encoding_rejects_truncated_and_out_of_range_utf8" {
  // Truncated 2-byte, 3-byte, 4-byte
  assert_true(
    @tensorly.decode_text_bytes(Bytes::from_array([(0xC2).to_byte()])) is Err(_),
  )
  assert_true(
    @tensorly.decode_text_bytes(
      Bytes::from_array([(0xE2).to_byte(), (0x82).to_byte()]),
    )
    is Err(_),
  )
  assert_true(
    @tensorly.decode_text_bytes(
      Bytes::from_array([(0xF0).to_byte(), (0x9F).to_byte(), (0x98).to_byte()]),
    )
    is Err(_),
  )
  // Overlong 3-byte (E0 80 AF) and 4-byte (F0 80 80 AF)
  assert_true(
    @tensorly.decode_text_bytes(
      Bytes::from_array([(0xE0).to_byte(), (0x80).to_byte(), (0xAF).to_byte()]),
    )
    is Err(_),
  )
  assert_true(
    @tensorly.decode_text_bytes(
      Bytes::from_array([
        (0xF0).to_byte(),
        (0x80).to_byte(),
        (0x80).to_byte(),
        (0xAF).to_byte(),
      ]),
    )
    is Err(_),
  )
  // Above U+10FFFF (F4 90 80 80)
  assert_true(
    @tensorly.decode_text_bytes(
      Bytes::from_array([
        (0xF4).to_byte(),
        (0x90).to_byte(),
        (0x80).to_byte(),
        (0x80).to_byte(),
      ]),
    )
    is Err(_),
  )
  // Stray continuation byte (0x80)
  assert_true(
    @tensorly.decode_text_bytes(Bytes::from_array([(0x80).to_byte()])) is Err(_),
  )
}

///|
test "tucker_hosvd_and_tt_svd_unit_scaling_invariance" {
  let doc_v = expect_ok(@tensorly.demo_fluorescence_document())
  let x_v = doc_v.tensor()
  let scaled_raw = expect_ok(x_v.scale(1000.0))
  let mv_doc_tmp = expect_ok(
    @tensorly.TensorDocument::new("eem_mv", "mV", 1.0, "C", scaled_raw),
  )
  let mv_txt = @tensorly.serialize_tensor_text(mv_doc_tmp).replace(
    old="# SCALE: 1.0",
    new="# SCALE: 0.001",
  )
  let doc_mv = expect_ok(@tensorly.parse_tensor_text(mv_txt))
  assert_true(expect_ok(x_v.relative_error(doc_mv.tensor())) < 1.0e-14)
  let t_v = expect_ok(
    @tensorly.tucker_hooi(x_v, @tensorly.TuckerConfig::new([3, 3, 3])),
  )
  let t_mv = expect_ok(
    @tensorly.tucker_hooi(
      doc_mv.tensor(),
      @tensorly.TuckerConfig::new([3, 3, 3]),
    ),
  )
  assert_near(
    t_v.core().frobenius_norm(),
    t_mv.core().frobenius_norm(),
    1.0e-13,
  )
  let tt_v = expect_ok(@tensorly.tt_svd(x_v, [1, 3, 3, 1], 0.0))
  let tt_mv = expect_ok(@tensorly.tt_svd(doc_mv.tensor(), [1, 3, 3, 1], 0.0))
  assert_near(
    expect_ok(@tensorly.tt_norm(tt_v)),
    expect_ok(@tensorly.tt_norm(tt_mv)),
    1.0e-13,
  )
}

///|
test "svd_ill_conditioned_small_singular_values" {
  // Construct U * diag([1.0, 1e-6, 1e-11]) * V^T using exact orthogonal Householder matrices
  // One-sided Jacobi SVD must resolve 1e-11 accurately (unlike normal-equations A^T A which loses everything < 1e-8)!
  let a_base = expect_ok(
    @tensorly.Tensor::matrix(3, 3, [
      1.0, 2.0, -1.0, -2.0, 1.0, 3.0, 0.5, -1.5, 2.0,
    ]),
  )
  let q_u = expect_ok(@tensorly.qr_thin(a_base)).q()
  let b_base = expect_ok(
    @tensorly.Tensor::matrix(3, 3, [
      2.0, -1.0, 0.5, 1.0, 3.0, -2.0, -1.0, 0.5, 1.5,
    ]),
  )
  let q_v = expect_ok(@tensorly.qr_thin(b_base)).q()
  let s_diag = expect_ok(
    @tensorly.Tensor::matrix(3, 3, [
      1.0, 0.0, 0.0, 0.0, 1.0e-6, 0.0, 0.0, 0.0, 1.0e-11,
    ]),
  )
  let mat = expect_ok(
    @tensorly.matmul(
      expect_ok(@tensorly.matmul(q_u, s_diag)),
      expect_ok(q_v.transpose_2d()),
    ),
  )
  let svd = expect_ok(@tensorly.svd_thin(mat))
  let s = svd.singular_values()
  assert_near(s[0], 1.0, 1.0e-13)
  assert_near(s[1], 1.0e-6, 1.0e-14)
  assert_near(s[2], 1.0e-11, 1.0e-14)
}

///|
test "tt_round_preserves_inner_product_and_reduces_rank" {
  let doc = expect_ok(@tensorly.demo_fluorescence_document())
  let x = doc.tensor()
  let tt = expect_ok(@tensorly.tt_svd(x, [], 0.0))
  let tt_dup = expect_ok(@tensorly.tt_add(tt, tt))
  let rounded = expect_ok(@tensorly.tt_round(tt_dup, [1, 3, 3, 1], 1.0e-10))
  assert_eq(rounded.ranks(), [1, 3, 3, 1])
  let expected_norm = 2.0 * x.frobenius_norm()
  assert_near(expect_ok(@tensorly.tt_norm(rounded)), expected_norm, 1.0e-11)
}

///|
test "non_negative_cp_zero_tensor_and_deterministic_init" {
  let z = expect_ok(@tensorly.Tensor::zeros([3, 3, 2]))
  let ncp_z = expect_ok(
    @tensorly.non_negative_parafac(z, @tensorly.CpConfig::new(2)),
  )
  assert_near(ncp_z.final_error(), 0.0, 1.0e-15)
  let doc = expect_ok(@tensorly.demo_fluorescence_document())
  let ncp_det = expect_ok(
    @tensorly.non_negative_parafac(
      doc.tensor(),
      @tensorly.CpConfig::new(3)
      .with_init(@tensorly.DeterministicInit(99))
      .with_max_iter(350)
      .with_tol(1.0e-9),
    ),
  )
  let cert = @tensorly.audit_cp(doc.tensor(), ncp_det, 1.0e-3, true)
  assert_true(cert.certified())
}

///|
test "serialize_text_roundtrip_and_document_validation" {
  let doc = expect_ok(@tensorly.demo_fluorescence_document())
  let txt = @tensorly.serialize_tensor_text(doc)
  let reparsed = expect_ok(@tensorly.parse_tensor_text(txt))
  assert_eq(reparsed.name(), doc.name())
  assert_eq(reparsed.units(), doc.units())
  assert_true(
    expect_ok(doc.tensor().relative_error(reparsed.tensor())) < 1.0e-14,
  )
  assert_true(
    @tensorly.TensorDocument::new("x", "V", 0.0, "C", doc.tensor()) is Err(_),
  )
  assert_true(
    @tensorly.TensorDocument::new("x", "V", 1.0, "Z", doc.tensor()) is Err(_),
  )
}

///|
test "tucker_hosvd_compression_ratio_and_param_count" {
  let x4 = make_spatiotemporal_4d()
  let tuck = expect_ok(@tensorly.hosvd(x4, [2, 2, 2, 2]))
  // core = 16, factors = 8 + 6 + 6 + 8 = 28 -> total 44 vs original 144
  assert_eq(tuck.param_count(), 44)
  assert_near(@tensorly.tucker_compression_ratio(tuck), 144.0 / 44.0, 1.0e-12)
}

///|
test "tt_compression_ratio_and_param_count" {
  let x4 = make_spatiotemporal_4d()
  let tt = expect_ok(@tensorly.tt_svd(x4, [1, 2, 2, 2, 1], 0.0))
  // cores: 1*4*2 + 2*3*2 + 2*3*2 + 2*4*1 = 8 + 12 + 12 + 8 = 40 vs 144
  assert_eq(tt.param_count(), 40)
  assert_near(@tensorly.tt_compression_ratio(tt), 144.0 / 40.0, 1.0e-12)
}

///|
test "cp_compression_ratio_and_param_count" {
  let x4 = make_spatiotemporal_4d()
  let cp = expect_ok(
    @tensorly.parafac_als(x4, @tensorly.CpConfig::new(3).with_max_iter(50)),
  )
  // params = 3 + 3 * (4 + 3 + 3 + 4) = 45 vs 144
  assert_eq(cp.param_count(), 45)
  assert_near(@tensorly.cp_compression_ratio(cp), 144.0 / 45.0, 1.0e-12)
}

///|
test "unfold_fold_error_boundaries" {
  let t = expect_ok(@tensorly.Tensor::zeros([2, 3, 4]))
  assert_true(@tensorly.unfold(t, -1) is Err(_))
  assert_true(@tensorly.unfold(t, 3) is Err(_))
  let unf = expect_ok(@tensorly.unfold(t, 0))
  assert_true(@tensorly.fold(unf, 1, [2, 3, 4]) is Err(_))
  assert_true(@tensorly.fold(t, 0, [2, 3, 4]) is Err(_))
}

///|
test "mttkrp_error_boundaries" {
  let t = expect_ok(@tensorly.Tensor::zeros([2, 3, 2]))
  let f0 = expect_ok(@tensorly.Tensor::ones([2, 2]))
  let f1 = expect_ok(@tensorly.Tensor::ones([3, 2]))
  let f2_bad = expect_ok(@tensorly.Tensor::ones([4, 2]))
  assert_true(@tensorly.mttkrp(t, [f0, f1], 0) is Err(_))
  assert_true(@tensorly.mttkrp(t, [f0, f1, f2_bad], 0) is Err(_))
  assert_true(@tensorly.mttkrp(t, [f0, f1, f0], 5) is Err(_))
}

///|
test "qr_and_svd_invalid_inputs" {
  let v = expect_ok(@tensorly.Tensor::vector([1.0, 2.0, 3.0]))
  let wide = expect_ok(
    @tensorly.Tensor::matrix(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
  )
  assert_true(@tensorly.qr_thin(v) is Err(_))
  assert_true(@tensorly.qr_thin(wide) is Err(_))
  assert_true(@tensorly.svd_thin(v) is Err(_))
  assert_true(@tensorly.truncated_svd(wide, 0) is Err(_))
  assert_true(@tensorly.truncated_svd(wide, 3) is Err(_))
  assert_true(@tensorly.sym_eigen(wide) is Err(_))
}

///|
test "parser_units_length_scale_invariance" {
  let m_doc = expect_ok(
    @tensorly.parse_tensor_text("# UNITS: m\n# SHAPE: 2\n0.254, 0.508\n"),
  )
  let in_doc = expect_ok(
    @tensorly.parse_tensor_text("# UNITS: in\n# SHAPE: 2\n10.0, 20.0\n"),
  )
  let cm_doc = expect_ok(
    @tensorly.parse_tensor_text("# UNITS: cm\n# SHAPE: 2\n25.4, 50.8\n"),
  )
  assert_true(
    expect_ok(m_doc.tensor().relative_error(in_doc.tensor())) < 1.0e-14,
  )
  assert_true(
    expect_ok(m_doc.tensor().relative_error(cm_doc.tensor())) < 1.0e-14,
  )
}

///|
test "json_order_fortran_equivalence" {
  let c_doc = expect_ok(
    @tensorly.parse_tensor_json(
      "{\"shape\": [2, 2, 2], \"order\": \"C\", \"data\": [1, 2, 3, 4, 5, 6, 7, 8]}",
    ),
  )
  // F-order for [2, 2, 2]: (0,0,0)=1,(1,0,0)=5,(0,1,0)=3,(1,1,0)=7,(0,0,1)=2,(1,0,1)=6,(0,1,1)=4,(1,1,1)=8
  let f_doc = expect_ok(
    @tensorly.parse_tensor_json(
      "{\"shape\": [2, 2, 2], \"order\": \"F\", \"data\": [1, 5, 3, 7, 2, 6, 4, 8]}",
    ),
  )
  assert_near(
    expect_ok(c_doc.tensor().relative_error(f_doc.tensor())),
    0.0,
    1.0e-15,
  )
}
