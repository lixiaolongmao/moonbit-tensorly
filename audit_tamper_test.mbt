///|
/// Positive certification & offline SVG/HTML report verification.
test "audit_positive_certificates_and_svg_html_output" {
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let spectra = match @tensorly.compute_mode_spectra(x) {
    Ok(s) => s
    Err(e) => fail(e.message())
  }
  let cp = match
    @tensorly.parafac_als(
      x,
      @tensorly.CpConfig::new(3).with_max_iter(250).with_tol(1.0e-11),
    ) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  let tuck = match
    @tensorly.tucker_hooi(x, @tensorly.TuckerConfig::new([3, 3, 3])) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let tt = match @tensorly.tt_svd(x, [1, 3, 3, 1], 0.0) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let cp_cert = @tensorly.audit_cp(x, cp, 1.0e-6, false)
  let tuck_cert = @tensorly.audit_tucker(x, tuck, 1.0e-10)
  let tt_cert = @tensorly.audit_tt(x, tt, 1.0e-10)
  assert_true(cp_cert.certified())
  assert_true(tuck_cert.certified())
  assert_true(tt_cert.certified())
  assert_true(cp_cert.error_discrepancy() < 1.0e-12)
  assert_true(tuck_cert.error_discrepancy() < 1.0e-12)
  assert_true(tt_cert.error_discrepancy() < 1.0e-12)
  let svg = @tensorly.render_decomposition_svg(
    doc, spectra, cp, cp_cert, tuck, tuck_cert, tt, tt_cert,
  )
  assert_true(svg.has_prefix("<svg "))
  assert_true(svg.contains("CERTIFIED"))
  assert_true(svg.contains("</svg>"))
  let html = @tensorly.render_audit_html(
    doc, spectra, cp, cp_cert, tuck, tuck_cert, tt, tt_cert,
  )
  assert_true(html.has_prefix("<!DOCTYPE html>"))
  assert_true(html.contains("ALL CERTIFIED"))
  assert_true(html.contains("</html>"))
}

///|
/// P0-5 Negative Control 1: forged CP `final_error` claim must be rejected fail-closed.
test "p0_5_negative_control_cp_forged_error_claim" {
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let cp = match
    @tensorly.parafac_als(x, @tensorly.CpConfig::new(2).with_max_iter(100)) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  // Rank-2 approximation of rank-3 tensor has real error > 0.05; forge claimed error = 0.0!
  let forged = match
    @tensorly.CpTensor::from_parts(cp.weights(), cp.factors(), 0.0) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  let cert = @tensorly.audit_cp(x, forged, 1.0, false)
  assert_false(cert.certified())
  assert_true(cert.error_discrepancy() > 1.0e-3)
}

///|
/// P0-5 Negative Control 2: subtle perturbation of a CP factor entry must be caught.
test "p0_5_negative_control_cp_tampered_factor_entry" {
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
  let factors = cp.factors()
  let orig_val = match factors[0].get_mat(0, 0) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  factors[0] = match factors[0].with_value([0, 0], orig_val + 0.025) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let tampered = match
    @tensorly.CpTensor::from_parts(cp.weights(), factors, cp.final_error()) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  let cert = @tensorly.audit_cp(x, tampered, 0.5, false)
  assert_false(cert.certified())
  assert_true(cert.error_discrepancy() > 1.0e-4)
}

///|
/// P0-5 Negative Control 3: subtle negative factor entry in Non-Negative CP must be caught.
test "p0_5_negative_control_ncp_negative_factor_entry" {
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
  let factors = ncp.factors()
  factors[1] = match factors[1].with_value([0, 2], -0.002) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let bad_tmp = match
    @tensorly.CpTensor::from_parts(ncp.weights(), factors, 0.0) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  let recon = match @tensorly.cp_to_tensor(bad_tmp) {
    Ok(r) => r
    Err(e) => fail(e.message())
  }
  let exact_err = match x.relative_error(recon) {
    Ok(e) => e
    Err(err) => fail(err.message())
  }
  // Even if attacker updates claimed_error to exact_err, non_negativity check MUST reject!
  let tampered = match
    @tensorly.CpTensor::from_parts(ncp.weights(), factors, exact_err) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  let cert = @tensorly.audit_cp(x, tampered, 0.5, true)
  assert_false(cert.certified())
}

///|
/// P0-5 Negative Control 4: subtle Tucker core tampering (even with updated claimed error!)
/// breaks Pythagorean orthogonal projection energy conservation and must be rejected.
test "p0_5_negative_control_tucker_core_tamper" {
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let tuck = match
    @tensorly.tucker_hooi(x, @tensorly.TuckerConfig::new([2, 2, 2])) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  assert_true(@tensorly.audit_tucker(x, tuck, 0.5).certified())
  let bad_core = match tuck.core().scale(1.015) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  let probe = match
    @tensorly.TuckerTensor::from_parts(bad_core, tuck.factors(), 0.0) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let recon = match @tensorly.tucker_to_tensor(probe) {
    Ok(r) => r
    Err(e) => fail(e.message())
  }
  let exact_err = match x.relative_error(recon) {
    Ok(e) => e
    Err(err) => fail(err.message())
  }
  // Attacker even matches claimed_error to actual reconstructed error — Pythagorean conservation catches it!
  let tampered = match
    @tensorly.TuckerTensor::from_parts(bad_core, tuck.factors(), exact_err) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let cert = @tensorly.audit_tucker(x, tampered, 0.5)
  assert_false(cert.certified())
  assert_true(cert.energy_defect() > 1.0e-3)
}

///|
/// P0-5 Negative Control 5: subtle Tucker factor non-orthogonality tamper must be caught.
test "p0_5_negative_control_tucker_non_orthogonal_factor" {
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let tuck = match
    @tensorly.tucker_hooi(x, @tensorly.TuckerConfig::new([3, 3, 3])) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let factors = tuck.factors()
  let u00 = match factors[0].get_mat(0, 0) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  factors[0] = match factors[0].with_value([0, 0], u00 + 0.01) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let probe = match
    @tensorly.TuckerTensor::from_parts(tuck.core(), factors, 0.0) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let recon = match @tensorly.tucker_to_tensor(probe) {
    Ok(r) => r
    Err(e) => fail(e.message())
  }
  let exact_err = match x.relative_error(recon) {
    Ok(e) => e
    Err(err) => fail(err.message())
  }
  let tampered = match
    @tensorly.TuckerTensor::from_parts(tuck.core(), factors, exact_err) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let cert = @tensorly.audit_tucker(x, tampered, 0.5)
  assert_false(cert.certified())
  assert_true(cert.max_orthogonality_defect() > 1.0e-3)
}

///|
/// P0-5 Negative Control 6: subtle TT core tamper & forged claimed error must be caught.
test "p0_5_negative_control_tt_core_tamper_and_forged_error" {
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let tt = match @tensorly.tt_svd(x, [1, 3, 3, 1], 0.0) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let cores = tt.cores()
  let v = match cores[1].get([0, 0, 0]) {
    Ok(val) => val
    Err(e) => fail(e.message())
  }
  cores[1] = match cores[1].with_value([0, 0, 0], v + 0.05) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  let tampered = match @tensorly.TtTensor::from_parts(cores, tt.final_error()) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let cert = @tensorly.audit_tt(x, tampered, 0.5)
  assert_false(cert.certified())
  assert_true(cert.error_discrepancy() > 1.0e-4)
}

///|
/// Negative audit on mismatched tensor shapes must fail closed without panicking.
test "audit_shape_mismatch_fail_closed" {
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let wrong = match @tensorly.Tensor::ones([2, 2, 2]) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let cp = match
    @tensorly.parafac_als(x, @tensorly.CpConfig::new(2).with_max_iter(40)) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  let tuck = match @tensorly.hosvd(x, [2, 2, 2]) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let tt = match @tensorly.tt_svd(x, [1, 2, 2, 1], 0.0) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  assert_false(@tensorly.audit_cp(wrong, cp, 1.0, false).certified())
  assert_false(@tensorly.audit_tucker(wrong, tuck, 1.0).certified())
  assert_false(@tensorly.audit_tt(wrong, tt, 1.0).certified())
}

///|
/// P0-5 Negative Control 7: subtle negative core entry in Non-Negative Tucker must be rejected
/// even if the attacker updates `claimed_error` to match the exact residual.
test "p0_5_negative_control_ntucker_negative_core_entry" {
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let nt = match
    @tensorly.non_negative_tucker(
      x,
      @tensorly.NonNegativeTuckerConfig::new([3, 3, 3])
      .with_max_iter(300)
      .with_tol(1.0e-8),
    ) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let bad_core = match nt.core().with_value([0, 0, 0], -0.001) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  let probe = match
    @tensorly.TuckerTensor::from_parts(bad_core, nt.factors(), 0.0) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let recon = match @tensorly.tucker_to_tensor(probe) {
    Ok(r) => r
    Err(e) => fail(e.message())
  }
  let exact_err = match x.relative_error(recon) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  let tampered = match
    @tensorly.TuckerTensor::from_parts(bad_core, nt.factors(), exact_err) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let cert = @tensorly.audit_non_negative_tucker(x, tampered, 0.5)
  assert_false(cert.certified())
}

///|
/// P0-5 Negative Control 8: subtle negative factor entry in Non-Negative Tucker must be rejected
/// even if the attacker updates `claimed_error` to match the exact residual.
test "p0_5_negative_control_ntucker_negative_factor_entry" {
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let nt = match
    @tensorly.non_negative_tucker(
      x,
      @tensorly.NonNegativeTuckerConfig::new([3, 3, 3])
      .with_max_iter(300)
      .with_tol(1.0e-8),
    ) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let factors = nt.factors()
  factors[2] = match factors[2].with_value([1, 1], -0.002) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let probe = match
    @tensorly.TuckerTensor::from_parts(nt.core(), factors, 0.0) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let recon = match @tensorly.tucker_to_tensor(probe) {
    Ok(r) => r
    Err(e) => fail(e.message())
  }
  let exact_err = match x.relative_error(recon) {
    Ok(v) => v
    Err(e) => fail(e.message())
  }
  let tampered = match
    @tensorly.TuckerTensor::from_parts(nt.core(), factors, exact_err) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let cert = @tensorly.audit_non_negative_tucker(x, tampered, 0.5)
  assert_false(cert.certified())
}

///|
/// P0-5 Negative Control 9: forged observed error claim on Masked CP completion must fail closed.
test "p0_5_negative_control_masked_cp_forged_error" {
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
  let cp = match
    @tensorly.parafac_als_masked(
      x,
      mask,
      @tensorly.CpConfig::new(1).with_max_iter(80),
    ) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  let forged = match
    @tensorly.CpTensor::from_parts(cp.weights(), cp.factors(), 0.0) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  let cert = @tensorly.audit_cp_masked(x, mask, forged, 1.0)
  assert_false(cert.certified())
  assert_true(cert.error_discrepancy() > 1.0e-3)
}

///|
/// P0-5 Negative Control 10: tampered non-binary mask in `audit_cp_masked` must fail closed.
test "p0_5_negative_control_masked_cp_non_binary_mask" {
  let doc = match @tensorly.demo_fluorescence_document() {
    Ok(d) => d
    Err(e) => fail(e.message())
  }
  let x = doc.tensor()
  let mask = match @tensorly.Tensor::ones(x.shape()) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  let cp = match
    @tensorly.parafac_als_masked(
      x,
      mask,
      @tensorly.CpConfig::new(3).with_max_iter(250).with_tol(1.0e-10),
    ) {
    Ok(c) => c
    Err(e) => fail(e.message())
  }
  let bad_mask = match mask.with_value([1, 1, 1], 0.5) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  assert_false(@tensorly.audit_cp_masked(x, bad_mask, cp, 1.0).certified())
}
