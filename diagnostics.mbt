///|
/// Mode-wise singular value spectrum diagnostics for an N-D tensor unfolding.
struct ModeSpectrum {
  mode : Int32
  mode_dim : Int32
  singular_values : Array[Double]
  cumulative_energy : Array[Double]
  numerical_rank : Int32
  frobenius_norm : Double
}

///|
pub fn ModeSpectrum::mode(self : ModeSpectrum) -> Int32 {
  self.mode
}

///|
pub fn ModeSpectrum::mode_dim(self : ModeSpectrum) -> Int32 {
  self.mode_dim
}

///|
pub fn ModeSpectrum::singular_values(self : ModeSpectrum) -> Array[Double] {
  copy_double_array(self.singular_values)
}

///|
pub fn ModeSpectrum::cumulative_energy(self : ModeSpectrum) -> Array[Double] {
  copy_double_array(self.cumulative_energy)
}

///|
pub fn ModeSpectrum::numerical_rank(self : ModeSpectrum) -> Int32 {
  self.numerical_rank
}

///|
pub fn ModeSpectrum::frobenius_norm(self : ModeSpectrum) -> Double {
  self.frobenius_norm
}

///|
/// Computes exact mode-wise singular value spectra, cumulative squared-energy ratios,
/// and numerical ranks (`s_i > 1e-10 * s_0`) across all modes `0..ndim-1`.
pub fn compute_mode_spectra(
  tensor : Tensor,
) -> Result[Array[ModeSpectrum], TensorError] {
  let ndim = tensor.shape.length()
  let out : Array[ModeSpectrum] = []
  for m = 0; m < ndim; m = m + 1 {
    match unfold(tensor, m) {
      Err(e) => return Err(e)
      Ok(unf) =>
        match svd_thin(unf) {
          Err(e) => return Err(e)
          Ok(svd) => {
            let svals = svd.singular_values
            let mut total_sq = 0.0
            for i = 0; i < svals.length(); i = i + 1 {
              total_sq = total_sq + svals[i] * svals[i]
            }
            let cum : Array[Double] = Array::make(svals.length(), 0.0)
            let mut acc = 0.0
            for i = 0; i < svals.length(); i = i + 1 {
              acc = acc + svals[i] * svals[i]
              cum[i] = if total_sq > 0.0 { acc / total_sq } else { 1.0 }
            }
            let s0 = if svals.length() > 0 { svals[0] } else { 0.0 }
            let cutoff = 1.0e-10 * s0
            let mut nrank = 0
            for i = 0; i < svals.length(); i = i + 1 {
              if s0 > 0.0 && svals[i] > cutoff {
                nrank = nrank + 1
              }
            }
            out.push({
              mode: m,
              mode_dim: tensor.shape[m],
              singular_values: svals,
              cumulative_energy: cum,
              numerical_rank: nrank,
              frobenius_norm: total_sq.sqrt(),
            })
          }
        }
    }
  }
  Ok(out)
}

///|
/// Single atomic verification invariant recorded inside an `AuditCertificate`.
struct AuditCheck {
  name : String
  passed : Bool
  measured : Double
  threshold : Double
  detail : String
}

///|
pub fn AuditCheck::name(self : AuditCheck) -> String {
  self.name
}

///|
pub fn AuditCheck::passed(self : AuditCheck) -> Bool {
  self.passed
}

///|
pub fn AuditCheck::measured(self : AuditCheck) -> Double {
  self.measured
}

///|
pub fn AuditCheck::threshold(self : AuditCheck) -> Double {
  self.threshold
}

///|
pub fn AuditCheck::detail(self : AuditCheck) -> String {
  self.detail
}

///|
/// Independent fail-closed mathematical audit certificate for a tensor decomposition.
/// Never trusts cached claims: independently reconstructs full tensors and recomputes
/// residuals, orthogonality defects, energy conservation, and non-negativity.
struct AuditCertificate {
  method_name : String
  certified : Bool
  checks : Array[AuditCheck]
  reconstructed_rel_error : Double
  claimed_rel_error : Double
  error_discrepancy : Double
  max_orthogonality_defect : Double
  energy_defect : Double
  compression_ratio : Double
  original_norm : Double
  reconstructed_norm : Double
}

///|
pub fn AuditCertificate::method_name(self : AuditCertificate) -> String {
  self.method_name
}

///|
pub fn AuditCertificate::certified(self : AuditCertificate) -> Bool {
  self.certified
}

///|
pub fn AuditCertificate::checks(self : AuditCertificate) -> Array[AuditCheck] {
  let out : Array[AuditCheck] = []
  for i = 0; i < self.checks.length(); i = i + 1 {
    out.push(self.checks[i])
  }
  out
}

///|
pub fn AuditCertificate::reconstructed_rel_error(
  self : AuditCertificate,
) -> Double {
  self.reconstructed_rel_error
}

///|
pub fn AuditCertificate::claimed_rel_error(self : AuditCertificate) -> Double {
  self.claimed_rel_error
}

///|
pub fn AuditCertificate::error_discrepancy(self : AuditCertificate) -> Double {
  self.error_discrepancy
}

///|
pub fn AuditCertificate::max_orthogonality_defect(
  self : AuditCertificate,
) -> Double {
  self.max_orthogonality_defect
}

///|
pub fn AuditCertificate::energy_defect(self : AuditCertificate) -> Double {
  self.energy_defect
}

///|
pub fn AuditCertificate::compression_ratio(self : AuditCertificate) -> Double {
  self.compression_ratio
}

///|
pub fn AuditCertificate::original_norm(self : AuditCertificate) -> Double {
  self.original_norm
}

///|
pub fn AuditCertificate::reconstructed_norm(self : AuditCertificate) -> Double {
  self.reconstructed_norm
}

///|
fn make_check(
  name : String,
  passed : Bool,
  measured : Double,
  threshold : Double,
  detail : String,
) -> AuditCheck {
  { name, passed, measured, threshold, detail, }
}

///|
fn all_checks_passed(checks : Array[AuditCheck]) -> Bool {
  if checks.length() == 0 {
    return false
  }
  for i = 0; i < checks.length(); i = i + 1 {
    if !checks[i].passed {
      return false
    }
  }
  true
}

///|
/// Independently audits a CP / PARAFAC (or Non-Negative CP) decomposition against `original`.
/// Fails closed on shape mismatch, non-finite entries, error claim tampering, threshold violation,
/// or negative weight/factor violation (when `require_non_negative` is `true`).
pub fn audit_cp(
  original : Tensor,
  cp : CpTensor,
  max_rel_error : Double,
  require_non_negative : Bool,
) -> AuditCertificate {
  let method_name = if require_non_negative {
    "non_negative_cp"
  } else {
    "cp_als"
  }
  let checks : Array[AuditCheck] = []
  let orig_norm = original.frobenius_norm()
  let comp_ratio = cp_compression_ratio(cp)
  let claimed = cp.final_error
  let shape_ok = shapes_equal(original.shape, cp.shape)
  checks.push(
    make_check(
      "shape_match",
      shape_ok,
      if shape_ok {
        0.0
      } else {
        1.0
      },
      0.0,
      "Original " +
      format_shape(original.shape) +
      " vs CP " +
      format_shape(cp.shape),
    ),
  )
  let valid_max_err = is_finite(max_rel_error) && max_rel_error >= 0.0
  checks.push(
    make_check(
      "threshold_valid",
      valid_max_err,
      if valid_max_err {
        max_rel_error
      } else {
        -1.0
      },
      0.0,
      "max_rel_error must be finite and >= 0",
    ),
  )
  if require_non_negative {
    let mut min_entry = 0.0
    for r = 0; r < cp.weights.length(); r = r + 1 {
      if cp.weights[r] < min_entry {
        min_entry = cp.weights[r]
      }
    }
    for m = 0; m < cp.factors.length(); m = m + 1 {
      let fm = cp.factors[m].min_value()
      if fm < min_entry {
        min_entry = fm
      }
    }
    let nn_ok = min_entry >= -1.0e-12
    checks.push(
      make_check(
        "non_negativity", nn_ok, min_entry, -1.0e-12, "Minimum weight/factor entry must be >= -1e-12",
      ),
    )
  }
  match cp_to_tensor(cp) {
    Err(e) => {
      checks.push(
        make_check(
          "reconstruction",
          false,
          1.0,
          0.0,
          "cp_to_tensor failed: " + e.message(),
        ),
      )
      {
        method_name,
        certified: false,
        checks,
        reconstructed_rel_error: 1.0,
        claimed_rel_error: claimed,
        error_discrepancy: 1.0,
        max_orthogonality_defect: 0.0,
        energy_defect: 1.0,
        compression_ratio: comp_ratio,
        original_norm: orig_norm,
        reconstructed_norm: 0.0,
      }
    }
    Ok(recon) => {
      let recon_norm = recon.frobenius_norm()
      match original.relative_error(recon) {
        Err(e) => {
          checks.push(
            make_check("relative_error", false, 1.0, max_rel_error, e.message()),
          )
          {
            method_name,
            certified: false,
            checks,
            reconstructed_rel_error: 1.0,
            claimed_rel_error: claimed,
            error_discrepancy: 1.0,
            max_orthogonality_defect: 0.0,
            energy_defect: 1.0,
            compression_ratio: comp_ratio,
            original_norm: orig_norm,
            reconstructed_norm: recon_norm,
          }
        }
        Ok(actual_err) => {
          let err_ok = valid_max_err && actual_err <= max_rel_error
          checks.push(
            make_check(
              "reconstruction_error", err_ok, actual_err, max_rel_error, "Independent ||X - X_hat||_F / ||X||_F",
            ),
          )
          let disc = (actual_err - claimed).abs()
          let claim_tol = 1.0e-9
          let claim_ok = is_finite(claimed) && disc <= claim_tol
          checks.push(
            make_check(
              "error_claim_consistency", claim_ok, disc, claim_tol, "Discrepancy between independent residual and claimed final_error",
            ),
          )
          let norm_ok = is_finite(recon_norm) &&
            (orig_norm == 0.0 || recon_norm > 0.0 || max_rel_error >= 1.0)
          checks.push(
            make_check(
              "non_degenerate_reconstruction", norm_ok, recon_norm, 0.0, "Reconstructed Frobenius norm must be finite and non-degenerate",
            ),
          )
          {
            method_name,
            certified: all_checks_passed(checks),
            checks,
            reconstructed_rel_error: actual_err,
            claimed_rel_error: claimed,
            error_discrepancy: disc,
            max_orthogonality_defect: 0.0,
            energy_defect: 0.0,
            compression_ratio: comp_ratio,
            original_norm: orig_norm,
            reconstructed_norm: recon_norm,
          }
        }
      }
    }
  }
}

///|
/// Independently audits an orthogonal Tucker (HOSVD / HOOI) decomposition against `original`.
/// Independently verifies: shape match, factor orthogonality `max_m ||U_m^T U_m - I||_F <= 1e-9`,
/// reconstruction error `<= max_rel_error`, claim consistency `|actual - claimed| <= 1e-9`,
/// Parseval identity `| ||X_hat||_F - ||G||_F | / ||X||_F <= 1e-9`, and Pythagorean orthogonal
/// projection energy conservation `| ||X - X_hat||_F^2 + ||G||_F^2 - ||X||_F^2 | / ||X||_F^2 <= 1e-9`.
pub fn audit_tucker(
  original : Tensor,
  tucker : TuckerTensor,
  max_rel_error : Double,
) -> AuditCertificate {
  let method_name = "tucker"
  let checks : Array[AuditCheck] = []
  let orig_norm = original.frobenius_norm()
  let comp_ratio = tucker_compression_ratio(tucker)
  let claimed = tucker.final_error
  let shape_ok = shapes_equal(original.shape, tucker.original_shape)
  checks.push(
    make_check(
      "shape_match",
      shape_ok,
      if shape_ok {
        0.0
      } else {
        1.0
      },
      0.0,
      "Original " +
      format_shape(original.shape) +
      " vs Tucker " +
      format_shape(tucker.original_shape),
    ),
  )
  let valid_max_err = is_finite(max_rel_error) && max_rel_error >= 0.0
  checks.push(
    make_check(
      "threshold_valid",
      valid_max_err,
      if valid_max_err {
        max_rel_error
      } else {
        -1.0
      },
      0.0,
      "max_rel_error must be finite and >= 0",
    ),
  )
  let mut max_orth = 0.0
  let mut orth_err_failed = false
  for m = 0; m < tucker.factors.length(); m = m + 1 {
    match orthogonality_defect(tucker.factors[m]) {
      Err(_) => {
        orth_err_failed = true
        max_orth = 1.0
      }
      Ok(d) => if d > max_orth { max_orth = d }
    }
  }
  let orth_tol = 1.0e-9
  let orth_ok = !orth_err_failed && max_orth <= orth_tol
  checks.push(
    make_check(
      "factor_orthogonality", orth_ok, max_orth, orth_tol, "max_m ||U_m^T U_m - I||_F across all factor modes",
    ),
  )
  match tucker_to_tensor(tucker) {
    Err(e) => {
      checks.push(
        make_check(
          "reconstruction",
          false,
          1.0,
          0.0,
          "tucker_to_tensor failed: " + e.message(),
        ),
      )
      {
        method_name,
        certified: false,
        checks,
        reconstructed_rel_error: 1.0,
        claimed_rel_error: claimed,
        error_discrepancy: 1.0,
        max_orthogonality_defect: max_orth,
        energy_defect: 1.0,
        compression_ratio: comp_ratio,
        original_norm: orig_norm,
        reconstructed_norm: 0.0,
      }
    }
    Ok(recon) => {
      let recon_norm = recon.frobenius_norm()
      let core_norm = tucker.core.frobenius_norm()
      match original.sub(recon) {
        Err(e) => {
          checks.push(
            make_check("relative_error", false, 1.0, max_rel_error, e.message()),
          )
          {
            method_name,
            certified: false,
            checks,
            reconstructed_rel_error: 1.0,
            claimed_rel_error: claimed,
            error_discrepancy: 1.0,
            max_orthogonality_defect: max_orth,
            energy_defect: 1.0,
            compression_ratio: comp_ratio,
            original_norm: orig_norm,
            reconstructed_norm: recon_norm,
          }
        }
        Ok(diff) => {
          let diff_norm = diff.frobenius_norm()
          let actual_err = if orig_norm == 0.0 {
            diff_norm
          } else {
            diff_norm / orig_norm
          }
          let err_ok = valid_max_err && actual_err <= max_rel_error
          checks.push(
            make_check(
              "reconstruction_error", err_ok, actual_err, max_rel_error, "Independent ||X - X_hat||_F / ||X||_F",
            ),
          )
          let disc = (actual_err - claimed).abs()
          let claim_tol = 1.0e-9
          let claim_ok = is_finite(claimed) && disc <= claim_tol
          checks.push(
            make_check(
              "error_claim_consistency", claim_ok, disc, claim_tol, "Discrepancy between independent residual and claimed final_error",
            ),
          )
          // Parseval: ||X_hat||_F == ||G||_F for orthonormal factors
          let norm_denom = if orig_norm > 1.0e-15 { orig_norm } else { 1.0 }
          let parseval_def = (recon_norm - core_norm).abs() / norm_denom
          let energy_tol = 1.0e-9
          checks.push(
            make_check(
              "parseval_core_norm",
              parseval_def <= energy_tol,
              parseval_def,
              energy_tol,
              "| ||X_hat||_F - ||G||_F | / ||X||_F",
            ),
          )
          // Pythagorean optimal orthogonal projection conservation:
          // ||X - X_hat||_F^2 + ||G||_F^2 == ||X||_F^2
          let energy_denom = if orig_norm > 1.0e-15 {
            orig_norm * orig_norm
          } else {
            1.0
          }
          let pythag_def = (diff_norm * diff_norm +
            core_norm * core_norm -
            orig_norm * orig_norm).abs() /
            energy_denom
          checks.push(
            make_check(
              "pythagorean_energy_conservation",
              pythag_def <= energy_tol,
              pythag_def,
              energy_tol,
              "| ||X - X_hat||_F^2 + ||G||_F^2 - ||X||_F^2 | / ||X||_F^2",
            ),
          )
          let max_edef = if parseval_def > pythag_def {
            parseval_def
          } else {
            pythag_def
          }
          {
            method_name,
            certified: all_checks_passed(checks),
            checks,
            reconstructed_rel_error: actual_err,
            claimed_rel_error: claimed,
            error_discrepancy: disc,
            max_orthogonality_defect: max_orth,
            energy_defect: max_edef,
            compression_ratio: comp_ratio,
            original_norm: orig_norm,
            reconstructed_norm: recon_norm,
          }
        }
      }
    }
  }
}

///|
/// Independently audits a Tensor-Train (`TtTensor`) decomposition against `original`.
/// Independently verifies: shape match, boundary ranks `r_0 = r_N = 1`, dense reconstruction error,
/// claim consistency `|actual - claimed| <= 1e-9`, core-level `tt_norm` vs dense norm parity,
/// and core-level `tt_inner(tt, tt)` vs `||X_hat||_F^2` parity.
pub fn audit_tt(
  original : Tensor,
  tt : TtTensor,
  max_rel_error : Double,
) -> AuditCertificate {
  let method_name = "tensor_train"
  let checks : Array[AuditCheck] = []
  let orig_norm = original.frobenius_norm()
  let comp_ratio = tt_compression_ratio(tt)
  let claimed = tt.final_error
  let shape_ok = shapes_equal(original.shape, tt.shape)
  checks.push(
    make_check(
      "shape_match",
      shape_ok,
      if shape_ok {
        0.0
      } else {
        1.0
      },
      0.0,
      "Original " +
      format_shape(original.shape) +
      " vs TT " +
      format_shape(tt.shape),
    ),
  )
  let boundary_ok = tt.ranks.length() == tt.shape.length() + 1 &&
    tt.ranks[0] == 1 &&
    tt.ranks[tt.ranks.length() - 1] == 1
  checks.push(
    make_check(
      "tt_boundary_ranks",
      boundary_ok,
      if boundary_ok {
        0.0
      } else {
        1.0
      },
      0.0,
      "Boundary ranks r_0 and r_N must equal 1",
    ),
  )
  let valid_max_err = is_finite(max_rel_error) && max_rel_error >= 0.0
  checks.push(
    make_check(
      "threshold_valid",
      valid_max_err,
      if valid_max_err {
        max_rel_error
      } else {
        -1.0
      },
      0.0,
      "max_rel_error must be finite and >= 0",
    ),
  )
  match tt_to_tensor(tt) {
    Err(e) => {
      checks.push(
        make_check(
          "reconstruction",
          false,
          1.0,
          0.0,
          "tt_to_tensor failed: " + e.message(),
        ),
      )
      {
        method_name,
        certified: false,
        checks,
        reconstructed_rel_error: 1.0,
        claimed_rel_error: claimed,
        error_discrepancy: 1.0,
        max_orthogonality_defect: 0.0,
        energy_defect: 1.0,
        compression_ratio: comp_ratio,
        original_norm: orig_norm,
        reconstructed_norm: 0.0,
      }
    }
    Ok(recon) => {
      let recon_norm = recon.frobenius_norm()
      match original.relative_error(recon) {
        Err(e) => {
          checks.push(
            make_check("relative_error", false, 1.0, max_rel_error, e.message()),
          )
          {
            method_name,
            certified: false,
            checks,
            reconstructed_rel_error: 1.0,
            claimed_rel_error: claimed,
            error_discrepancy: 1.0,
            max_orthogonality_defect: 0.0,
            energy_defect: 1.0,
            compression_ratio: comp_ratio,
            original_norm: orig_norm,
            reconstructed_norm: recon_norm,
          }
        }
        Ok(actual_err) => {
          let err_ok = valid_max_err && actual_err <= max_rel_error
          checks.push(
            make_check(
              "reconstruction_error", err_ok, actual_err, max_rel_error, "Independent ||X - X_hat||_F / ||X||_F",
            ),
          )
          let disc = (actual_err - claimed).abs()
          let claim_tol = 1.0e-9
          let claim_ok = is_finite(claimed) && disc <= claim_tol
          checks.push(
            make_check(
              "error_claim_consistency", claim_ok, disc, claim_tol, "Discrepancy between independent residual and claimed final_error",
            ),
          )
          let norm_scale = if recon_norm > 1.0e-15 { recon_norm } else { 1.0 }
          let core_norm_def = match tt_norm(tt) {
            Err(_) => 1.0
            Ok(cn) => (cn - recon_norm).abs() / norm_scale
          }
          let norm_tol = 1.0e-9
          checks.push(
            make_check(
              "core_norm_parity",
              core_norm_def <= norm_tol,
              core_norm_def,
              norm_tol,
              "|tt_norm(tt) - ||X_hat||_F| / ||X_hat||_F",
            ),
          )
          let sq_scale = if recon_norm > 1.0e-15 {
            recon_norm * recon_norm
          } else {
            1.0
          }
          let inner_def = match tt_inner(tt, tt) {
            Err(_) => 1.0
            Ok(ip) => (ip - recon_norm * recon_norm).abs() / sq_scale
          }
          checks.push(
            make_check(
              "core_inner_parity",
              inner_def <= norm_tol,
              inner_def,
              norm_tol,
              "|tt_inner(tt, tt) - ||X_hat||_F^2| / ||X_hat||_F^2",
            ),
          )
          let max_edef = if core_norm_def > inner_def {
            core_norm_def
          } else {
            inner_def
          }
          {
            method_name,
            certified: all_checks_passed(checks),
            checks,
            reconstructed_rel_error: actual_err,
            claimed_rel_error: claimed,
            error_discrepancy: disc,
            max_orthogonality_defect: 0.0,
            energy_defect: max_edef,
            compression_ratio: comp_ratio,
            original_norm: orig_norm,
            reconstructed_norm: recon_norm,
          }
        }
      }
    }
  }
}
