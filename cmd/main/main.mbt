///|
fn main {
  match @lib.demo_fluorescence_document() {
    Err(e) => println("ERROR: " + e.message())
    Ok(doc) => {
      let x = doc.tensor()
      println("=== moonbit-tensorly Demo (lixiaolongmao/tensorly@0.2.2) ===")
      println(
        "Document: " +
        doc.name() +
        " | Units: " +
        doc.units() +
        " | Norm: " +
        @lib.format_fixed(x.frobenius_norm(), 6),
      )
      let mut cp_factors_opt : Array[@lib.Tensor]? = None
      match
        @lib.parafac_als(
          x,
          @lib.CpConfig::new(3).with_max_iter(250).with_tol(1.0e-11),
        ) {
        Err(e) => println("CP-ALS ERROR: " + e.message())
        Ok(cp) => {
          cp_factors_opt = Some(cp.factors())
          let cert = @lib.audit_cp(x, cp, 1.0e-6, false)
          println(
            "CP-ALS (R=3): err=" +
            @lib.format_sci(cert.reconstructed_rel_error(), 4) +
            " ratio=" +
            @lib.format_fixed(cert.compression_ratio(), 3) +
            "x certified=" +
            cert.certified().to_string(),
          )
        }
      }
      match
        @lib.non_negative_parafac(
          x,
          @lib.CpConfig::new(3).with_max_iter(300).with_tol(1.0e-9),
        ) {
        Err(e) => println("NCP ERROR: " + e.message())
        Ok(ncp) => {
          let cert = @lib.audit_cp(x, ncp, 1.0e-4, true)
          println(
            "Non-Negative CP (R=3): err=" +
            @lib.format_sci(cert.reconstructed_rel_error(), 4) +
            " ratio=" +
            @lib.format_fixed(cert.compression_ratio(), 3) +
            "x certified=" +
            cert.certified().to_string(),
          )
          match cp_factors_opt {
            Some(cp_f) =>
              match @lib.congruence_coefficient(cp_f, ncp.factors()) {
                Ok((cong, _)) =>
                  println(
                    "CP vs NCP Congruence (Hungarian): " +
                    @lib.format_fixed(cong, 6),
                  )
                Err(e) => println("CONGRUENCE ERROR: " + e.message())
              }
            None => ()
          }
        }
      }
      match @lib.Tensor::ones(x.shape()) {
        Err(e) => println("MASK ERROR: " + e.message())
        Ok(m0) =>
          match m0.with_value([0, 0, 0], 0.0) {
            Err(e) => println("MASK SET ERROR: " + e.message())
            Ok(mask) =>
              match
                @lib.parafac_als_masked(
                  x,
                  mask,
                  @lib.CpConfig::new(3).with_max_iter(250).with_tol(1.0e-10),
                ) {
                Err(e) => println("MASKED CP ERROR: " + e.message())
                Ok(mcp) => {
                  let mcert = @lib.audit_cp_masked(x, mask, mcp, 1.0e-6)
                  println(
                    "Masked CP Completion (R=3): obs_err=" +
                    @lib.format_sci(mcert.reconstructed_rel_error(), 4) +
                    " certified=" +
                    mcert.certified().to_string(),
                  )
                }
              }
          }
      }
      match @lib.tucker_hooi(x, @lib.TuckerConfig::new([3, 3, 3])) {
        Err(e) => println("Tucker ERROR: " + e.message())
        Ok(tuck) => {
          let cert = @lib.audit_tucker(x, tuck, 1.0e-10)
          println(
            "Tucker HOOI [3,3,3]: err=" +
            @lib.format_sci(cert.reconstructed_rel_error(), 4) +
            " orth=" +
            @lib.format_sci(cert.max_orthogonality_defect(), 3) +
            " energy_def=" +
            @lib.format_sci(cert.energy_defect(), 3) +
            " certified=" +
            cert.certified().to_string(),
          )
        }
      }
      match
        @lib.non_negative_tucker(
          x,
          @lib.NonNegativeTuckerConfig::new([3, 3, 3])
          .with_max_iter(300)
          .with_tol(1.0e-8),
        ) {
        Err(e) => println("NTucker ERROR: " + e.message())
        Ok(ntuck) => {
          let cert = @lib.audit_non_negative_tucker(x, ntuck, 1.0e-3)
          let tn = match @lib.tucker_norm(ntuck) {
            Ok(v) => v
            Err(_) => -1.0
          }
          println(
            "Non-Negative Tucker [3,3,3]: err=" +
            @lib.format_sci(cert.reconstructed_rel_error(), 4) +
            " tucker_norm=" +
            @lib.format_fixed(tn, 6) +
            " certified=" +
            cert.certified().to_string(),
          )
        }
      }
      match @lib.tt_svd(x, [1, 3, 3, 1], 0.0) {
        Err(e) => println("TT-SVD ERROR: " + e.message())
        Ok(tt) => {
          let cert = @lib.audit_tt(x, tt, 1.0e-10)
          let tt_n = match @lib.tt_norm(tt) {
            Ok(v) => v
            Err(_) => -1.0
          }
          println(
            "TT-SVD [1,3,3,1]: err=" +
            @lib.format_sci(cert.reconstructed_rel_error(), 4) +
            " tt_norm=" +
            @lib.format_fixed(tt_n, 6) +
            " ratio=" +
            @lib.format_fixed(cert.compression_ratio(), 3) +
            "x certified=" +
            cert.certified().to_string(),
          )
          match @lib.tt_round(tt, [1, 3, 3, 1], 1.0e-12) {
            Err(e) => println("TT-Round ERROR: " + e.message())
            Ok(rounded) =>
              println(
                "TT-Round [1,3,3,1]: round_dist=" +
                @lib.format_sci(rounded.final_error(), 4),
              )
          }
        }
      }
    }
  }
}
