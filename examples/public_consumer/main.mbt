///|
fn main {
  let raw_text = "# TENSORLY-V1\n# NAME: consumer_demo\n# UNITS: mV\n# SCALE: 0.001\n# SHAPE: 3, 3, 2\n1000, 2000, 3000, 4000, 5000, 6000\n2000, 4000, 6000, 8000, 10000, 12000\n1500, 3000, 4500, 6000, 7500, 9000\n"
  let utf16_bytes = @tensorly.encode_utf16_bom_bytes(raw_text, true)
  match @tensorly.parse_tensor_bytes(utf16_bytes) {
    Err(e) => println("CONSUMER_ERROR: " + e.message())
    Ok(doc) => {
      let x = doc.tensor()
      match @tensorly.unfold(x, 1) {
        Err(e) => println("UNFOLD_ERROR: " + e.message())
        Ok(u1) =>
          match @tensorly.fold(u1, 1, x.shape()) {
            Err(e) => println("FOLD_ERROR: " + e.message())
            Ok(back) => {
              let roundtrip_err = match x.relative_error(back) {
                Ok(v) => v
                Err(_) => 1.0
              }
              match @tensorly.parafac_als(x, @tensorly.CpConfig::new(2).with_max_iter(150).with_tol(1.0e-10)) {
                Err(e) => println("CP_ERROR: " + e.message())
                Ok(cp) =>
                  match @tensorly.non_negative_parafac(x, @tensorly.CpConfig::new(2).with_max_iter(200).with_tol(1.0e-9)) {
                    Err(e) => println("NCP_ERROR: " + e.message())
                    Ok(ncp) =>
                      match @tensorly.tucker_hooi(x, @tensorly.TuckerConfig::new([2, 2, 2])) {
                        Err(e) => println("TUCKER_ERROR: " + e.message())
                        Ok(tuck) =>
                          match @tensorly.tt_svd(x, [1, 2, 2, 1], 0.0) {
                            Err(e) => println("TT_ERROR: " + e.message())
                            Ok(tt) =>
                              match @tensorly.tt_round(tt, [1, 2, 2, 1], 1.0e-12) {
                                Err(e) => println("TT_ROUND_ERROR: " + e.message())
                                Ok(ttr) =>
                                  match @tensorly.compute_mode_spectra(x) {
                                    Err(e) => println("SPECTRA_ERROR: " + e.message())
                                    Ok(spectra) => {
                                      let c_cp = @tensorly.audit_cp(x, cp, 1.0e-6, false)
                                      let c_ncp = @tensorly.audit_cp(x, ncp, 1.0e-5, true)
                                      let c_tuck = @tensorly.audit_tucker(x, tuck, 1.0e-10)
                                      let c_tt = @tensorly.audit_tt(x, tt, 1.0e-10)
                                      let ntuck_ok = match
                                        @tensorly.non_negative_tucker(
                                          x,
                                          @tensorly.NonNegativeTuckerConfig::new([2, 2, 2])
                                          .with_max_iter(250)
                                          .with_tol(1.0e-8),
                                        ) {
                                        Ok(nt) =>
                                          @tensorly.audit_non_negative_tucker(x, nt, 1.0e-2).certified()
                                        Err(_) => false
                                      }
                                      let cong_ok = match
                                        @tensorly.congruence_coefficient(cp.factors(), cp.factors()) {
                                        Ok((score, _)) => (score - 1.0).abs() < 1.0e-12
                                        Err(_) => false
                                      }
                                      let svg = @tensorly.render_decomposition_svg(
                                        doc, spectra, cp, c_cp, tuck, c_tuck, tt, c_tt,
                                      )
                                      let ok_all = roundtrip_err < 1.0e-14 &&
                                        c_cp.certified() &&
                                        c_ncp.certified() &&
                                        c_tuck.certified() &&
                                        c_tt.certified() &&
                                        ntuck_ok &&
                                        cong_ok &&
                                        ttr.final_error() < 1.0e-12 &&
                                        svg.has_prefix("<svg ")
                                      println(
                                        "PUBLIC_CONSUMER_OK=" +
                                        ok_all.to_string() +
                                        " norm=" +
                                        @tensorly.format_fixed(x.frobenius_norm(), 4) +
                                        " cp_err=" +
                                        @tensorly.format_sci(c_cp.reconstructed_rel_error(), 3) +
                                        " tucker_err=" +
                                        @tensorly.format_sci(c_tuck.reconstructed_rel_error(), 3) +
                                        " tt_err=" +
                                        @tensorly.format_sci(c_tt.reconstructed_rel_error(), 3),
                                      )
                                    }
                                  }
                              }
                          }
                      }
                  }
              }
            }
          }
      }
    }
  }
}
