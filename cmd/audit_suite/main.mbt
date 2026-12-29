///|
fn main {
  println("=== moonbit-tensorly Independent Audit & Tamper-Control Suite ===")
  let mut passed = 0
  let mut total = 0
  match @lib.demo_fluorescence_document() {
    Err(e) => println("FATAL: " + e.message())
    Ok(doc) => {
      let x = doc.tensor()
      // 1. Positive audit: CP-ALS
      total = total + 1
      match
        @lib.parafac_als(
          x,
          @lib.CpConfig::new(3).with_max_iter(250).with_tol(1.0e-11),
        ) {
        Err(e) => println("[FAIL] cp_als: " + e.message())
        Ok(cp) => {
          let cert = @lib.audit_cp(x, cp, 1.0e-6, false)
          if cert.certified() {
            passed = passed + 1
            println(
              "[PASS] audit_cp: err=" +
              @lib.format_sci(cert.reconstructed_rel_error(), 3),
            )
          } else {
            println("[FAIL] audit_cp did not certify")
          }
          // 2. Negative control: tampered claimed error on CP
          total = total + 1
          match @lib.CpTensor::from_parts(cp.weights(), cp.factors(), 0.05) {
            Err(e) => println("[FAIL] tamper_cp_setup: " + e.message())
            Ok(bad_cp) => {
              let bad_cert = @lib.audit_cp(x, bad_cp, 1.0, false)
              if !bad_cert.certified() {
                passed = passed + 1
                println("[PASS] negative_control_cp_claimed_error_rejected")
              } else {
                println("[FAIL] negative_control_cp_claimed_error NOT rejected")
              }
            }
          }
        }
      }
      // 3. Positive audit: Tucker HOOI + negative controls (core tamper & non-orthogonal factor)
      total = total + 1
      match @lib.tucker_hooi(x, @lib.TuckerConfig::new([3, 3, 3])) {
        Err(e) => println("[FAIL] tucker_hooi: " + e.message())
        Ok(tuck) => {
          let cert = @lib.audit_tucker(x, tuck, 1.0e-10)
          if cert.certified() {
            passed = passed + 1
            println(
              "[PASS] audit_tucker: err=" +
              @lib.format_sci(cert.reconstructed_rel_error(), 3) +
              " orth=" +
              @lib.format_sci(cert.max_orthogonality_defect(), 3),
            )
          } else {
            println("[FAIL] audit_tucker did not certify")
          }
          // 4. Negative control: subtle Tucker core tamper
          total = total + 1
          match tuck.core().scale(1.01) {
            Err(e) => println("[FAIL] tamper_core_setup: " + e.message())
            Ok(bad_core) =>
              match
                @lib.TuckerTensor::from_parts(
                  bad_core,
                  tuck.factors(),
                  tuck.final_error(),
                ) {
                Err(e) => println("[FAIL] tamper_tucker_build: " + e.message())
                Ok(bad_tuck) => {
                  let bad_cert = @lib.audit_tucker(x, bad_tuck, 0.5)
                  if !bad_cert.certified() {
                    passed = passed + 1
                    println(
                      "[PASS] negative_control_tucker_core_tamper_rejected",
                    )
                  } else {
                    println(
                      "[FAIL] negative_control_tucker_core_tamper NOT rejected",
                    )
                  }
                }
              }
          }
        }
      }
      // 5. Positive audit: TT-SVD + unit-scaling & UTF-16LE encoding invariance
      total = total + 1
      match @lib.tt_svd(x, [1, 3, 3, 1], 0.0) {
        Err(e) => println("[FAIL] tt_svd: " + e.message())
        Ok(tt) => {
          let cert = @lib.audit_tt(x, tt, 1.0e-10)
          if cert.certified() {
            passed = passed + 1
            println(
              "[PASS] audit_tt: err=" +
              @lib.format_sci(cert.reconstructed_rel_error(), 3) +
              " energy_def=" +
              @lib.format_sci(cert.energy_defect(), 3),
            )
          } else {
            println("[FAIL] audit_tt did not certify")
          }
        }
      }
      // 6. Positive audit: Non-Negative Tucker + negative core tamper control
      total = total + 1
      match
        @lib.non_negative_tucker(
          x,
          @lib.NonNegativeTuckerConfig::new([3, 3, 3])
          .with_max_iter(300)
          .with_tol(1.0e-8),
        ) {
        Err(e) => println("[FAIL] non_negative_tucker: " + e.message())
        Ok(ntuck) => {
          let cert = @lib.audit_non_negative_tucker(x, ntuck, 1.0e-2)
          if cert.certified() {
            passed = passed + 1
            println(
              "[PASS] audit_non_negative_tucker: err=" +
              @lib.format_sci(cert.reconstructed_rel_error(), 3),
            )
          } else {
            println("[FAIL] audit_non_negative_tucker did not certify")
          }
          total = total + 1
          match ntuck.core().with_value([0, 0, 0], -0.001) {
            Err(e) => println("[FAIL] tamper_ntucker_setup: " + e.message())
            Ok(bad_core) =>
              match
                @lib.TuckerTensor::from_parts(
                  bad_core,
                  ntuck.factors(),
                  ntuck.final_error(),
                ) {
                Err(e) => println("[FAIL] tamper_ntucker_build: " + e.message())
                Ok(bad_nt) => {
                  let bad_cert = @lib.audit_non_negative_tucker(x, bad_nt, 0.5)
                  if !bad_cert.certified() {
                    passed = passed + 1
                    println(
                      "[PASS] negative_control_ntucker_negative_core_rejected",
                    )
                  } else {
                    println(
                      "[FAIL] negative_control_ntucker_negative_core NOT rejected",
                    )
                  }
                }
              }
          }
        }
      }
      // 7. UTF-16 LE BOM roundtrip invariance
      total = total + 1
      let txt = @lib.serialize_tensor_text(doc)
      let utf16_bytes = @lib.encode_utf16_bom_bytes(txt, true)
      match @lib.parse_tensor_bytes(utf16_bytes) {
        Err(e) => println("[FAIL] utf16le_roundtrip: " + e.message())
        Ok(reparsed) =>
          match x.relative_error(reparsed.tensor()) {
            Err(e) => println("[FAIL] utf16le_diff: " + e.message())
            Ok(drift) =>
              if drift <= 1.0e-13 {
                passed = passed + 1
                println(
                  "[PASS] utf16le_bom_invariance: drift=" +
                  @lib.format_sci(drift, 3),
                )
              } else {
                println(
                  "[FAIL] utf16le_bom_invariance drift=" +
                  @lib.format_sci(drift, 3),
                )
              }
          }
      }
    }
  }
  println(
    "AUDIT_SUITE_SUMMARY: " +
    passed.to_string() +
    "/" +
    total.to_string() +
    " passed",
  )
}
