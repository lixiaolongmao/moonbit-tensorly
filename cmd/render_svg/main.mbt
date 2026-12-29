///|
fn main {
  match @lib.demo_fluorescence_document() {
    Err(e) => println("ERROR: " + e.message())
    Ok(doc) => {
      let x = doc.tensor()
      match @lib.compute_mode_spectra(x) {
        Err(e) => println("ERROR: " + e.message())
        Ok(spectra) =>
          match
            @lib.parafac_als(
              x,
              @lib.CpConfig::new(3).with_max_iter(250).with_tol(1.0e-11),
            ) {
            Err(e) => println("ERROR: " + e.message())
            Ok(cp) =>
              match @lib.tucker_hooi(x, @lib.TuckerConfig::new([3, 3, 3])) {
                Err(e) => println("ERROR: " + e.message())
                Ok(tuck) =>
                  match @lib.tt_svd(x, [1, 3, 3, 1], 0.0) {
                    Err(e) => println("ERROR: " + e.message())
                    Ok(tt) => {
                      let cp_cert = @lib.audit_cp(x, cp, 1.0e-6, false)
                      let tuck_cert = @lib.audit_tucker(x, tuck, 1.0e-10)
                      let tt_cert = @lib.audit_tt(x, tt, 1.0e-10)
                      let svg = @lib.render_decomposition_svg(
                        doc, spectra, cp, cp_cert, tuck, tuck_cert, tt, tt_cert,
                      )
                      println(svg)
                    }
                  }
              }
          }
      }
    }
  }
}
