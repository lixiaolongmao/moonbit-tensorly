///|
fn wrap_ok(body : String) -> String {
  "0\n" + body
}

///|
fn wrap_input_err(err : @lib.TensorError) -> String {
  "2\n" + @lib.error_to_json(err)
}

///|
fn wrap_gate_fail(body : String) -> String {
  "3\n" + body
}

///|
fn parse_ranks_csv(csv : String) -> Result[Array[Int32], @lib.TensorError] {
  let chars = csv.to_array()
  let mut has_non_ws = false
  for i = 0; i < chars.length(); i = i + 1 {
    if chars[i] != ' ' &&
      chars[i] != '\t' &&
      chars[i] != '\n' &&
      chars[i] != '\r' {
      has_non_ws = true
      break
    }
  }
  if !has_non_ws {
    return Ok([])
  }
  let out : Array[Int32] = []
  let buf = StringBuilder()
  for i = 0; i <= chars.length(); i = i + 1 {
    let at_end = i == chars.length()
    let is_sep = if at_end {
      true
    } else {
      let c = chars[i]
      c == ',' || c == ' ' || c == '\t' || c == ';'
    }
    if is_sep {
      let tok = buf.to_string()
      if tok.length() > 0 {
        let mut acc : Int64 = 0L
        for ch in tok {
          let cp = ch.to_int()
          if cp < 48 || cp > 57 {
            return Err(
              @lib.InvalidRank("Invalid integer in ranks list: '" + tok + "'"),
            )
          }
          acc = acc * 10L + (cp - 48).to_int64()
          if acc > 2147483647L {
            return Err(
              @lib.InvalidRank("Rank integer overflow in list: '" + tok + "'"),
            )
          }
        }
        if acc <= 0L {
          return Err(@lib.InvalidRank("Rank entries must be positive"))
        }
        out.push(acc.to_int())
        buf.reset()
      }
    } else {
      buf.write_char(chars[i])
    }
  }
  Ok(out)
}

///|
fn default_tucker_ranks(shape : Array[Int32], rank : Int32) -> Array[Int32] {
  let out : Array[Int32] = Array::make(shape.length(), 1)
  for m = 0; m < shape.length(); m = m + 1 {
    let r = if rank > 0 && rank < shape[m] { rank } else { shape[m] }
    out[m] = if r < 1 { 1 } else { r }
  }
  out
}

///|
fn default_tt_ranks(shape : Array[Int32], rank : Int32) -> Array[Int32] {
  let ndim = shape.length()
  let out : Array[Int32] = Array::make(ndim + 1, 1)
  for k = 1; k < ndim; k = k + 1 {
    out[k] = if rank > 0 { rank } else { 3 }
  }
  out
}

///|
/// CLI `info`: parses raw bytes fail-closed and reports tensor metadata + mode singular-value spectra.
#export_name("cli_info")
pub fn cli_info(raw : Bytes) -> String {
  match @lib.parse_tensor_bytes(raw) {
    Err(e) => wrap_input_err(e)
    Ok(doc) =>
      match @lib.compute_mode_spectra(doc.tensor()) {
        Err(e) => wrap_input_err(e)
        Ok(spectra) => wrap_ok(@lib.tensor_info_to_json(doc, spectra))
      }
  }
}

///|
/// CLI `unfold`: unfolds tensor along `mode` in TensorLy C-order.
#export_name("cli_unfold")
pub fn cli_unfold(raw : Bytes, mode : Int32) -> String {
  match @lib.parse_tensor_bytes(raw) {
    Err(e) => wrap_input_err(e)
    Ok(doc) =>
      match @lib.unfold(doc.tensor(), mode) {
        Err(e) => wrap_input_err(e)
        Ok(unf) => wrap_ok(@lib.unfold_to_json(doc, mode, unf))
      }
  }
}

///|
/// CLI `cp`: computes CP / PARAFAC ALS decomposition and attaches an independent audit certificate.
#export_name("cli_cp")
pub fn cli_cp(
  raw : Bytes,
  rank : Int32,
  use_svd_init : Bool,
  seed : Int32,
  max_iter : Int32,
  tol : Double,
) -> String {
  match @lib.parse_tensor_bytes(raw) {
    Err(e) => wrap_input_err(e)
    Ok(doc) => {
      let init_mode = if use_svd_init {
        @lib.SvdInit
      } else {
        @lib.DeterministicInit(seed)
      }
      let cfg = @lib.CpConfig::new(rank)
        .with_init(init_mode)
        .with_max_iter(max_iter)
        .with_tol(tol)
      match @lib.parafac_als(doc.tensor(), cfg) {
        Err(e) => wrap_input_err(e)
        Ok(cp) => {
          let cert = @lib.audit_cp(doc.tensor(), cp, 1.0, false)
          wrap_ok(@lib.cp_to_json(doc, cp, cert, false))
        }
      }
    }
  }
}

///|
/// CLI `ncp`: computes Non-Negative CP (HALS) decomposition and attaches an independent non-negativity audit.
#export_name("cli_ncp")
pub fn cli_ncp(
  raw : Bytes,
  rank : Int32,
  use_svd_init : Bool,
  seed : Int32,
  max_iter : Int32,
  tol : Double,
) -> String {
  match @lib.parse_tensor_bytes(raw) {
    Err(e) => wrap_input_err(e)
    Ok(doc) => {
      let init_mode = if use_svd_init {
        @lib.SvdInit
      } else {
        @lib.DeterministicInit(seed)
      }
      let cfg = @lib.CpConfig::new(rank)
        .with_init(init_mode)
        .with_max_iter(max_iter)
        .with_tol(tol)
      match @lib.non_negative_parafac(doc.tensor(), cfg) {
        Err(e) => wrap_input_err(e)
        Ok(ncp) => {
          let cert = @lib.audit_cp(doc.tensor(), ncp, 1.0, true)
          wrap_ok(@lib.cp_to_json(doc, ncp, cert, true))
        }
      }
    }
  }
}

///|
/// CLI `tucker`: computes Tucker HOSVD or HOOI decomposition and attaches an independent audit certificate.
#export_name("cli_tucker")
pub fn cli_tucker(
  raw : Bytes,
  ranks_csv : String,
  use_hooi : Bool,
  max_iter : Int32,
  tol : Double,
) -> String {
  match @lib.parse_tensor_bytes(raw) {
    Err(e) => wrap_input_err(e)
    Ok(doc) =>
      match parse_ranks_csv(ranks_csv) {
        Err(e) => wrap_input_err(e)
        Ok(parsed_ranks) => {
          let ranks = if parsed_ranks.length() == 0 {
            doc.tensor().shape()
          } else {
            parsed_ranks
          }
          let cfg = @lib.TuckerConfig::new(ranks)
            .with_hooi(use_hooi)
            .with_max_iter(max_iter)
            .with_tol(tol)
          match @lib.tucker_hooi(doc.tensor(), cfg) {
            Err(e) => wrap_input_err(e)
            Ok(tuck) => {
              let cert = @lib.audit_tucker(doc.tensor(), tuck, 1.0)
              wrap_ok(@lib.tucker_to_json(doc, tuck, cert, use_hooi))
            }
          }
        }
      }
  }
}

///|
/// CLI `ntucker`: computes Non-Negative Tucker decomposition and attaches an independent audit certificate.
#export_name("cli_ntucker")
pub fn cli_ntucker(
  raw : Bytes,
  ranks_csv : String,
  use_svd_init : Bool,
  seed : Int32,
  max_iter : Int32,
  tol : Double,
) -> String {
  match @lib.parse_tensor_bytes(raw) {
    Err(e) => wrap_input_err(e)
    Ok(doc) =>
      match parse_ranks_csv(ranks_csv) {
        Err(e) => wrap_input_err(e)
        Ok(parsed_ranks) => {
          let ranks = if parsed_ranks.length() == 0 {
            default_tucker_ranks(doc.tensor().shape(), 3)
          } else {
            parsed_ranks
          }
          let init_mode = if use_svd_init {
            @lib.SvdInit
          } else {
            @lib.DeterministicInit(seed)
          }
          let cfg = @lib.NonNegativeTuckerConfig::new(ranks)
            .with_init(init_mode)
            .with_max_iter(max_iter)
            .with_tol(tol)
          match @lib.non_negative_tucker(doc.tensor(), cfg) {
            Err(e) => wrap_input_err(e)
            Ok(ntuck) => {
              let cert = @lib.audit_non_negative_tucker(
                doc.tensor(),
                ntuck,
                1.0,
              )
              wrap_ok(@lib.ntucker_to_json(doc, ntuck, cert))
            }
          }
        }
      }
  }
}

///|
/// CLI `complete`: performs Masked CP-ALS Tensor Completion given a tensor and binary observation mask.
#export_name("cli_complete")
pub fn cli_complete(
  raw_tensor : Bytes,
  raw_mask : Bytes,
  rank : Int32,
  use_svd_init : Bool,
  seed : Int32,
  max_iter : Int32,
  tol : Double,
) -> String {
  match @lib.parse_tensor_bytes(raw_tensor) {
    Err(e) => wrap_input_err(e)
    Ok(doc) =>
      match @lib.parse_tensor_bytes(raw_mask) {
        Err(e) => wrap_input_err(e)
        Ok(mask_doc) => {
          let x = doc.tensor()
          let mask = mask_doc.tensor()
          let init_mode = if use_svd_init {
            @lib.SvdInit
          } else {
            @lib.DeterministicInit(seed)
          }
          let cfg = @lib.CpConfig::new(rank)
            .with_init(init_mode)
            .with_max_iter(max_iter)
            .with_tol(tol)
          match @lib.parafac_als_masked(x, mask, cfg) {
            Err(e) => wrap_input_err(e)
            Ok(cp) =>
              match @lib.cp_to_tensor(cp) {
                Err(e) => wrap_input_err(e)
                Ok(completed) => {
                  let mask_arr = mask.to_array()
                  let mut obs_count = 0
                  for i = 0; i < mask_arr.length(); i = i + 1 {
                    if mask_arr[i] == 1.0 {
                      obs_count = obs_count + 1
                    }
                  }
                  let cert = @lib.audit_cp_masked(x, mask, cp, 1.0)
                  wrap_ok(
                    @lib.cp_masked_to_json(doc, cp, completed, obs_count, cert),
                  )
                }
              }
          }
        }
      }
  }
}

///|
/// CLI `tt`: computes Tensor-Train TT-SVD decomposition and attaches an independent audit certificate.
#export_name("cli_tt")
pub fn cli_tt(raw : Bytes, ranks_csv : String, tol : Double) -> String {
  match @lib.parse_tensor_bytes(raw) {
    Err(e) => wrap_input_err(e)
    Ok(doc) =>
      match parse_ranks_csv(ranks_csv) {
        Err(e) => wrap_input_err(e)
        Ok(ranks) =>
          match @lib.tt_svd(doc.tensor(), ranks, tol) {
            Err(e) => wrap_input_err(e)
            Ok(tt) => {
              let cert = @lib.audit_tt(doc.tensor(), tt, 1.0)
              wrap_ok(@lib.tt_to_json(doc, tt, cert, "tt"))
            }
          }
      }
  }
}

///|
/// CLI `tt-round`: builds exact full-rank TT-SVD then runs core-space Oseledets TT-Rounding.
#export_name("cli_tt_round")
pub fn cli_tt_round(raw : Bytes, ranks_csv : String, tol : Double) -> String {
  match @lib.parse_tensor_bytes(raw) {
    Err(e) => wrap_input_err(e)
    Ok(doc) =>
      match parse_ranks_csv(ranks_csv) {
        Err(e) => wrap_input_err(e)
        Ok(ranks) =>
          match @lib.tt_svd(doc.tensor(), [], 0.0) {
            Err(e) => wrap_input_err(e)
            Ok(full_tt) =>
              match @lib.tt_round(full_tt, ranks, tol) {
                Err(e) => wrap_input_err(e)
                Ok(rounded) =>
                  // Recompute exact error relative to original dense tensor for independent audit
                  match @lib.tt_to_tensor(rounded) {
                    Err(e) => wrap_input_err(e)
                    Ok(recon) =>
                      match doc.tensor().relative_error(recon) {
                        Err(e) => wrap_input_err(e)
                        Ok(exact_err) =>
                          match
                            @lib.TtTensor::from_parts(
                              rounded.cores(),
                              exact_err,
                            ) {
                            Err(e) => wrap_input_err(e)
                            Ok(audited_tt) => {
                              let cert = @lib.audit_tt(
                                doc.tensor(),
                                audited_tt,
                                1.0,
                              )
                              wrap_ok(
                                @lib.tt_to_json(
                                  doc, audited_tt, cert, "tt-round",
                                ),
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

///|
/// CLI `audit`: runs independent fail-closed verification for `cp`, `ncp`, `tucker`, `tt`, or `all`.
/// Returns exit code `0` if every requested certificate certifies within `max_error`, else `3`.
#export_name("cli_audit")
pub fn cli_audit(
  raw : Bytes,
  method_name : String,
  rank : Int32,
  ranks_csv : String,
  max_error : Double,
) -> String {
  match @lib.parse_tensor_bytes(raw) {
    Err(e) => wrap_input_err(e)
    Ok(doc) => {
      let x = doc.tensor()
      match parse_ranks_csv(ranks_csv) {
        Err(e) => wrap_input_err(e)
        Ok(parsed_ranks) =>
          match method_name {
            "cp" =>
              match
                @lib.parafac_als(
                  x,
                  @lib.CpConfig::new(rank).with_max_iter(250).with_tol(1.0e-10),
                ) {
                Err(e) => wrap_input_err(e)
                Ok(cp) => {
                  let cert = @lib.audit_cp(x, cp, max_error, false)
                  let body = @lib.audit_to_json(cert) + "\n"
                  if cert.certified() {
                    wrap_ok(body)
                  } else {
                    wrap_gate_fail(body)
                  }
                }
              }
            "ncp" =>
              match
                @lib.non_negative_parafac(
                  x,
                  @lib.CpConfig::new(rank).with_max_iter(300).with_tol(1.0e-9),
                ) {
                Err(e) => wrap_input_err(e)
                Ok(ncp) => {
                  let cert = @lib.audit_cp(x, ncp, max_error, true)
                  let body = @lib.audit_to_json(cert) + "\n"
                  if cert.certified() {
                    wrap_ok(body)
                  } else {
                    wrap_gate_fail(body)
                  }
                }
              }
            "tucker" => {
              let t_ranks = if parsed_ranks.length() == 0 {
                default_tucker_ranks(x.shape(), rank)
              } else {
                parsed_ranks
              }
              match @lib.tucker_hooi(x, @lib.TuckerConfig::new(t_ranks)) {
                Err(e) => wrap_input_err(e)
                Ok(tuck) => {
                  let cert = @lib.audit_tucker(x, tuck, max_error)
                  let body = @lib.audit_to_json(cert) + "\n"
                  if cert.certified() {
                    wrap_ok(body)
                  } else {
                    wrap_gate_fail(body)
                  }
                }
              }
            }
            "ntucker" => {
              let t_ranks = if parsed_ranks.length() == 0 {
                default_tucker_ranks(x.shape(), rank)
              } else {
                parsed_ranks
              }
              match
                @lib.non_negative_tucker(
                  x,
                  @lib.NonNegativeTuckerConfig::new(t_ranks)
                  .with_max_iter(300)
                  .with_tol(1.0e-8),
                ) {
                Err(e) => wrap_input_err(e)
                Ok(ntuck) => {
                  let cert = @lib.audit_non_negative_tucker(x, ntuck, max_error)
                  let body = @lib.audit_to_json(cert) + "\n"
                  if cert.certified() {
                    wrap_ok(body)
                  } else {
                    wrap_gate_fail(body)
                  }
                }
              }
            }
            "tt" => {
              let tt_r = if parsed_ranks.length() == 0 {
                default_tt_ranks(x.shape(), rank)
              } else {
                parsed_ranks
              }
              match @lib.tt_svd(x, tt_r, 0.0) {
                Err(e) => wrap_input_err(e)
                Ok(tt) => {
                  let cert = @lib.audit_tt(x, tt, max_error)
                  let body = @lib.audit_to_json(cert) + "\n"
                  if cert.certified() {
                    wrap_ok(body)
                  } else {
                    wrap_gate_fail(body)
                  }
                }
              }
            }
            "all" => {
              let t_ranks = if parsed_ranks.length() == 0 {
                default_tucker_ranks(x.shape(), rank)
              } else {
                parsed_ranks
              }
              let tt_r = default_tt_ranks(x.shape(), rank)
              match
                @lib.parafac_als(
                  x,
                  @lib.CpConfig::new(rank).with_max_iter(250).with_tol(1.0e-10),
                ) {
                Err(e) => wrap_input_err(e)
                Ok(cp) =>
                  match @lib.tucker_hooi(x, @lib.TuckerConfig::new(t_ranks)) {
                    Err(e) => wrap_input_err(e)
                    Ok(tuck) =>
                      match @lib.tt_svd(x, tt_r, 0.0) {
                        Err(e) => wrap_input_err(e)
                        Ok(tt) => {
                          let c1 = @lib.audit_cp(x, cp, max_error, false)
                          let c2 = @lib.audit_tucker(x, tuck, max_error)
                          let c3 = @lib.audit_tt(x, tt, max_error)
                          let all_ok = c1.certified() &&
                            c2.certified() &&
                            c3.certified()
                          let buf = StringBuilder()
                          buf.write_string("{\n")
                          buf.write_string(
                            "  \"schema\": \"" +
                            @lib.json_schema_version +
                            "\",\n",
                          )
                          buf.write_string("  \"ok\": true,\n")
                          buf.write_string("  \"command\": \"audit\",\n")
                          buf.write_string(
                            "  \"certified\": " +
                            (if all_ok { "true" } else { "false" }) +
                            ",\n",
                          )
                          buf.write_string("  \"certificates\": [\n")
                          buf.write_string(@lib.audit_to_json(c1) + ",\n")
                          buf.write_string(@lib.audit_to_json(c2) + ",\n")
                          buf.write_string(@lib.audit_to_json(c3) + "\n")
                          buf.write_string("  ]\n}\n")
                          let body = buf.to_string()
                          if all_ok {
                            wrap_ok(body)
                          } else {
                            wrap_gate_fail(body)
                          }
                        }
                      }
                  }
              }
            }
            other =>
              wrap_input_err(
                @lib.InvalidParameter(
                  "Unsupported audit method '" +
                  other +
                  "' (expected cp, ncp, tucker, ntucker, tt, or all)",
                ),
              )
          }
      }
    }
  }
}

///|
/// CLI `diff`: compares two tensor documents in canonical physical C-order space.
/// Returns exit code `0` if shapes match and `relative_frobenius_diff <= tol`, else `3` (or `2` on parse error).
#export_name("cli_diff")
pub fn cli_diff(raw_a : Bytes, raw_b : Bytes, tol : Double) -> String {
  if tol < 0.0 || tol.is_nan() || tol.is_inf() {
    return wrap_input_err(
      @lib.InvalidParameter("diff tolerance must be finite and >= 0"),
    )
  }
  match @lib.parse_tensor_bytes(raw_a) {
    Err(e) => wrap_input_err(e)
    Ok(doc_a) =>
      match @lib.parse_tensor_bytes(raw_b) {
        Err(e) => wrap_input_err(e)
        Ok(doc_b) =>
          match doc_a.tensor().sub(doc_b.tensor()) {
            Err(e) => wrap_input_err(e)
            Ok(diff_t) => {
              let max_abs_d = diff_t.max_abs()
              match doc_a.tensor().relative_error(doc_b.tensor()) {
                Err(e) => wrap_input_err(e)
                Ok(rel_d) => {
                  let passed = rel_d <= tol
                  let body = @lib.diff_to_json(
                    doc_a, doc_b, max_abs_d, rel_d, tol, passed,
                  )
                  if passed {
                    wrap_ok(body)
                  } else {
                    wrap_gate_fail(body)
                  }
                }
              }
            }
          }
      }
  }
}

///|
/// CLI `render-svg`: runs CP, Tucker HOOI, TT-SVD + independent audits and renders offline SVG.
#export_name("cli_render_svg")
pub fn cli_render_svg(raw : Bytes, rank : Int32) -> String {
  match @lib.parse_tensor_bytes(raw) {
    Err(e) => wrap_input_err(e)
    Ok(doc) => {
      let x = doc.tensor()
      let eff_r = if rank > 0 { rank } else { 3 }
      let t_ranks = default_tucker_ranks(x.shape(), eff_r)
      let tt_r = default_tt_ranks(x.shape(), eff_r)
      match @lib.compute_mode_spectra(x) {
        Err(e) => wrap_input_err(e)
        Ok(spectra) =>
          match
            @lib.parafac_als(
              x,
              @lib.CpConfig::new(eff_r).with_max_iter(200).with_tol(1.0e-9),
            ) {
            Err(e) => wrap_input_err(e)
            Ok(cp) =>
              match @lib.tucker_hooi(x, @lib.TuckerConfig::new(t_ranks)) {
                Err(e) => wrap_input_err(e)
                Ok(tuck) =>
                  match @lib.tt_svd(x, tt_r, 0.0) {
                    Err(e) => wrap_input_err(e)
                    Ok(tt) => {
                      let c1 = @lib.audit_cp(x, cp, 1.0, false)
                      let c2 = @lib.audit_tucker(x, tuck, 1.0)
                      let c3 = @lib.audit_tt(x, tt, 1.0)
                      wrap_ok(
                        @lib.render_decomposition_svg(
                          doc, spectra, cp, c1, tuck, c2, tt, c3,
                        ),
                      )
                    }
                  }
              }
          }
      }
    }
  }
}

///|
/// CLI `render-html`: runs CP, Tucker HOOI, TT-SVD + independent audits and renders offline HTML5 dashboard.
#export_name("cli_render_html")
pub fn cli_render_html(raw : Bytes, rank : Int32) -> String {
  match @lib.parse_tensor_bytes(raw) {
    Err(e) => wrap_input_err(e)
    Ok(doc) => {
      let x = doc.tensor()
      let eff_r = if rank > 0 { rank } else { 3 }
      let t_ranks = default_tucker_ranks(x.shape(), eff_r)
      let tt_r = default_tt_ranks(x.shape(), eff_r)
      match @lib.compute_mode_spectra(x) {
        Err(e) => wrap_input_err(e)
        Ok(spectra) =>
          match
            @lib.parafac_als(
              x,
              @lib.CpConfig::new(eff_r).with_max_iter(200).with_tol(1.0e-9),
            ) {
            Err(e) => wrap_input_err(e)
            Ok(cp) =>
              match @lib.tucker_hooi(x, @lib.TuckerConfig::new(t_ranks)) {
                Err(e) => wrap_input_err(e)
                Ok(tuck) =>
                  match @lib.tt_svd(x, tt_r, 0.0) {
                    Err(e) => wrap_input_err(e)
                    Ok(tt) => {
                      let c1 = @lib.audit_cp(x, cp, 1.0, false)
                      let c2 = @lib.audit_tucker(x, tuck, 1.0)
                      let c3 = @lib.audit_tt(x, tt, 1.0)
                      wrap_ok(
                        @lib.render_audit_html(
                          doc, spectra, cp, c1, tuck, c2, tt, c3,
                        ),
                      )
                    }
                  }
              }
          }
      }
    }
  }
}
