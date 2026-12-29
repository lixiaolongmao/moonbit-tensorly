///|
fn xml_escape(s : String) -> String {
  let buf = StringBuilder()
  for ch in s {
    match ch {
      '&' => buf.write_string("&amp;")
      '<' => buf.write_string("&lt;")
      '>' => buf.write_string("&gt;")
      '"' => buf.write_string("&quot;")
      '\'' => buf.write_string("&apos;")
      other => buf.write_char(other)
    }
  }
  buf.to_string()
}

///|
/// Pure IEEE-754 base-10 logarithm for positive `x > 0` (zero platform `@math.log10` drift).
/// Reduces `x` into `[1.0, 10.0)` by exact powers of `10.0`, then reduces `[1.0, 10.0)` into
/// `[0.707, 1.414]` by powers of `2.0` and evaluates `ln(u) = 2 * sum_{k=0}^{10} z^(2k+1)/(2k+1)`.
fn log10_ieee(x : Double) -> Double {
  if x <= 0.0 || !is_finite(x) {
    return -14.0
  }
  let mut v = x
  let mut e10 = 0
  while v >= 10.0 {
    v = v * 0.1
    e10 = e10 + 1
  }
  while v < 1.0 && e10 > -308 {
    v = v * 10.0
    e10 = e10 - 1
  }
  let mut e2 = 0
  while v >= 1.4142135623730951 {
    v = v * 0.5
    e2 = e2 + 1
  }
  let z = (v - 1.0) / (v + 1.0)
  let z2 = z * z
  let mut term = z
  let mut sum = z
  for k = 1; k <= 10; k = k + 1 {
    term = term * z2
    sum = sum + term / (2 * k + 1).to_double()
  }
  let ln_v = 2.0 * sum + e2.to_double() * 0.6931471805599453
  let inv_ln10 = 0.4342944819032518
  e10.to_double() + ln_v * inv_ln10
}

///|
fn mode_color(mode : Int32) -> String {
  match mode % 5 {
    0 => "#38bdf8"
    1 => "#a78bfa"
    2 => "#34d399"
    3 => "#fbbf24"
    _ => "#fb7185"
  }
}

///|
/// Renders a zero-dependency offline 3-panel SVG summary combining:
/// 1. Mode singular-value scree plot (normalized per mode),
/// 2. CP-ALS log10 error convergence trajectory & component weights,
/// 3. Method comparison (CP vs Tucker HOOI vs TT-SVD compression, error, and audit badges).
pub fn render_decomposition_svg(
  doc : TensorDocument,
  spectra : Array[ModeSpectrum],
  cp : CpTensor,
  cp_audit : AuditCertificate,
  tucker : TuckerTensor,
  tucker_audit : AuditCertificate,
  tt : TtTensor,
  tt_audit : AuditCertificate,
) -> String {
  let width = 1080
  let height = 560
  let buf = StringBuilder()
  buf.write_string(
    "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 " +
    width.to_string() +
    " " +
    height.to_string() +
    "\" width=\"" +
    width.to_string() +
    "\" height=\"" +
    height.to_string() +
    "\" role=\"img\" aria-label=\"Tensor decomposition diagnostics\">\n",
  )
  buf.write_string(
    "<rect x=\"0\" y=\"0\" width=\"" +
    width.to_string() +
    "\" height=\"" +
    height.to_string() +
    "\" fill=\"#0b1220\" rx=\"10\"/>\n",
  )
  // Header
  buf.write_string(
    "<text x=\"24\" y=\"34\" fill=\"#f8fafc\" font-family=\"system-ui,sans-serif\" font-size=\"18\" font-weight=\"700\">moonbit-tensorly Diagnostics: " +
    xml_escape(doc.name) +
    "</text>\n",
  )
  buf.write_string(
    "<text x=\"24\" y=\"54\" fill=\"#94a3b8\" font-family=\"system-ui,sans-serif\" font-size=\"12\">Shape " +
    format_shape(doc.tensor.shape) +
    " | Units: " +
    xml_escape(doc.units) +
    " | ||X||_F = " +
    format_fixed(doc.tensor.frobenius_norm(), 4) +
    "</text>\n",
  )
  // Panel 1: Mode Singular-Value Scree Plot (x: 24..524, y: 74..304)
  buf.write_string(
    "<rect x=\"24\" y=\"74\" width=\"500\" height=\"230\" fill=\"#111c33\" stroke=\"#1e293b\" rx=\"8\"/>\n",
  )
  buf.write_string(
    "<text x=\"40\" y=\"98\" fill=\"#e2e8f0\" font-family=\"system-ui,sans-serif\" font-size=\"13\" font-weight=\"600\">Panel 1: Mode Singular-Value Scree (Normalized s_i / s_0)</text>\n",
  )
  let p1_x0 = 64.0
  let p1_y0 = 116.0
  let p1_w = 432.0
  let p1_h = 152.0
  buf.write_string(
    "<line x1=\"64\" y1=\"116\" x2=\"64\" y2=\"268\" stroke=\"#475569\" stroke-width=\"1\"/>\n",
  )
  buf.write_string(
    "<line x1=\"64\" y1=\"268\" x2=\"496\" y2=\"268\" stroke=\"#475569\" stroke-width=\"1\"/>\n",
  )
  for tick = 0; tick <= 4; tick = tick + 1 {
    let frac = tick.to_double() * 0.25
    let yy = p1_y0 + p1_h * (1.0 - frac)
    buf.write_string(
      "<line x1=\"64\" y1=\"" +
      format_fixed(yy, 1) +
      "\" x2=\"496\" y2=\"" +
      format_fixed(yy, 1) +
      "\" stroke=\"#1e293b\" stroke-dasharray=\"3,3\"/>\n",
    )
    buf.write_string(
      "<text x=\"58\" y=\"" +
      format_fixed(yy + 4.0, 1) +
      "\" fill=\"#94a3b8\" font-family=\"monospace\" font-size=\"10\" text-anchor=\"end\">" +
      format_fixed(frac, 2) +
      "</text>\n",
    )
  }
  let mut max_sv_len = 1
  for m = 0; m < spectra.length(); m = m + 1 {
    if spectra[m].singular_values.length() > max_sv_len {
      max_sv_len = spectra[m].singular_values.length()
    }
  }
  let denom_x = if max_sv_len > 1 { (max_sv_len - 1).to_double() } else { 1.0 }
  for m = 0; m < spectra.length(); m = m + 1 {
    let sp = spectra[m]
    let col = mode_color(m)
    let s0 = if sp.singular_values.length() > 0 && sp.singular_values[0] > 0.0 {
      sp.singular_values[0]
    } else {
      1.0
    }
    let pts = StringBuilder()
    for i = 0; i < sp.singular_values.length(); i = i + 1 {
      let ratio = sp.singular_values[i] / s0
      let clamped = if ratio < 0.0 {
        0.0
      } else if ratio > 1.0 {
        1.0
      } else {
        ratio
      }
      let xx = p1_x0 + p1_w * (i.to_double() / denom_x)
      let yy = p1_y0 + p1_h * (1.0 - clamped)
      if i > 0 {
        pts.write_char(' ')
      }
      pts.write_string(format_fixed(xx, 1) + "," + format_fixed(yy, 1))
    }
    buf.write_string(
      "<polyline fill=\"none\" stroke=\"" +
      col +
      "\" stroke-width=\"2\" points=\"" +
      pts.to_string() +
      "\"/>\n",
    )
    for i = 0; i < sp.singular_values.length(); i = i + 1 {
      let ratio = sp.singular_values[i] / s0
      let clamped = if ratio < 0.0 {
        0.0
      } else if ratio > 1.0 {
        1.0
      } else {
        ratio
      }
      let xx = p1_x0 + p1_w * (i.to_double() / denom_x)
      let yy = p1_y0 + p1_h * (1.0 - clamped)
      buf.write_string(
        "<circle cx=\"" +
        format_fixed(xx, 1) +
        "\" cy=\"" +
        format_fixed(yy, 1) +
        "\" r=\"3.2\" fill=\"" +
        col +
        "\"/>\n",
      )
    }
    // Adaptive legend pill: wraps cleanly inside Panel 1 (x: 24..524) for 5-D+ tensors
    let per_row = 4
    let col_idx = m % per_row
    let row_idx = m / per_row
    if row_idx < 2 {
      let leg_x = 64 + col_idx * 108
      let leg_y = 276 + row_idx * 14
      buf.write_string(
        "<rect x=\"" +
        leg_x.to_string() +
        "\" y=\"" +
        leg_y.to_string() +
        "\" width=\"10\" height=\"10\" fill=\"" +
        col +
        "\" rx=\"2\"/>\n",
      )
      buf.write_string(
        "<text x=\"" +
        (leg_x + 14).to_string() +
        "\" y=\"" +
        (leg_y + 9).to_string() +
        "\" fill=\"#cbd5e1\" font-family=\"monospace\" font-size=\"10\">M" +
        m.to_string() +
        " (r=" +
        sp.numerical_rank.to_string() +
        ")</text>\n",
      )
    }
  }
  // Panel 2: CP-ALS Convergence Curve (x: 544..1056, y: 74..304)
  buf.write_string(
    "<rect x=\"544\" y=\"74\" width=\"512\" height=\"230\" fill=\"#111c33\" stroke=\"#1e293b\" rx=\"8\"/>\n",
  )
  buf.write_string(
    "<text x=\"560\" y=\"98\" fill=\"#e2e8f0\" font-family=\"system-ui,sans-serif\" font-size=\"13\" font-weight=\"600\">Panel 2: CP-ALS Convergence (log10 Relative Error, R=" +
    cp.rank.to_string() +
    ")</text>\n",
  )
  let p2_x0 = 594.0
  let p2_y0 = 116.0
  let p2_w = 434.0
  let p2_h = 152.0
  buf.write_string(
    "<line x1=\"594\" y1=\"116\" x2=\"594\" y2=\"268\" stroke=\"#475569\" stroke-width=\"1\"/>\n",
  )
  buf.write_string(
    "<line x1=\"594\" y1=\"268\" x2=\"1028\" y2=\"268\" stroke=\"#475569\" stroke-width=\"1\"/>\n",
  )
  let errs = cp.rec_errors
  let log_min = -14.0
  let log_max = 0.0
  for tick = 0; tick <= 2; tick = tick + 1 {
    let lv = log_min + (log_max - log_min) * (tick.to_double() * 0.5)
    let yy = p2_y0 + p2_h * (1.0 - (lv - log_min) / (log_max - log_min))
    buf.write_string(
      "<line x1=\"594\" y1=\"" +
      format_fixed(yy, 1) +
      "\" x2=\"1028\" y2=\"" +
      format_fixed(yy, 1) +
      "\" stroke=\"#1e293b\" stroke-dasharray=\"3,3\"/>\n",
    )
    buf.write_string(
      "<text x=\"588\" y=\"" +
      format_fixed(yy + 4.0, 1) +
      "\" fill=\"#94a3b8\" font-family=\"monospace\" font-size=\"10\" text-anchor=\"end\">1e" +
      lv.to_int().to_string() +
      "</text>\n",
    )
  }
  if errs.length() > 0 {
    let e_pts = StringBuilder()
    let denom_e = if errs.length() > 1 {
      (errs.length() - 1).to_double()
    } else {
      1.0
    }
    for i = 0; i < errs.length(); i = i + 1 {
      let ev = if errs[i] > 1.0e-14 { errs[i] } else { 1.0e-14 }
      let lv = log10_ieee(ev)
      let clamped_l = if lv < log_min {
        log_min
      } else if lv > log_max {
        log_max
      } else {
        lv
      }
      let xx = p2_x0 + p2_w * (i.to_double() / denom_e)
      let yy = p2_y0 +
        p2_h * (1.0 - (clamped_l - log_min) / (log_max - log_min))
      if i > 0 {
        e_pts.write_char(' ')
      }
      e_pts.write_string(format_fixed(xx, 1) + "," + format_fixed(yy, 1))
    }
    buf.write_string(
      "<polyline fill=\"none\" stroke=\"#34d399\" stroke-width=\"2.2\" points=\"" +
      e_pts.to_string() +
      "\"/>\n",
    )
  }
  buf.write_string(
    "<text x=\"594\" y=\"289\" fill=\"#94a3b8\" font-family=\"monospace\" font-size=\"10\">Iterations: " +
    cp.iterations.to_string() +
    " | Final Rel. Error: " +
    format_sci(cp.final_error, 3) +
    "</text>\n",
  )
  // Panel 3: Method Benchmark & Audit Comparison (x: 24..1056, y: 324..536)
  buf.write_string(
    "<rect x=\"24\" y=\"324\" width=\"1032\" height=\"212\" fill=\"#111c33\" stroke=\"#1e293b\" rx=\"8\"/>\n",
  )
  buf.write_string(
    "<text x=\"40\" y=\"348\" fill=\"#e2e8f0\" font-family=\"system-ui,sans-serif\" font-size=\"13\" font-weight=\"600\">Panel 3: Decomposition Benchmark (Compression Ratio, Accuracy &amp; Independent Audit)</text>\n",
  )
  let labels : Array[String] = [
    "CP-ALS (R=" + cp.rank.to_string() + ")",
    "Tucker HOOI " + format_shape(tucker.ranks),
    "TT-SVD " + format_shape(tt.ranks),
  ]
  let ratios : Array[Double] = [
    cp_compression_ratio(cp),
    tucker_compression_ratio(tucker),
    tt_compression_ratio(tt),
  ]
  let rel_errs : Array[Double] = [
    cp_audit.reconstructed_rel_error,
    tucker_audit.reconstructed_rel_error,
    tt_audit.reconstructed_rel_error,
  ]
  let certs : Array[Bool] = [
    cp_audit.certified,
    tucker_audit.certified,
    tt_audit.certified,
  ]
  let bar_colors : Array[String] = ["#38bdf8", "#a78bfa", "#34d399"]
  let mut max_ratio = 1.0
  for i = 0; i < ratios.length(); i = i + 1 {
    if ratios[i] > max_ratio {
      max_ratio = ratios[i]
    }
  }
  for i = 0; i < 3; i = i + 1 {
    let row_y = 376 + i * 50
    buf.write_string(
      "<text x=\"44\" y=\"" +
      (row_y + 18).to_string() +
      "\" fill=\"#f8fafc\" font-family=\"monospace\" font-size=\"12\">" +
      xml_escape(labels[i]) +
      "</text>\n",
    )
    let bar_x = 290.0
    let bar_max_w = 340.0
    let bw = bar_max_w * (ratios[i] / max_ratio)
    let safe_bw = if bw < 6.0 { 6.0 } else { bw }
    buf.write_string(
      "<rect x=\"290\" y=\"" +
      (row_y + 4).to_string() +
      "\" width=\"" +
      format_fixed(safe_bw, 1) +
      "\" height=\"20\" fill=\"" +
      bar_colors[i] +
      "\" rx=\"4\"/>\n",
    )
    buf.write_string(
      "<text x=\"" +
      format_fixed(bar_x + safe_bw + 10.0, 1) +
      "\" y=\"" +
      (row_y + 18).to_string() +
      "\" fill=\"#cbd5e1\" font-family=\"monospace\" font-size=\"11\">" +
      format_fixed(ratios[i], 2) +
      "x</text>\n",
    )
    buf.write_string(
      "<text x=\"720\" y=\"" +
      (row_y + 18).to_string() +
      "\" fill=\"#94a3b8\" font-family=\"monospace\" font-size=\"11\">err=" +
      format_sci(rel_errs[i], 3) +
      "</text>\n",
    )
    let badge_bg = if certs[i] { "#065f46" } else { "#991b1b" }
    let badge_fg = if certs[i] { "#d1fae5" } else { "#fee2e2" }
    let badge_txt = if certs[i] { "CERTIFIED" } else { "FAILED" }
    buf.write_string(
      "<rect x=\"910\" y=\"" +
      (row_y + 2).to_string() +
      "\" width=\"116\" height=\"22\" fill=\"" +
      badge_bg +
      "\" rx=\"11\"/>\n",
    )
    buf.write_string(
      "<text x=\"968\" y=\"" +
      (row_y + 17).to_string() +
      "\" fill=\"" +
      badge_fg +
      "\" font-family=\"system-ui,sans-serif\" font-size=\"11\" font-weight=\"700\" text-anchor=\"middle\">" +
      badge_txt +
      "</text>\n",
    )
  }
  buf.write_string("</svg>\n")
  buf.to_string()
}
