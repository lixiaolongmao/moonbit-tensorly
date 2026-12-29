///|
/// Schema version identifier embedded in all structured JSON outputs.
pub let json_schema_version : String = "lixiaolongmao.tensorly.v1"

///|
fn pow10_double(d : Int32) -> Double {
  let mut p = 1.0
  for _i = 0; _i < d; _i = _i + 1 {
    p = p * 10.0
  }
  p
}

///|
/// Formats a finite `Double` with exact fixed `decimals` digits (`0..=12`),
/// producing byte-identical strings across `js`, `wasm-gc`, and `native` targets.
pub fn format_fixed(value : Double, decimals : Int32) -> String {
  if !is_finite(value) {
    return "0.0"
  }
  let d = if decimals < 0 { 0 } else if decimals > 12 { 12 } else { decimals }
  let neg = value < 0.0
  let abs_v = if neg { -value } else { value }
  let scale = pow10_double(d)
  let scaled = (abs_v * scale + 0.5).floor()
  // Guard against Int64 overflow for very large magnitudes
  if scaled >= 9.0e18 {
    return format_sci(value, if d < 6 { 6 } else { d })
  }
  let total_int = scaled.to_int64()
  let mut pow10 : Int64 = 1L
  for _i = 0; _i < d; _i = _i + 1 {
    pow10 = pow10 * 10L
  }
  let int_part = total_int / pow10
  let frac_part = total_int % pow10
  let buf = StringBuilder()
  if neg && (int_part > 0L || frac_part > 0L) {
    buf.write_char('-')
  }
  buf.write_string(int_part.to_string())
  if d > 0 {
    buf.write_char('.')
    let frac_str = frac_part.to_string()
    let pad = d - frac_str.length()
    for _p = 0; _p < pad; _p = _p + 1 {
      buf.write_char('0')
    }
    buf.write_string(frac_str)
  }
  buf.to_string()
}

///|
/// Formats a finite `Double` in deterministic scientific notation (e.g. `1.2345e-06`),
/// producing byte-identical output across `js`, `wasm-gc`, and `native` targets.
pub fn format_sci(value : Double, decimals : Int32) -> String {
  if !is_finite(value) {
    return "0.0000e+00"
  }
  let d = if decimals < 1 { 1 } else if decimals > 12 { 12 } else { decimals }
  if value == 0.0 {
    let buf = StringBuilder()
    buf.write_string("0.")
    for _i = 0; _i < d; _i = _i + 1 {
      buf.write_char('0')
    }
    buf.write_string("e+00")
    return buf.to_string()
  }
  let neg = value < 0.0
  let mut abs_v = if neg { -value } else { value }
  let mut exp = 0
  while abs_v >= 10.0 {
    abs_v = abs_v * 0.1
    exp = exp + 1
  }
  while abs_v < 1.0 && exp > -308 {
    abs_v = abs_v * 10.0
    exp = exp - 1
  }
  let scale = pow10_double(d)
  let mut rounded = (abs_v * scale + 0.5).floor()
  let limit = 10.0 * scale
  if rounded >= limit {
    rounded = rounded * 0.1
    exp = exp + 1
  }
  let total_int = rounded.to_int64()
  let mut pow10 : Int64 = 1L
  for _i = 0; _i < d; _i = _i + 1 {
    pow10 = pow10 * 10L
  }
  let lead = total_int / pow10
  let frac = total_int % pow10
  let buf = StringBuilder()
  if neg {
    buf.write_char('-')
  }
  buf.write_string(lead.to_string())
  buf.write_char('.')
  let frac_str = frac.to_string()
  let pad = d - frac_str.length()
  for _p = 0; _p < pad; _p = _p + 1 {
    buf.write_char('0')
  }
  buf.write_string(frac_str)
  buf.write_char('e')
  if exp >= 0 {
    buf.write_char('+')
    if exp < 10 {
      buf.write_char('0')
    }
    buf.write_string(exp.to_string())
  } else {
    buf.write_char('-')
    let aexp = -exp
    if aexp < 10 {
      buf.write_char('0')
    }
    buf.write_string(aexp.to_string())
  }
  buf.to_string()
}

///|
fn format_json_number(value : Double) -> String {
  if !is_finite(value) {
    return "0.0"
  }
  let av = value.abs()
  if av == 0.0 {
    "0.0"
  } else if av >= 1.0e-4 && av < 1.0e9 {
    format_fixed(value, 12)
  } else {
    format_sci(value, 10)
  }
}

///|
fn write_int_array_json(buf : StringBuilder, arr : Array[Int32]) -> Unit {
  buf.write_char('[')
  for i = 0; i < arr.length(); i = i + 1 {
    if i > 0 {
      buf.write_string(", ")
    }
    buf.write_string(arr[i].to_string())
  }
  buf.write_char(']')
}

///|
fn write_double_array_json(buf : StringBuilder, arr : Array[Double]) -> Unit {
  buf.write_char('[')
  for i = 0; i < arr.length(); i = i + 1 {
    if i > 0 {
      buf.write_string(", ")
    }
    buf.write_string(format_json_number(arr[i]))
  }
  buf.write_char(']')
}

///|
fn write_matrix_json(buf : StringBuilder, mat : Tensor) -> Unit {
  if mat.shape.length() != 2 {
    write_double_array_json(buf, mat.data)
    return
  }
  let rows = mat.shape[0]
  let cols = mat.shape[1]
  buf.write_char('[')
  for r = 0; r < rows; r = r + 1 {
    if r > 0 {
      buf.write_string(", ")
    }
    buf.write_char('[')
    for c = 0; c < cols; c = c + 1 {
      if c > 0 {
        buf.write_string(", ")
      }
      buf.write_string(format_json_number(mat.data[r * cols + c]))
    }
    buf.write_char(']')
  }
  buf.write_char(']')
}

///|
/// Serializes a `TensorError` into a deterministic versioned JSON error object.
pub fn error_to_json(err : TensorError) -> String {
  let buf = StringBuilder()
  buf.write_string("{\n")
  buf.write_string("  \"schema\": \"" + json_schema_version + "\",\n")
  buf.write_string("  \"ok\": false,\n")
  buf.write_string("  \"error_code\": \"" + json_escape(err.code()) + "\",\n")
  buf.write_string("  \"error\": \"" + json_escape(err.message()) + "\"\n")
  buf.write_string("}\n")
  buf.to_string()
}

///|
/// Serializes an `AuditCertificate` into deterministic JSON.
pub fn audit_to_json(cert : AuditCertificate) -> String {
  let buf = StringBuilder()
  buf.write_string("{\n")
  buf.write_string("  \"schema\": \"" + json_schema_version + "\",\n")
  buf.write_string("  \"method\": \"" + json_escape(cert.method_name) + "\",\n")
  buf.write_string(
    "  \"certified\": " +
    (if cert.certified { "true" } else { "false" }) +
    ",\n",
  )
  buf.write_string(
    "  \"reconstructed_rel_error\": " +
    format_json_number(cert.reconstructed_rel_error) +
    ",\n",
  )
  buf.write_string(
    "  \"claimed_rel_error\": " +
    format_json_number(cert.claimed_rel_error) +
    ",\n",
  )
  buf.write_string(
    "  \"error_discrepancy\": " +
    format_json_number(cert.error_discrepancy) +
    ",\n",
  )
  buf.write_string(
    "  \"max_orthogonality_defect\": " +
    format_json_number(cert.max_orthogonality_defect) +
    ",\n",
  )
  buf.write_string(
    "  \"energy_defect\": " + format_json_number(cert.energy_defect) + ",\n",
  )
  buf.write_string(
    "  \"compression_ratio\": " +
    format_json_number(cert.compression_ratio) +
    ",\n",
  )
  buf.write_string(
    "  \"original_norm\": " + format_json_number(cert.original_norm) + ",\n",
  )
  buf.write_string(
    "  \"reconstructed_norm\": " +
    format_json_number(cert.reconstructed_norm) +
    ",\n",
  )
  buf.write_string("  \"checks\": [\n")
  for i = 0; i < cert.checks.length(); i = i + 1 {
    let ck = cert.checks[i]
    buf.write_string("    {\"name\": \"" + json_escape(ck.name) + "\"")
    buf.write_string(
      ", \"passed\": " + (if ck.passed { "true" } else { "false" }),
    )
    buf.write_string(", \"measured\": " + format_json_number(ck.measured))
    buf.write_string(", \"threshold\": " + format_json_number(ck.threshold))
    buf.write_string(", \"detail\": \"" + json_escape(ck.detail) + "\"}")
    if i + 1 < cert.checks.length() {
      buf.write_char(',')
    }
    buf.write_char('\n')
  }
  buf.write_string("  ]\n")
  buf.write_string("}")
  buf.to_string()
}

///|
/// Serializes tensor document summary & mode singular-value spectra to deterministic JSON.
pub fn tensor_info_to_json(
  doc : TensorDocument,
  spectra : Array[ModeSpectrum],
) -> String {
  let buf = StringBuilder()
  buf.write_string("{\n")
  buf.write_string("  \"schema\": \"" + json_schema_version + "\",\n")
  buf.write_string("  \"ok\": true,\n")
  buf.write_string("  \"command\": \"info\",\n")
  buf.write_string("  \"name\": \"" + json_escape(doc.name) + "\",\n")
  buf.write_string("  \"units\": \"" + json_escape(doc.units) + "\",\n")
  buf.write_string("  \"scale\": " + format_json_number(doc.scale) + ",\n")
  buf.write_string("  \"order\": \"" + json_escape(doc.order) + "\",\n")
  buf.write_string(
    "  \"source_format\": \"" + json_escape(doc.source_format) + "\",\n",
  )
  buf.write_string("  \"ndim\": " + doc.tensor.ndim().to_string() + ",\n")
  buf.write_string("  \"size\": " + doc.tensor.size().to_string() + ",\n")
  buf.write_string("  \"shape\": ")
  write_int_array_json(buf, doc.tensor.shape)
  buf.write_string(",\n")
  buf.write_string(
    "  \"frobenius_norm\": " +
    format_json_number(doc.tensor.frobenius_norm()) +
    ",\n",
  )
  buf.write_string(
    "  \"min_value\": " + format_json_number(doc.tensor.min_value()) + ",\n",
  )
  buf.write_string(
    "  \"max_abs\": " + format_json_number(doc.tensor.max_abs()) + ",\n",
  )
  buf.write_string("  \"mode_spectra\": [\n")
  for i = 0; i < spectra.length(); i = i + 1 {
    let sp = spectra[i]
    buf.write_string("    {\"mode\": " + sp.mode.to_string())
    buf.write_string(", \"dim\": " + sp.mode_dim.to_string())
    buf.write_string(", \"numerical_rank\": " + sp.numerical_rank.to_string())
    buf.write_string(", \"singular_values\": ")
    write_double_array_json(buf, sp.singular_values)
    buf.write_string(", \"cumulative_energy\": ")
    write_double_array_json(buf, sp.cumulative_energy)
    buf.write_char('}')
    if i + 1 < spectra.length() {
      buf.write_char(',')
    }
    buf.write_char('\n')
  }
  buf.write_string("  ]\n")
  buf.write_string("}\n")
  buf.to_string()
}

///|
/// Serializes a mode-unfolded matrix to deterministic JSON.
pub fn unfold_to_json(
  doc : TensorDocument,
  mode : Int32,
  unfolded : Tensor,
) -> String {
  let buf = StringBuilder()
  buf.write_string("{\n")
  buf.write_string("  \"schema\": \"" + json_schema_version + "\",\n")
  buf.write_string("  \"ok\": true,\n")
  buf.write_string("  \"command\": \"unfold\",\n")
  buf.write_string("  \"name\": \"" + json_escape(doc.name) + "\",\n")
  buf.write_string("  \"mode\": " + mode.to_string() + ",\n")
  buf.write_string("  \"original_shape\": ")
  write_int_array_json(buf, doc.tensor.shape)
  buf.write_string(",\n")
  buf.write_string("  \"unfolded_shape\": ")
  write_int_array_json(buf, unfolded.shape)
  buf.write_string(",\n")
  buf.write_string(
    "  \"frobenius_norm\": " +
    format_json_number(unfolded.frobenius_norm()) +
    ",\n",
  )
  buf.write_string("  \"matrix\": ")
  write_matrix_json(buf, unfolded)
  buf.write_string("\n}\n")
  buf.to_string()
}

///|
/// Serializes a CP / Non-Negative CP decomposition result and its audit certificate to JSON.
pub fn cp_to_json(
  doc : TensorDocument,
  cp : CpTensor,
  cert : AuditCertificate,
  non_negative : Bool,
) -> String {
  let cmd = if non_negative { "ncp" } else { "cp" }
  let buf = StringBuilder()
  buf.write_string("{\n")
  buf.write_string("  \"schema\": \"" + json_schema_version + "\",\n")
  buf.write_string("  \"ok\": true,\n")
  buf.write_string("  \"command\": \"" + cmd + "\",\n")
  buf.write_string("  \"name\": \"" + json_escape(doc.name) + "\",\n")
  buf.write_string("  \"shape\": ")
  write_int_array_json(buf, cp.shape)
  buf.write_string(",\n")
  buf.write_string("  \"rank\": " + cp.rank.to_string() + ",\n")
  buf.write_string("  \"iterations\": " + cp.iterations.to_string() + ",\n")
  buf.write_string(
    "  \"converged\": " + (if cp.converged { "true" } else { "false" }) + ",\n",
  )
  buf.write_string(
    "  \"final_error\": " + format_json_number(cp.final_error) + ",\n",
  )
  buf.write_string("  \"param_count\": " + cp.param_count().to_string() + ",\n")
  buf.write_string(
    "  \"compression_ratio\": " +
    format_json_number(cp_compression_ratio(cp)) +
    ",\n",
  )
  buf.write_string("  \"weights\": ")
  write_double_array_json(buf, cp.weights)
  buf.write_string(",\n")
  buf.write_string("  \"factors\": [\n")
  for m = 0; m < cp.factors.length(); m = m + 1 {
    buf.write_string("    ")
    write_matrix_json(buf, cp.factors[m])
    if m + 1 < cp.factors.length() {
      buf.write_char(',')
    }
    buf.write_char('\n')
  }
  buf.write_string("  ],\n")
  buf.write_string("  \"audit\": " + audit_to_json(cert) + "\n")
  buf.write_string("}\n")
  buf.to_string()
}

///|
/// Serializes a Tucker (HOSVD / HOOI) decomposition result and its audit certificate to JSON.
pub fn tucker_to_json(
  doc : TensorDocument,
  tucker : TuckerTensor,
  cert : AuditCertificate,
  used_hooi : Bool,
) -> String {
  let buf = StringBuilder()
  buf.write_string("{\n")
  buf.write_string("  \"schema\": \"" + json_schema_version + "\",\n")
  buf.write_string("  \"ok\": true,\n")
  buf.write_string("  \"command\": \"tucker\",\n")
  buf.write_string(
    "  \"algorithm\": \"" + (if used_hooi { "hooi" } else { "hosvd" }) + "\",\n",
  )
  buf.write_string("  \"name\": \"" + json_escape(doc.name) + "\",\n")
  buf.write_string("  \"shape\": ")
  write_int_array_json(buf, tucker.original_shape)
  buf.write_string(",\n")
  buf.write_string("  \"ranks\": ")
  write_int_array_json(buf, tucker.ranks)
  buf.write_string(",\n")
  buf.write_string("  \"iterations\": " + tucker.iterations.to_string() + ",\n")
  buf.write_string(
    "  \"converged\": " +
    (if tucker.converged { "true" } else { "false" }) +
    ",\n",
  )
  buf.write_string(
    "  \"final_error\": " + format_json_number(tucker.final_error) + ",\n",
  )
  buf.write_string(
    "  \"core_norm\": " +
    format_json_number(tucker.core.frobenius_norm()) +
    ",\n",
  )
  buf.write_string(
    "  \"param_count\": " + tucker.param_count().to_string() + ",\n",
  )
  buf.write_string(
    "  \"compression_ratio\": " +
    format_json_number(tucker_compression_ratio(tucker)) +
    ",\n",
  )
  buf.write_string("  \"core_data\": ")
  write_double_array_json(buf, tucker.core.data)
  buf.write_string(",\n")
  buf.write_string("  \"factors\": [\n")
  for m = 0; m < tucker.factors.length(); m = m + 1 {
    buf.write_string("    ")
    write_matrix_json(buf, tucker.factors[m])
    if m + 1 < tucker.factors.length() {
      buf.write_char(',')
    }
    buf.write_char('\n')
  }
  buf.write_string("  ],\n")
  buf.write_string("  \"audit\": " + audit_to_json(cert) + "\n")
  buf.write_string("}\n")
  buf.to_string()
}

///|
/// Serializes a Non-Negative Tucker decomposition result and its audit certificate to JSON.
pub fn ntucker_to_json(
  doc : TensorDocument,
  tucker : TuckerTensor,
  cert : AuditCertificate,
) -> String {
  let tnorm = match tucker_norm(tucker) {
    Ok(v) => v
    Err(_) => 0.0
  }
  let buf = StringBuilder()
  buf.write_string("{\n")
  buf.write_string("  \"schema\": \"" + json_schema_version + "\",\n")
  buf.write_string("  \"ok\": true,\n")
  buf.write_string("  \"command\": \"ntucker\",\n")
  buf.write_string("  \"algorithm\": \"non_negative_hals_fista\",\n")
  buf.write_string("  \"name\": \"" + json_escape(doc.name) + "\",\n")
  buf.write_string("  \"shape\": ")
  write_int_array_json(buf, tucker.original_shape)
  buf.write_string(",\n")
  buf.write_string("  \"ranks\": ")
  write_int_array_json(buf, tucker.ranks)
  buf.write_string(",\n")
  buf.write_string("  \"iterations\": " + tucker.iterations.to_string() + ",\n")
  buf.write_string(
    "  \"converged\": " +
    (if tucker.converged { "true" } else { "false" }) +
    ",\n",
  )
  buf.write_string(
    "  \"final_error\": " + format_json_number(tucker.final_error) + ",\n",
  )
  buf.write_string("  \"tucker_norm\": " + format_json_number(tnorm) + ",\n")
  buf.write_string(
    "  \"param_count\": " + tucker.param_count().to_string() + ",\n",
  )
  buf.write_string(
    "  \"compression_ratio\": " +
    format_json_number(tucker_compression_ratio(tucker)) +
    ",\n",
  )
  buf.write_string("  \"core_data\": ")
  write_double_array_json(buf, tucker.core.data)
  buf.write_string(",\n")
  buf.write_string("  \"factors\": [\n")
  for m = 0; m < tucker.factors.length(); m = m + 1 {
    buf.write_string("    ")
    write_matrix_json(buf, tucker.factors[m])
    if m + 1 < tucker.factors.length() {
      buf.write_char(',')
    }
    buf.write_char('\n')
  }
  buf.write_string("  ],\n")
  buf.write_string("  \"audit\": " + audit_to_json(cert) + "\n")
  buf.write_string("}\n")
  buf.to_string()
}

///|
/// Serializes a Masked CP-ALS Tensor Completion (`complete`) result and its audit certificate to JSON.
pub fn cp_masked_to_json(
  doc : TensorDocument,
  cp : CpTensor,
  completed : Tensor,
  observed_count : Int32,
  cert : AuditCertificate,
) -> String {
  let cnorm = match cp_norm(cp) {
    Ok(v) => v
    Err(_) => 0.0
  }
  let buf = StringBuilder()
  buf.write_string("{\n")
  buf.write_string("  \"schema\": \"" + json_schema_version + "\",\n")
  buf.write_string("  \"ok\": true,\n")
  buf.write_string("  \"command\": \"complete\",\n")
  buf.write_string("  \"name\": \"" + json_escape(doc.name) + "\",\n")
  buf.write_string("  \"shape\": ")
  write_int_array_json(buf, cp.shape)
  buf.write_string(",\n")
  buf.write_string("  \"rank\": " + cp.rank.to_string() + ",\n")
  buf.write_string(
    "  \"observed_count\": " + observed_count.to_string() + ",\n",
  )
  buf.write_string(
    "  \"total_count\": " + completed.data.length().to_string() + ",\n",
  )
  buf.write_string("  \"iterations\": " + cp.iterations.to_string() + ",\n")
  buf.write_string(
    "  \"converged\": " + (if cp.converged { "true" } else { "false" }) + ",\n",
  )
  buf.write_string(
    "  \"observed_rel_error\": " + format_json_number(cp.final_error) + ",\n",
  )
  buf.write_string("  \"cp_norm\": " + format_json_number(cnorm) + ",\n")
  buf.write_string("  \"completed_data\": ")
  write_double_array_json(buf, completed.data)
  buf.write_string(",\n")
  buf.write_string("  \"audit\": " + audit_to_json(cert) + "\n")
  buf.write_string("}\n")
  buf.to_string()
}

///|
/// Serializes a Tensor-Train (`tt` or `tt-round`) decomposition result and its audit certificate to JSON.
pub fn tt_to_json(
  doc : TensorDocument,
  tt : TtTensor,
  cert : AuditCertificate,
  command_name : String,
) -> String {
  let core_n = match tt_norm(tt) {
    Ok(v) => v
    Err(_) => 0.0
  }
  let buf = StringBuilder()
  buf.write_string("{\n")
  buf.write_string("  \"schema\": \"" + json_schema_version + "\",\n")
  buf.write_string("  \"ok\": true,\n")
  buf.write_string("  \"command\": \"" + json_escape(command_name) + "\",\n")
  buf.write_string("  \"name\": \"" + json_escape(doc.name) + "\",\n")
  buf.write_string("  \"shape\": ")
  write_int_array_json(buf, tt.shape)
  buf.write_string(",\n")
  buf.write_string("  \"ranks\": ")
  write_int_array_json(buf, tt.ranks)
  buf.write_string(",\n")
  buf.write_string(
    "  \"final_error\": " + format_json_number(tt.final_error) + ",\n",
  )
  buf.write_string("  \"tt_norm\": " + format_json_number(core_n) + ",\n")
  buf.write_string("  \"param_count\": " + tt.param_count().to_string() + ",\n")
  buf.write_string(
    "  \"compression_ratio\": " +
    format_json_number(tt_compression_ratio(tt)) +
    ",\n",
  )
  buf.write_string("  \"core_shapes\": [\n")
  for k = 0; k < tt.cores.length(); k = k + 1 {
    buf.write_string("    ")
    write_int_array_json(buf, tt.cores[k].shape)
    if k + 1 < tt.cores.length() {
      buf.write_char(',')
    }
    buf.write_char('\n')
  }
  buf.write_string("  ],\n")
  buf.write_string("  \"audit\": " + audit_to_json(cert) + "\n")
  buf.write_string("}\n")
  buf.to_string()
}

///|
/// Serializes a physical tensor comparison (`diff`) report to deterministic JSON.
pub fn diff_to_json(
  doc_a : TensorDocument,
  doc_b : TensorDocument,
  max_abs_diff : Double,
  rel_frob_diff : Double,
  tol : Double,
  passed : Bool,
) -> String {
  let buf = StringBuilder()
  buf.write_string("{\n")
  buf.write_string("  \"schema\": \"" + json_schema_version + "\",\n")
  buf.write_string("  \"ok\": true,\n")
  buf.write_string("  \"command\": \"diff\",\n")
  buf.write_string(
    "  \"passed\": " + (if passed { "true" } else { "false" }) + ",\n",
  )
  buf.write_string("  \"name_a\": \"" + json_escape(doc_a.name) + "\",\n")
  buf.write_string("  \"name_b\": \"" + json_escape(doc_b.name) + "\",\n")
  buf.write_string("  \"units_a\": \"" + json_escape(doc_a.units) + "\",\n")
  buf.write_string("  \"units_b\": \"" + json_escape(doc_b.units) + "\",\n")
  buf.write_string("  \"shape\": ")
  write_int_array_json(buf, doc_a.tensor.shape)
  buf.write_string(",\n")
  buf.write_string("  \"tol\": " + format_json_number(tol) + ",\n")
  buf.write_string(
    "  \"max_abs_diff\": " + format_json_number(max_abs_diff) + ",\n",
  )
  buf.write_string(
    "  \"relative_frobenius_diff\": " + format_json_number(rel_frob_diff) + "\n",
  )
  buf.write_string("}\n")
  buf.to_string()
}

///|
fn html_escape(s : String) -> String {
  let buf = StringBuilder()
  for ch in s {
    match ch {
      '&' => buf.write_string("&amp;")
      '<' => buf.write_string("&lt;")
      '>' => buf.write_string("&gt;")
      '"' => buf.write_string("&quot;")
      '\'' => buf.write_string("&#39;")
      other => buf.write_char(other)
    }
  }
  buf.to_string()
}

///|
/// Renders a self-contained zero-dependency offline HTML5 audit dashboard embedding
/// the decomposition SVG, mode singular-value spectra table, and per-method audit checks.
pub fn render_audit_html(
  doc : TensorDocument,
  spectra : Array[ModeSpectrum],
  cp : CpTensor,
  cp_audit : AuditCertificate,
  tucker : TuckerTensor,
  tucker_audit : AuditCertificate,
  tt : TtTensor,
  tt_audit : AuditCertificate,
) -> String {
  let svg_markup = render_decomposition_svg(
    doc, spectra, cp, cp_audit, tucker, tucker_audit, tt, tt_audit,
  )
  let all_ok = cp_audit.certified &&
    tucker_audit.certified &&
    tt_audit.certified
  let status_text = if all_ok { "ALL CERTIFIED" } else { "AUDIT ALERT" }
  let status_cls = if all_ok { "badge-pass" } else { "badge-fail" }
  let buf = StringBuilder()
  buf.write_string("<!DOCTYPE html>\n")
  buf.write_string("<html lang=\"en\">\n<head>\n")
  buf.write_string("<meta charset=\"utf-8\">\n")
  buf.write_string(
    "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n",
  )
  buf.write_string(
    "<title>moonbit-tensorly Audit Dashboard — " +
    html_escape(doc.name) +
    "</title>\n",
  )
  buf.write_string("<style>\n")
  buf.write_string(
    "body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:24px;line-height:1.5}\n",
  )
  buf.write_string(".wrap{max-width:1120px;margin:0 auto}\n")
  buf.write_string(
    "header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #334155;padding-bottom:14px;margin-bottom:20px}\n",
  )
  buf.write_string("h1{margin:0;font-size:22px;color:#f8fafc}\n")
  buf.write_string("h2{font-size:16px;color:#93c5fd;margin:22px 0 10px}\n")
  buf.write_string(".sub{color:#94a3b8;font-size:13px}\n")
  buf.write_string(
    ".badge-pass{background:#065f46;color:#d1fae5;padding:4px 12px;border-radius:999px;font-weight:700;font-size:12px}\n",
  )
  buf.write_string(
    ".badge-fail{background:#991b1b;color:#fee2e2;padding:4px 12px;border-radius:999px;font-weight:700;font-size:12px}\n",
  )
  buf.write_string(
    ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-bottom:20px}\n",
  )
  buf.write_string(
    ".card{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:14px}\n",
  )
  buf.write_string(".kpi-label{font-size:12px;color:#94a3b8}\n")
  buf.write_string(
    ".kpi-val{font-size:20px;font-weight:700;color:#f8fafc;margin-top:4px}\n",
  )
  buf.write_string(
    ".svg-box{background:#0b1220;border:1px solid #334155;border-radius:10px;padding:10px;overflow-x:auto}\n",
  )
  buf.write_string(
    "table{width:100%;border-collapse:collapse;margin-top:8px;font-size:13px}\n",
  )
  buf.write_string(
    "th,td{border:1px solid #334155;padding:8px 10px;text-align:left}\n",
  )
  buf.write_string("th{background:#1e293b;color:#cbd5e1}\n")
  buf.write_string(
    ".ok{color:#34d399;font-weight:600}.bad{color:#f87171;font-weight:600}\n",
  )
  buf.write_string(
    "footer{margin-top:24px;font-size:12px;color:#64748b;border-top:1px solid #1e293b;padding-top:12px}\n",
  )
  buf.write_string("</style>\n</head>\n<body>\n<div class=\"wrap\">\n")
  buf.write_string("<header><div><h1>moonbit-tensorly Decomposition Audit</h1>")
  buf.write_string(
    "<div class=\"sub\">Tensor: " +
    html_escape(doc.name) +
    " | Shape: " +
    format_shape(doc.tensor.shape) +
    " | Units: " +
    html_escape(doc.units) +
    " | Order: " +
    html_escape(doc.order) +
    "</div></div>",
  )
  buf.write_string(
    "<span class=\"" + status_cls + "\">" + status_text + "</span></header>\n",
  )
  // KPI cards
  buf.write_string("<div class=\"grid\">\n")
  buf.write_string(
    "<div class=\"card\"><div class=\"kpi-label\">Original Frobenius Norm</div><div class=\"kpi-val\">" +
    format_fixed(doc.tensor.frobenius_norm(), 6) +
    "</div></div>\n",
  )
  buf.write_string(
    "<div class=\"card\"><div class=\"kpi-label\">CP-ALS (R=" +
    cp.rank.to_string() +
    ") Rel. Error</div><div class=\"kpi-val\">" +
    format_sci(cp_audit.reconstructed_rel_error, 3) +
    "</div></div>\n",
  )
  buf.write_string(
    "<div class=\"card\"><div class=\"kpi-label\">Tucker HOOI " +
    format_shape(tucker.ranks) +
    " Rel. Error</div><div class=\"kpi-val\">" +
    format_sci(tucker_audit.reconstructed_rel_error, 3) +
    "</div></div>\n",
  )
  buf.write_string(
    "<div class=\"card\"><div class=\"kpi-label\">TT-SVD " +
    format_shape(tt.ranks) +
    " Rel. Error</div><div class=\"kpi-val\">" +
    format_sci(tt_audit.reconstructed_rel_error, 3) +
    "</div></div>\n",
  )
  buf.write_string("</div>\n")
  // Embedded SVG
  buf.write_string(
    "<h2>1. Mode Spectra, CP Convergence &amp; Compression Overview</h2>\n",
  )
  buf.write_string("<div class=\"svg-box\">\n" + svg_markup + "\n</div>\n")
  // Mode spectra table
  buf.write_string("<h2>2. Mode Singular-Value Spectra</h2>\n")
  buf.write_string(
    "<table><thead><tr><th>Mode</th><th>Dim</th><th>Numerical Rank</th><th>Leading Singular Values</th></tr></thead><tbody>\n",
  )
  for m = 0; m < spectra.length(); m = m + 1 {
    let sp = spectra[m]
    buf.write_string("<tr><td>" + sp.mode.to_string() + "</td>")
    buf.write_string("<td>" + sp.mode_dim.to_string() + "</td>")
    buf.write_string("<td>" + sp.numerical_rank.to_string() + "</td><td>")
    let show_n = if sp.singular_values.length() < 6 {
      sp.singular_values.length()
    } else {
      6
    }
    for k = 0; k < show_n; k = k + 1 {
      if k > 0 {
        buf.write_string(", ")
      }
      buf.write_string(format_sci(sp.singular_values[k], 3))
    }
    buf.write_string("</td></tr>\n")
  }
  buf.write_string("</tbody></table>\n")
  // Audit checks table
  buf.write_string("<h2>3. Independent Fail-Closed Audit Certificates</h2>\n")
  buf.write_string(
    "<table><thead><tr><th>Method</th><th>Check</th><th>Status</th><th>Measured</th><th>Threshold</th><th>Detail</th></tr></thead><tbody>\n",
  )
  let certs : Array[AuditCertificate] = [cp_audit, tucker_audit, tt_audit]
  for c_idx = 0; c_idx < certs.length(); c_idx = c_idx + 1 {
    let cert = certs[c_idx]
    for j = 0; j < cert.checks.length(); j = j + 1 {
      let ck = cert.checks[j]
      let st = if ck.passed {
        "<span class=\"ok\">PASS</span>"
      } else {
        "<span class=\"bad\">FAIL</span>"
      }
      buf.write_string(
        "<tr><td>" +
        html_escape(cert.method_name) +
        "</td><td>" +
        html_escape(ck.name) +
        "</td><td>" +
        st +
        "</td><td>" +
        format_sci(ck.measured, 3) +
        "</td><td>" +
        format_sci(ck.threshold, 3) +
        "</td><td>" +
        html_escape(ck.detail) +
        "</td></tr>\n",
      )
    }
  }
  buf.write_string("</tbody></table>\n")
  buf.write_string(
    "<footer>Generated offline by lixiaolongmao/tensorly@0.2.1 (schema: " +
    json_schema_version +
    ", zero external assets).</footer>\n",
  )
  buf.write_string("</div>\n</body>\n</html>\n")
  buf.to_string()
}

///|
/// Builds a deterministic synthetic 3-way fluorescence EEM chemometrics tensor (`6 x 5 x 4`,
/// rank-3 non-negative fluorophore mixture in Volts) for runnable CLI demos and smoke tests.
pub fn demo_fluorescence_document() -> Result[TensorDocument, TensorError] {
  // 3 pure non-negative fluorophore spectra across 6 samples x 5 emissions x 4 excitations
  let a0 : Array[Double] = [
    1.2, 0.3, 0.1, 0.4, 1.5, 0.2, 0.2, 0.5, 1.4, 1.0, 0.9, 0.3, 0.3, 0.8, 1.1, 0.8,
    0.4, 0.9,
  ]
  let a1 : Array[Double] = [
    0.9, 0.1, 0.05, 0.7, 0.4, 0.1, 0.2, 0.95, 0.3, 0.1, 0.6, 0.85, 0.05, 0.2, 0.95,
  ]
  let a2 : Array[Double] = [
    0.95, 0.2, 0.1, 0.6, 0.85, 0.25, 0.15, 0.7, 0.8, 0.05, 0.2, 0.95,
  ]
  let w : Array[Double] = [2.5, 1.8, 1.3]
  match Tensor::matrix(6, 3, a0) {
    Err(e) => Err(e)
    Ok(f0) =>
      match Tensor::matrix(5, 3, a1) {
        Err(e) => Err(e)
        Ok(f1) =>
          match Tensor::matrix(4, 3, a2) {
            Err(e) => Err(e)
            Ok(f2) =>
              match CpTensor::from_parts(w, [f0, f1, f2], 0.0) {
                Err(e) => Err(e)
                Ok(cp) =>
                  match cp_to_tensor(cp) {
                    Err(e) => Err(e)
                    Ok(t) =>
                      TensorDocument::new(
                        "demo_fluorescence_eem", "V", 1.0, "C", t,
                      )
                  }
              }
          }
      }
  }
}
