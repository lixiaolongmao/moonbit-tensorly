///|
/// Parsed tensor document carrying provenance metadata, normalized physical scale,
/// original storage order (`C` or `F`), and the canonical C-order physical `Tensor`.
struct TensorDocument {
  name : String
  units : String
  scale : Double
  order : String
  source_format : String
  tensor : Tensor
}

///|
pub fn TensorDocument::new(
  name : String,
  units : String,
  scale : Double,
  order : String,
  tensor : Tensor,
) -> Result[TensorDocument, TensorError] {
  if !is_finite(scale) || scale <= 0.0 {
    return Err(
      InvalidParameter("TensorDocument scale must be finite and positive"),
    )
  }
  if order != "C" && order != "F" {
    return Err(InvalidParameter("TensorDocument order must be 'C' or 'F'"))
  }
  Ok({
    name,
    units,
    scale,
    order,
    source_format: "memory",
    tensor: tensor.copy(),
  })
}

///|
pub fn TensorDocument::name(self : TensorDocument) -> String {
  self.name
}

///|
pub fn TensorDocument::units(self : TensorDocument) -> String {
  self.units
}

///|
pub fn TensorDocument::scale(self : TensorDocument) -> Double {
  self.scale
}

///|
pub fn TensorDocument::order(self : TensorDocument) -> String {
  self.order
}

///|
pub fn TensorDocument::source_format(self : TensorDocument) -> String {
  self.source_format
}

///|
pub fn TensorDocument::tensor(self : TensorDocument) -> Tensor {
  self.tensor.copy()
}

///|
fn is_ws(ch : Char) -> Bool {
  ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r'
}

///|
fn trim_ascii(s : String) -> String {
  let chars = s.to_array()
  let mut start = 0
  let mut end = chars.length()
  while start < end && is_ws(chars[start]) {
    start = start + 1
  }
  while end > start && is_ws(chars[end - 1]) {
    end = end - 1
  }
  let buf = StringBuilder()
  for i = start; i < end; i = i + 1 {
    buf.write_char(chars[i])
  }
  buf.to_string()
}

///|
fn to_upper_ascii(s : String) -> String {
  let buf = StringBuilder()
  for ch in s {
    let cp = ch.to_int()
    if cp >= 97 && cp <= 122 {
      match (cp - 32).to_char() {
        Some(up) => buf.write_char(up)
        None => buf.write_char(ch)
      }
    } else {
      buf.write_char(ch)
    }
  }
  buf.to_string()
}

///|
fn split_lines(text : String) -> Array[String] {
  let lines : Array[String] = []
  let buf = StringBuilder()
  let chars = text.to_array()
  let n = chars.length()
  let mut i = 0
  while i < n {
    let ch = chars[i]
    if ch == '\r' {
      lines.push(buf.to_string())
      buf.reset()
      if i + 1 < n && chars[i + 1] == '\n' {
        i = i + 2
      } else {
        i = i + 1
      }
    } else if ch == '\n' {
      lines.push(buf.to_string())
      buf.reset()
      i = i + 1
    } else {
      buf.write_char(ch)
      i = i + 1
    }
  }
  lines.push(buf.to_string())
  lines
}

///|
/// Splits a line on commas, spaces, tabs, or semicolons into non-empty tokens.
fn split_numeric_tokens(line : String) -> Array[String] {
  let tokens : Array[String] = []
  let buf = StringBuilder()
  for ch in line {
    if ch == ',' || ch == ' ' || ch == '\t' || ch == ';' {
      let tok = buf.to_string()
      if tok.length() > 0 {
        tokens.push(tok)
        buf.reset()
      }
    } else {
      buf.write_char(ch)
    }
  }
  let last = buf.to_string()
  if last.length() > 0 {
    tokens.push(last)
  }
  tokens
}

///|
/// Strict non-negative / signed integer parser (no silent coercion).
fn parse_strict_int(tok : String, line : Int32) -> Result[Int32, TensorError] {
  let chars = tok.to_array()
  let n = chars.length()
  if n == 0 {
    return Err(ParseError(line, "Empty integer token"))
  }
  let mut i = 0
  let mut neg = false
  if chars[0] == '-' {
    neg = true
    i = 1
  } else if chars[0] == '+' {
    i = 1
  }
  if i >= n {
    return Err(ParseError(line, "Invalid integer token '" + tok + "'"))
  }
  let mut acc : Int64 = 0L
  while i < n {
    let cp = chars[i].to_int()
    if cp < 48 || cp > 57 {
      return Err(ParseError(line, "Invalid integer token '" + tok + "'"))
    }
    acc = acc * 10L + (cp - 48).to_int64()
    if acc > 2147483647L {
      return Err(ParseError(line, "Integer overflow in token '" + tok + "'"))
    }
    i = i + 1
  }
  let signed = if neg { -acc } else { acc }
  Ok(signed.to_int())
}

///|
/// Computes `10.0^exp` for non-negative integer `exp` via exact IEEE-754 binary
/// exponentiation (zero `@math.pow` cross-platform libm drift).
fn pow10_pos_ieee(exp : Int32) -> Double {
  let mut result = 1.0
  let mut base = 10.0
  let mut e = exp
  while e > 0 {
    if (e & 1) == 1 {
      result = result * base
    }
    e = e >> 1
    if e > 0 {
      base = base * base
    }
  }
  result
}

///|
/// Scales a non-negative `Double` mantissa by `10^exp10` safely without premature
/// overflow or underflow (splits extreme negative exponents across two divisions).
fn scale_by_pow10(mantissa : Double, exp10 : Int32) -> Double {
  if mantissa == 0.0 || exp10 == 0 {
    return mantissa
  }
  if exp10 > 308 {
    return mantissa * pow10_pos_ieee(308) * 1.0e10
  }
  if exp10 > 0 {
    return mantissa * pow10_pos_ieee(exp10)
  }
  let neg_e = -exp10
  if neg_e <= 308 {
    mantissa / pow10_pos_ieee(neg_e)
  } else if neg_e <= 340 {
    // Handle subnormal range without overflowing denominator 10^neg_e
    let part1 = mantissa / pow10_pos_ieee(300)
    part1 / pow10_pos_ieee(neg_e - 300)
  } else {
    0.0
  }
}

///|
/// Strict IEEE-754 decimal float parser.
/// - When `strict_json` is `false` (`.tns` mode): allows leading `+`, `.5`, `1.`,
///   and Fortran `D`/`d` exponents.
/// - When `strict_json` is `true` (RFC 8259 JSON mode): rejects leading `+`,
///   leading zeros (`01`), bare `.5`/`1.`, and Fortran `D`/`d` exponents.
/// Uses exact integer mantissa accumulation + IEEE-754 binary exponentiation (no `@math.pow`).
fn parse_strict_double_ex(
  tok : String,
  line : Int32,
  strict_json : Bool,
) -> Result[Double, TensorError] {
  let chars = tok.to_array()
  let n = chars.length()
  if n == 0 {
    return Err(ParseError(line, "Empty numeric token"))
  }
  let mut i = 0
  let mut neg = false
  if chars[0] == '-' {
    neg = true
    i = 1
  } else if chars[0] == '+' {
    if strict_json {
      return Err(
        ParseError(
          line,
          "Leading '+' is not permitted in JSON number '" + tok + "'",
        ),
      )
    }
    i = 1
  }
  let int_start = i
  let mut sig_acc : Int64 = 0L
  let mut sig_digits = 0
  let mut extra_int_exp = 0
  let mut int_digits = 0
  while i < n {
    let cp = chars[i].to_int()
    if cp >= 48 && cp <= 57 {
      int_digits = int_digits + 1
      let d = cp - 48
      if sig_digits == 0 && d == 0 {
        // Leading zero; still counted in int_digits
        ()
      } else if sig_digits < 18 {
        sig_acc = sig_acc * 10L + d.to_int64()
        sig_digits = sig_digits + 1
      } else {
        extra_int_exp = extra_int_exp + 1
      }
      i = i + 1
    } else {
      break
    }
  }
  if strict_json {
    if int_digits == 0 {
      return Err(
        ParseError(
          line,
          "JSON number requires leading integer digit in '" + tok + "'",
        ),
      )
    }
    if int_digits > 1 && chars[int_start] == '0' {
      return Err(
        ParseError(
          line,
          "Leading zeros are not permitted in JSON number '" + tok + "'",
        ),
      )
    }
  }
  let mut frac_digits = 0
  let mut frac_scale_exp = 0
  if i < n && chars[i] == '.' {
    i = i + 1
    while i < n {
      let cp = chars[i].to_int()
      if cp >= 48 && cp <= 57 {
        frac_digits = frac_digits + 1
        let d = cp - 48
        if sig_digits == 0 && d == 0 {
          frac_scale_exp = frac_scale_exp - 1
        } else if sig_digits < 18 {
          sig_acc = sig_acc * 10L + d.to_int64()
          sig_digits = sig_digits + 1
          frac_scale_exp = frac_scale_exp - 1
        }
        i = i + 1
      } else {
        break
      }
    }
    if strict_json && frac_digits == 0 {
      return Err(
        ParseError(
          line,
          "JSON number requires digits after decimal point in '" + tok + "'",
        ),
      )
    }
  }
  if int_digits == 0 && frac_digits == 0 {
    return Err(ParseError(line, "Invalid numeric literal '" + tok + "'"))
  }
  let mut exp_val = 0
  let is_exp_char = if i < n {
    let ch = chars[i]
    if strict_json {
      ch == 'e' || ch == 'E'
    } else {
      ch == 'e' || ch == 'E' || ch == 'd' || ch == 'D'
    }
  } else {
    false
  }
  if is_exp_char {
    i = i + 1
    let mut exp_neg = false
    if i < n && chars[i] == '-' {
      exp_neg = true
      i = i + 1
    } else if i < n && chars[i] == '+' {
      i = i + 1
    }
    let mut has_exp_digits = false
    let mut e_acc = 0
    while i < n {
      let cp = chars[i].to_int()
      if cp >= 48 && cp <= 57 {
        has_exp_digits = true
        if e_acc < 10000 {
          e_acc = e_acc * 10 + (cp - 48)
        }
        i = i + 1
      } else {
        break
      }
    }
    if !has_exp_digits {
      return Err(
        ParseError(line, "Missing exponent digits in literal '" + tok + "'"),
      )
    }
    exp_val = if exp_neg { -e_acc } else { e_acc }
  }
  if i != n {
    return Err(
      ParseError(
        line,
        "Unexpected trailing characters in numeric literal '" + tok + "'",
      ),
    )
  }
  let total_exp = exp_val + extra_int_exp + frac_scale_exp
  let mantissa = sig_acc.to_double()
  let scaled = scale_by_pow10(mantissa, total_exp)
  let val = if neg { -scaled } else { scaled }
  if !is_finite(val) {
    return Err(
      ParseError(
        line,
        "Numeric literal overflows finite IEEE-754: '" + tok + "'",
      ),
    )
  }
  Ok(val)
}

///|
fn parse_strict_double(
  tok : String,
  line : Int32,
) -> Result[Double, TensorError] {
  parse_strict_double_ex(tok, line, false)
}

///|
/// Maps recognized scaled physical unit tags to their canonical SI base unit label
/// when writing normalized `# SCALE: 1.0` round-trip documents.
fn canonical_base_unit(unit_tag : String) -> String {
  match unit_tag {
    "V"
    | "volt"
    | "volts"
    | "mV"
    | "millivolt"
    | "millivolts"
    | "uV"
    | "microvolt"
    | "microvolts"
    | "kV"
    | "kilovolt"
    | "kilovolts" => "V"
    "m"
    | "meter"
    | "meters"
    | "METER"
    | "cm"
    | "centimeter"
    | "CM"
    | "mm"
    | "millimeter"
    | "MM"
    | "um"
    | "micrometer"
    | "km"
    | "kilometer"
    | "in"
    | "inch"
    | "IN" => "m"
    "Pa" | "kPa" | "MPa" => "Pa"
    other => other
  }
}

///|
/// Maps recognized physical unit tags to their canonical SI base multiplier.
/// Returns `None` for unrecognized units so callers fail closed unless an explicit `# SCALE:` is supplied.
fn canonical_unit_scale(unit_tag : String) -> Double? {
  match unit_tag {
    "1" | "none" | "dimensionless" | "unitless" | "normalized" | "au" | "AU" =>
      Some(1.0)
    "V" | "volt" | "volts" => Some(1.0)
    "mV" | "millivolt" | "millivolts" => Some(1.0e-3)
    "uV" | "microvolt" | "microvolts" => Some(1.0e-6)
    "kV" | "kilovolt" | "kilovolts" => Some(1.0e3)
    "m" | "meter" | "meters" | "METER" => Some(1.0)
    "cm" | "centimeter" | "CM" => Some(1.0e-2)
    "mm" | "millimeter" | "MM" => Some(1.0e-3)
    "um" | "micrometer" => Some(1.0e-6)
    "km" | "kilometer" => Some(1.0e3)
    "in" | "inch" | "IN" => Some(0.0254)
    "Pa" => Some(1.0)
    "kPa" => Some(1.0e3)
    "MPa" => Some(1.0e6)
    _ => None
  }
}

///|
/// Reorders flat Fortran column-major (`ORDER: F`) data into canonical C-order (`ORDER: C`).
fn reorder_fortran_to_c(
  shape : Array[Int32],
  f_data : Array[Double],
) -> Result[Array[Double], TensorError] {
  match compute_strides_and_size(shape) {
    Err(e) => Err(e)
    Ok((c_strides, total)) => {
      if f_data.length() != total {
        return Err(
          ShapeMismatch("Fortran-order data length does not match shape"),
        )
      }
      let ndim = shape.length()
      let c_data : Array[Double] = Array::make(total, 0.0)
      let coords : Array[Int32] = Array::make(ndim, 0)
      for f_idx = 0; f_idx < total; f_idx = f_idx + 1 {
        let mut c_idx = 0
        for m = 0; m < ndim; m = m + 1 {
          c_idx = c_idx + coords[m] * c_strides[m]
        }
        c_data[c_idx] = f_data[f_idx]
        // Increment multi-index in Fortran order (axis 0 fastest)
        let mut k = 0
        while k < ndim {
          coords[k] = coords[k] + 1
          if coords[k] < shape[k] {
            break
          }
          coords[k] = 0
          k = k + 1
        }
      }
      Ok(c_data)
    }
  }
}

///|
/// Checks if a `# ...` header line is a `KEY: VALUE` directive (uppercase ASCII identifier before `:`).
fn parse_directive(trimmed_after_hash : String) -> (String, String)? {
  let chars = trimmed_after_hash.to_array()
  let mut colon = -1
  for i = 0; i < chars.length(); i = i + 1 {
    if chars[i] == ':' {
      colon = i
      break
    }
  }
  if colon <= 0 {
    return None
  }
  let key_buf = StringBuilder()
  for i = 0; i < colon; i = i + 1 {
    let ch = chars[i]
    let cp = ch.to_int()
    let valid_key_ch = (cp >= 65 && cp <= 90) ||
      (cp >= 97 && cp <= 122) ||
      (cp >= 48 && cp <= 57) ||
      ch == '_' ||
      ch == '-'
    if !valid_key_ch {
      return None
    }
    key_buf.write_char(ch)
  }
  let val_buf = StringBuilder()
  for i = colon + 1; i < chars.length(); i = i + 1 {
    val_buf.write_char(chars[i])
  }
  Some((to_upper_ascii(key_buf.to_string()), trim_ascii(val_buf.to_string())))
}

///|
/// Parses the structured Tensor Text format (`.tns` / `.csv`) with fail-closed directives:
/// `# SHAPE:`, `# UNITS:`, `# SCALE:`, `# ORDER: C|F`, `# FORMAT: dense|coo`, `# NAME:`, `# VERSION:`.
/// Rejects unknown semantic directives, unrecognized units without explicit scale,
/// shape mismatches, out-of-bounds COO indices, and non-finite literals with 1-based line numbers.
pub fn parse_tensor_text(text : String) -> Result[TensorDocument, TensorError] {
  let lines = split_lines(text)
  let mut name = "unnamed"
  let mut has_name = false
  let mut has_version = false
  let mut units = "dimensionless"
  let mut has_units = false
  let mut explicit_scale = 1.0
  let mut has_explicit_scale = false
  let mut order = "C"
  let mut has_order = false
  let mut data_format = "dense"
  let mut has_format = false
  let mut shape : Array[Int32] = []
  let mut has_shape = false
  let dense_values : Array[Double] = []
  let coo_entries : Array[(Array[Int32], Double, Int32)] = []
  for idx = 0; idx < lines.length(); idx = idx + 1 {
    let line_no = idx + 1
    let trimmed = trim_ascii(lines[idx])
    if trimmed.length() == 0 {
      continue
    }
    let chars = trimmed.to_array()
    if chars[0] == '#' {
      let rest_buf = StringBuilder()
      for j = 1; j < chars.length(); j = j + 1 {
        rest_buf.write_char(chars[j])
      }
      let after_hash = trim_ascii(rest_buf.to_string())
      match parse_directive(after_hash) {
        None => {
          // Allow header magic `# TENSORLY-V1` and plain descriptive comments
          let upper = to_upper_ascii(after_hash)
          if upper.has_prefix("TENSORLY-") && upper != "TENSORLY-V1" {
            return Err(
              ParseError(
                line_no,
                "Unsupported format header '" + after_hash + "'",
              ),
            )
          }
        }
        Some((key, val)) =>
          match key {
            "NAME" => {
              if has_name {
                return Err(ParseError(line_no, "Duplicate NAME directive"))
              }
              if val.length() == 0 {
                return Err(ParseError(line_no, "Empty NAME directive"))
              }
              name = val
              has_name = true
            }
            "VERSION" => {
              if has_version {
                return Err(ParseError(line_no, "Duplicate VERSION directive"))
              }
              if val != "1" &&
                val != "v1" &&
                to_upper_ascii(val) != "TENSORLY-V1" {
                return Err(
                  ParseError(
                    line_no,
                    "Unsupported VERSION '" +
                    val +
                    "' (expected 1 or TENSORLY-V1)",
                  ),
                )
              }
              has_version = true
            }
            "SHAPE" => {
              if has_shape {
                return Err(ParseError(line_no, "Duplicate SHAPE directive"))
              }
              let toks = split_numeric_tokens(val)
              if toks.length() == 0 {
                return Err(ParseError(line_no, "Empty SHAPE directive"))
              }
              let parsed_shape : Array[Int32] = []
              for t = 0; t < toks.length(); t = t + 1 {
                match parse_strict_int(toks[t], line_no) {
                  Err(e) => return Err(e)
                  Ok(dim) => {
                    if dim <= 0 {
                      return Err(
                        ParseError(
                          line_no,
                          "SHAPE dimension must be positive, got " +
                          dim.to_string(),
                        ),
                      )
                    }
                    parsed_shape.push(dim)
                  }
                }
              }
              shape = parsed_shape
              has_shape = true
            }
            "UNITS" | "UNIT" => {
              if has_units {
                return Err(ParseError(line_no, "Duplicate UNITS directive"))
              }
              if val.length() == 0 {
                return Err(ParseError(line_no, "Empty UNITS directive"))
              }
              units = val
              has_units = true
            }
            "SCALE" => {
              if has_explicit_scale {
                return Err(ParseError(line_no, "Duplicate SCALE directive"))
              }
              match parse_strict_double(val, line_no) {
                Err(e) => return Err(e)
                Ok(sc) => {
                  if sc <= 0.0 {
                    return Err(
                      ParseError(line_no, "SCALE must be positive, got " + val),
                    )
                  }
                  explicit_scale = sc
                  has_explicit_scale = true
                }
              }
            }
            "ORDER" => {
              if has_order {
                return Err(ParseError(line_no, "Duplicate ORDER directive"))
              }
              let ord = to_upper_ascii(val)
              if ord != "C" && ord != "F" {
                return Err(
                  ParseError(
                    line_no,
                    "Unsupported ORDER '" + val + "' (expected C or F)",
                  ),
                )
              }
              order = ord
              has_order = true
            }
            "FORMAT" => {
              if has_format {
                return Err(ParseError(line_no, "Duplicate FORMAT directive"))
              }
              let fmt = to_upper_ascii(val)
              if fmt == "DENSE" {
                data_format = "dense"
              } else if fmt == "COO" {
                data_format = "coo"
              } else {
                return Err(
                  ParseError(
                    line_no,
                    "Unsupported FORMAT '" + val + "' (expected dense or coo)",
                  ),
                )
              }
              has_format = true
            }
            other =>
              return Err(
                ParseError(
                  line_no,
                  "Unsupported directive '# " +
                  other +
                  ": " +
                  val +
                  "' (fail-closed)",
                ),
              )
          }
      }
    } else {
      let toks = split_numeric_tokens(trimmed)
      if data_format == "coo" {
        if !has_shape {
          return Err(
            ParseError(line_no, "SHAPE directive must precede COO data entries"),
          )
        }
        let ndim = shape.length()
        if toks.length() != ndim + 1 {
          return Err(
            ParseError(
              line_no,
              "COO row expects " +
              (ndim + 1).to_string() +
              " tokens (indices + value), got " +
              toks.length().to_string(),
            ),
          )
        }
        let coords : Array[Int32] = Array::make(ndim, 0)
        for m = 0; m < ndim; m = m + 1 {
          match parse_strict_int(toks[m], line_no) {
            Err(e) => return Err(e)
            Ok(c) => {
              if c < 0 || c >= shape[m] {
                return Err(
                  ParseError(
                    line_no,
                    "COO index " +
                    c.to_string() +
                    " out of bounds for mode " +
                    m.to_string() +
                    " of size " +
                    shape[m].to_string(),
                  ),
                )
              }
              coords[m] = c
            }
          }
        }
        match parse_strict_double(toks[ndim], line_no) {
          Err(e) => return Err(e)
          Ok(v) => coo_entries.push((coords, v, line_no))
        }
      } else {
        for t = 0; t < toks.length(); t = t + 1 {
          match parse_strict_double(toks[t], line_no) {
            Err(e) => return Err(e)
            Ok(v) => dense_values.push(v)
          }
        }
      }
    }
  }
  if !has_shape {
    return Err(ParseError(1, "Missing required '# SHAPE:' directive"))
  }
  // Resolve effective physical scale fail-closed
  let effective_scale = if has_explicit_scale {
    explicit_scale
  } else if has_units {
    match canonical_unit_scale(units) {
      Some(s) => s
      None =>
        return Err(
          ParseError(
            1,
            "Unrecognized UNITS '" +
            units +
            "' without explicit '# SCALE:' directive",
          ),
        )
    }
  } else {
    1.0
  }
  match compute_strides_and_size(shape) {
    Err(e) => Err(e)
    Ok((strides, total)) =>
      if data_format == "coo" {
        let data : Array[Double] = Array::make(total, 0.0)
        let seen : Array[Bool] = Array::make(total, false)
        for e_idx = 0; e_idx < coo_entries.length(); e_idx = e_idx + 1 {
          let (coords, raw_v, lno) = coo_entries[e_idx]
          let mut flat = 0
          for m = 0; m < shape.length(); m = m + 1 {
            flat = flat + coords[m] * strides[m]
          }
          if seen[flat] {
            return Err(
              ParseError(
                lno,
                "Duplicate COO coordinate entry at flat index " +
                flat.to_string(),
              ),
            )
          }
          seen[flat] = true
          let scaled_v = raw_v * effective_scale
          if !is_finite(scaled_v) {
            return Err(
              ParseError(lno, "Scaled COO entry overflowed finite double"),
            )
          }
          data[flat] = scaled_v
        }
        match Tensor::from_array(shape, data) {
          Err(e) => Err(e)
          Ok(tensor) =>
            Ok({
              name,
              units,
              scale: effective_scale,
              order,
              source_format: "tns-coo",
              tensor,
            })
        }
      } else {
        if dense_values.length() != total {
          return Err(
            ParseError(
              lines.length(),
              "Expected " +
              total.to_string() +
              " dense scalar values for shape " +
              format_shape(shape) +
              ", got " +
              dense_values.length().to_string(),
            ),
          )
        }
        let ordered_res = if order == "F" {
          reorder_fortran_to_c(shape, dense_values)
        } else {
          Ok(dense_values)
        }
        match ordered_res {
          Err(e) => Err(e)
          Ok(c_vals) => {
            let scaled : Array[Double] = Array::make(total, 0.0)
            for i = 0; i < total; i = i + 1 {
              let sv = c_vals[i] * effective_scale
              if !is_finite(sv) {
                return Err(
                  NonFiniteValue("Scaled value overflowed finite double"),
                )
              }
              scaled[i] = sv
            }
            match Tensor::from_array(shape, scaled) {
              Err(e) => Err(e)
              Ok(tensor) =>
                Ok({
                  name,
                  units,
                  scale: effective_scale,
                  order,
                  source_format: "tns-dense",
                  tensor,
                })
            }
          }
        }
      }
  }
}

///|
/// Internal pure-MoonBit strict JSON AST for zero-dependency fail-closed parsing.
priv enum JsonVal {
  JNull
  JBool
  JNum(Double)
  JStr(String)
  JArr(Array[JsonVal])
  JObj(Array[(String, JsonVal)])
}

///|
priv struct JsonCursor {
  chars : Array[Char]
  mut pos : Int32
  mut line : Int32
}

///|
fn JsonCursor::new(text : String) -> JsonCursor {
  { chars: text.to_array(), pos: 0, line: 1, }
}

///|
fn JsonCursor::skip_ws(self : JsonCursor) -> Unit {
  while self.pos < self.chars.length() {
    let ch = self.chars[self.pos]
    if ch == ' ' || ch == '\t' || ch == '\r' {
      self.pos = self.pos + 1
    } else if ch == '\n' {
      self.pos = self.pos + 1
      self.line = self.line + 1
    } else {
      break
    }
  }
}

///|
fn hex_digit_val(ch : Char) -> Int32? {
  let cp = ch.to_int()
  if cp >= 48 && cp <= 57 {
    Some(cp - 48)
  } else if cp >= 65 && cp <= 70 {
    Some(cp - 55)
  } else if cp >= 97 && cp <= 102 {
    Some(cp - 87)
  } else {
    None
  }
}

///|
fn JsonCursor::parse_string(self : JsonCursor) -> Result[String, TensorError] {
  if self.pos >= self.chars.length() || self.chars[self.pos] != '"' {
    return Err(ParseError(self.line, "Expected '\"' to start JSON string"))
  }
  self.pos = self.pos + 1
  let buf = StringBuilder()
  while self.pos < self.chars.length() {
    let ch = self.chars[self.pos]
    self.pos = self.pos + 1
    if ch == '"' {
      return Ok(buf.to_string())
    } else if ch == '\\' {
      if self.pos >= self.chars.length() {
        return Err(ParseError(self.line, "Unterminated escape in JSON string"))
      }
      let esc = self.chars[self.pos]
      self.pos = self.pos + 1
      match esc {
        '"' => buf.write_char('"')
        '\\' => buf.write_char('\\')
        '/' => buf.write_char('/')
        'b' => buf.write_char('\b')
        'f' => buf.write_char('\u000C')
        'n' => buf.write_char('\n')
        'r' => buf.write_char('\r')
        't' => buf.write_char('\t')
        'u' => {
          if self.pos + 3 >= self.chars.length() {
            return Err(ParseError(self.line, "Truncated \\uXXXX escape"))
          }
          let mut cp = 0
          for k = 0; k < 4; k = k + 1 {
            match hex_digit_val(self.chars[self.pos + k]) {
              None =>
                return Err(
                  ParseError(self.line, "Invalid hex digit in \\uXXXX escape"),
                )
              Some(hv) => cp = (cp << 4) | hv
            }
          }
          self.pos = self.pos + 4
          if cp == 0 {
            return Err(
              ParseError(self.line, "NUL escape \\u0000 not permitted"),
            )
          }
          if cp >= 0xD800 && cp <= 0xDBFF {
            // RFC 8259 UTF-16 surrogate pair: must be immediately followed by \uDC00..\uDFFF
            if self.pos + 5 >= self.chars.length() ||
              self.chars[self.pos] != '\\' ||
              self.chars[self.pos + 1] != 'u' {
              return Err(
                ParseError(
                  self.line,
                  "Unpaired UTF-16 high surrogate escape \\uXXXX in JSON string",
                ),
              )
            }
            let mut low = 0
            for k = 0; k < 4; k = k + 1 {
              match hex_digit_val(self.chars[self.pos + 2 + k]) {
                None =>
                  return Err(
                    ParseError(
                      self.line,
                      "Invalid hex digit in low surrogate \\uXXXX escape",
                    ),
                  )
                Some(hv) => low = (low << 4) | hv
              }
            }
            if low < 0xDC00 || low > 0xDFFF {
              return Err(
                ParseError(
                  self.line,
                  "Invalid low surrogate following high surrogate in JSON string",
                ),
              )
            }
            self.pos = self.pos + 6
            let combined = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00)
            match combined.to_char() {
              Some(decoded) => buf.write_char(decoded)
              None =>
                return Err(
                  ParseError(self.line, "Invalid surrogate pair code point"),
                )
            }
          } else if cp >= 0xDC00 && cp <= 0xDFFF {
            return Err(
              ParseError(
                self.line,
                "Unpaired UTF-16 low surrogate escape \\uXXXX in JSON string",
              ),
            )
          } else {
            match cp.to_char() {
              Some(decoded) => buf.write_char(decoded)
              None =>
                return Err(ParseError(self.line, "Invalid Unicode escape"))
            }
          }
        }
        other =>
          return Err(
            ParseError(
              self.line,
              "Invalid JSON escape sequence '\\" + other.to_string() + "'",
            ),
          )
      }
    } else if ch.to_int() < 0x20 {
      return Err(
        ParseError(self.line, "Unescaped control character in JSON string"),
      )
    } else {
      buf.write_char(ch)
    }
  }
  Err(ParseError(self.line, "Unterminated JSON string"))
}

///|
fn JsonCursor::parse_number(self : JsonCursor) -> Result[Double, TensorError] {
  let start = self.pos
  while self.pos < self.chars.length() {
    let ch = self.chars[self.pos]
    let cp = ch.to_int()
    let is_num_ch = (cp >= 48 && cp <= 57) ||
      ch == '-' ||
      ch == '+' ||
      ch == '.' ||
      ch == 'e' ||
      ch == 'E'
    if is_num_ch {
      self.pos = self.pos + 1
    } else {
      break
    }
  }
  let buf = StringBuilder()
  for i = start; i < self.pos; i = i + 1 {
    buf.write_char(self.chars[i])
  }
  parse_strict_double_ex(buf.to_string(), self.line, true)
}

///|
fn JsonCursor::expect_literal(
  self : JsonCursor,
  lit : String,
) -> Result[Unit, TensorError] {
  let expected = lit.to_array()
  if self.pos + expected.length() > self.chars.length() {
    return Err(ParseError(self.line, "Unexpected EOF expecting '" + lit + "'"))
  }
  for i = 0; i < expected.length(); i = i + 1 {
    if self.chars[self.pos + i] != expected[i] {
      return Err(
        ParseError(self.line, "Invalid JSON literal expecting '" + lit + "'"),
      )
    }
  }
  self.pos = self.pos + expected.length()
  Ok(())
}

///|
fn JsonCursor::parse_value(
  self : JsonCursor,
  depth : Int32,
) -> Result[JsonVal, TensorError] {
  if depth > 64 {
    return Err(ParseError(self.line, "JSON nesting depth exceeds limit (64)"))
  }
  self.skip_ws()
  if self.pos >= self.chars.length() {
    return Err(ParseError(self.line, "Unexpected end of JSON input"))
  }
  let ch = self.chars[self.pos]
  if ch == '{' {
    self.pos = self.pos + 1
    let fields : Array[(String, JsonVal)] = []
    self.skip_ws()
    if self.pos < self.chars.length() && self.chars[self.pos] == '}' {
      self.pos = self.pos + 1
      return Ok(JObj(fields))
    }
    while true {
      self.skip_ws()
      match self.parse_string() {
        Err(e) => return Err(e)
        Ok(key) => {
          self.skip_ws()
          if self.pos >= self.chars.length() || self.chars[self.pos] != ':' {
            return Err(ParseError(self.line, "Expected ':' after JSON key"))
          }
          self.pos = self.pos + 1
          match self.parse_value(depth + 1) {
            Err(e) => return Err(e)
            Ok(val) => fields.push((key, val))
          }
          self.skip_ws()
          if self.pos >= self.chars.length() {
            return Err(ParseError(self.line, "Unterminated JSON object"))
          }
          let sep = self.chars[self.pos]
          if sep == ',' {
            self.pos = self.pos + 1
          } else if sep == '}' {
            self.pos = self.pos + 1
            return Ok(JObj(fields))
          } else {
            return Err(
              ParseError(self.line, "Expected ',' or '}' in JSON object"),
            )
          }
        }
      }
    }
    Err(ParseError(self.line, "Unreachable JSON object parser state"))
  } else if ch == '[' {
    self.pos = self.pos + 1
    let items : Array[JsonVal] = []
    self.skip_ws()
    if self.pos < self.chars.length() && self.chars[self.pos] == ']' {
      self.pos = self.pos + 1
      return Ok(JArr(items))
    }
    while true {
      match self.parse_value(depth + 1) {
        Err(e) => return Err(e)
        Ok(item) => items.push(item)
      }
      self.skip_ws()
      if self.pos >= self.chars.length() {
        return Err(ParseError(self.line, "Unterminated JSON array"))
      }
      let sep = self.chars[self.pos]
      if sep == ',' {
        self.pos = self.pos + 1
      } else if sep == ']' {
        self.pos = self.pos + 1
        return Ok(JArr(items))
      } else {
        return Err(ParseError(self.line, "Expected ',' or ']' in JSON array"))
      }
    }
    Err(ParseError(self.line, "Unreachable JSON array parser state"))
  } else if ch == '"' {
    match self.parse_string() {
      Err(e) => Err(e)
      Ok(s) => Ok(JStr(s))
    }
  } else if ch == 't' {
    match self.expect_literal("true") {
      Err(e) => Err(e)
      Ok(_) => Ok(JBool)
    }
  } else if ch == 'f' {
    match self.expect_literal("false") {
      Err(e) => Err(e)
      Ok(_) => Ok(JBool)
    }
  } else if ch == 'n' {
    match self.expect_literal("null") {
      Err(e) => Err(e)
      Ok(_) => Ok(JNull)
    }
  } else {
    match self.parse_number() {
      Err(e) => Err(e)
      Ok(num) => Ok(JNum(num))
    }
  }
}

///|
/// Recursively flattens a rectangular nested JSON numeric array and infers its exact N-D shape.
fn flatten_nested_json_array(
  val : JsonVal,
) -> Result[(Array[Int32], Array[Double]), TensorError] {
  match val {
    JNum(x) => Ok(([], [x]))
    JArr(items) => {
      if items.length() == 0 {
        return Err(
          ParseError(1, "Empty nested JSON array is not a valid tensor"),
        )
      }
      match flatten_nested_json_array(items[0]) {
        Err(e) => Err(e)
        Ok((sub_shape, first_flat)) => {
          let flat : Array[Double] = copy_double_array(first_flat)
          for i = 1; i < items.length(); i = i + 1 {
            match flatten_nested_json_array(items[i]) {
              Err(e) => return Err(e)
              Ok((other_shape, other_flat)) => {
                if !shapes_equal(sub_shape, other_shape) {
                  return Err(
                    ParseError(
                      1,
                      "Ragged nested JSON array: expected sub-shape " +
                      format_shape(sub_shape) +
                      ", got " +
                      format_shape(other_shape),
                    ),
                  )
                }
                for j = 0; j < other_flat.length(); j = j + 1 {
                  flat.push(other_flat[j])
                }
              }
            }
          }
          let shape : Array[Int32] = [items.length()]
          for k = 0; k < sub_shape.length(); k = k + 1 {
            shape.push(sub_shape[k])
          }
          Ok((shape, flat))
        }
      }
    }
    JNull | JBool | JStr(_) | JObj(_) =>
      Err(
        ParseError(
          1, "Expected numeric scalar or nested array inside JSON tensor data",
        ),
      )
  }
}

///|
/// Parses a JSON tensor document (either structured object `{"shape": [...], "data": [...]}`
/// or a rectangular nested numeric array `[[[...]]]`). Fails closed on unknown object keys,
/// ragged arrays, invalid units/order/scale, or trailing non-whitespace tokens.
pub fn parse_tensor_json(text : String) -> Result[TensorDocument, TensorError] {
  let cursor = JsonCursor::new(text)
  match cursor.parse_value(0) {
    Err(e) => Err(e)
    Ok(root) => {
      cursor.skip_ws()
      if cursor.pos != cursor.chars.length() {
        return Err(
          ParseError(cursor.line, "Trailing characters after root JSON value"),
        )
      }
      match root {
        JArr(_) =>
          match flatten_nested_json_array(root) {
            Err(e) => Err(e)
            Ok((shape, flat)) =>
              match Tensor::from_array(shape, flat) {
                Err(e) => Err(e)
                Ok(tensor) =>
                  Ok({
                    name: "json_array",
                    units: "dimensionless",
                    scale: 1.0,
                    order: "C",
                    source_format: "json-nested",
                    tensor,
                  })
              }
          }
        JObj(fields) => {
          let mut name = "unnamed"
          let mut units = "dimensionless"
          let mut has_units = false
          let mut explicit_scale = 1.0
          let mut has_explicit_scale = false
          let mut order = "C"
          let mut shape : Array[Int32] = []
          let mut has_shape = false
          let mut data_val : JsonVal? = None
          let seen_keys : Array[String] = []
          for i = 0; i < fields.length(); i = i + 1 {
            let (k, v) = fields[i]
            for prev_i = 0; prev_i < seen_keys.length(); prev_i = prev_i + 1 {
              if seen_keys[prev_i] == k {
                return Err(
                  ParseError(
                    1,
                    "Duplicate JSON tensor key '" + k + "' (fail-closed)",
                  ),
                )
              }
            }
            seen_keys.push(k)
            match k {
              "format" | "schema" =>
                match v {
                  JStr(s) =>
                    if s != "tensorly-v1" && s != "lixiaolongmao.tensorly.v1" {
                      return Err(
                        ParseError(
                          1,
                          "Unsupported JSON tensor format '" + s + "'",
                        ),
                      )
                    }
                  JNull | JBool | JNum(_) | JArr(_) | JObj(_) =>
                    return Err(ParseError(1, "JSON 'format' must be a string"))
                }
              "name" =>
                match v {
                  JStr(s) => name = s
                  JNull | JBool | JNum(_) | JArr(_) | JObj(_) =>
                    return Err(ParseError(1, "JSON 'name' must be a string"))
                }
              "units" =>
                match v {
                  JStr(s) => {
                    units = s
                    has_units = true
                  }
                  JNull | JBool | JNum(_) | JArr(_) | JObj(_) =>
                    return Err(ParseError(1, "JSON 'units' must be a string"))
                }
              "scale" =>
                match v {
                  JNum(sc) => {
                    if !is_finite(sc) || sc <= 0.0 {
                      return Err(
                        ParseError(
                          1, "JSON 'scale' must be finite and positive",
                        ),
                      )
                    }
                    explicit_scale = sc
                    has_explicit_scale = true
                  }
                  JNull | JBool | JStr(_) | JArr(_) | JObj(_) =>
                    return Err(ParseError(1, "JSON 'scale' must be a number"))
                }
              "order" =>
                match v {
                  JStr(s) => {
                    let ord = to_upper_ascii(s)
                    if ord != "C" && ord != "F" {
                      return Err(
                        ParseError(1, "JSON 'order' must be 'C' or 'F'"),
                      )
                    }
                    order = ord
                  }
                  JNull | JBool | JNum(_) | JArr(_) | JObj(_) =>
                    return Err(ParseError(1, "JSON 'order' must be a string"))
                }
              "shape" =>
                match v {
                  JArr(arr) => {
                    let sh : Array[Int32] = []
                    for j = 0; j < arr.length(); j = j + 1 {
                      match arr[j] {
                        JNum(d) => {
                          let di = d.to_int()
                          if di <= 0 || di.to_double() != d {
                            return Err(
                              ParseError(
                                1, "JSON 'shape' entries must be positive integers",
                              ),
                            )
                          }
                          sh.push(di)
                        }
                        JNull | JBool | JStr(_) | JArr(_) | JObj(_) =>
                          return Err(
                            ParseError(
                              1, "JSON 'shape' entries must be integers",
                            ),
                          )
                      }
                    }
                    shape = sh
                    has_shape = true
                  }
                  JNull | JBool | JNum(_) | JStr(_) | JObj(_) =>
                    return Err(ParseError(1, "JSON 'shape' must be an array"))
                }
              "data" => data_val = Some(v)
              "description" | "source" =>
                if !(v is JStr(_)) {
                  return Err(
                    ParseError(
                      1,
                      "JSON metadata field '" + k + "' must be a string",
                    ),
                  )
                }
              unknown =>
                return Err(
                  ParseError(
                    1,
                    "Unsupported JSON tensor key '" +
                    unknown +
                    "' (fail-closed)",
                  ),
                )
            }
          }
          let effective_scale = if has_explicit_scale {
            explicit_scale
          } else if has_units {
            match canonical_unit_scale(units) {
              Some(s) => s
              None =>
                return Err(
                  ParseError(
                    1,
                    "Unrecognized JSON 'units' '" +
                    units +
                    "' without explicit 'scale'",
                  ),
                )
            }
          } else {
            1.0
          }
          match data_val {
            None => Err(ParseError(1, "Missing required JSON field 'data'"))
            Some(dv) =>
              match flatten_nested_json_array(dv) {
                Err(e) => Err(e)
                Ok((inferred_shape, flat_raw)) => {
                  if has_shape &&
                    inferred_shape.length() > 1 &&
                    !shapes_equal(shape, inferred_shape) {
                    return Err(
                      ShapeMismatch(
                        "JSON explicit 'shape' " +
                        format_shape(shape) +
                        " conflicts with nested 'data' shape " +
                        format_shape(inferred_shape),
                      ),
                    )
                  }
                  let final_shape = if has_shape {
                    shape
                  } else {
                    inferred_shape
                  }
                  let ordered_res = if order == "F" {
                    reorder_fortran_to_c(final_shape, flat_raw)
                  } else {
                    Ok(flat_raw)
                  }
                  match ordered_res {
                    Err(e) => Err(e)
                    Ok(c_vals) => {
                      let scaled : Array[Double] = Array::make(
                        c_vals.length(),
                        0.0,
                      )
                      for idx = 0; idx < c_vals.length(); idx = idx + 1 {
                        let sv = c_vals[idx] * effective_scale
                        if !is_finite(sv) {
                          return Err(
                            NonFiniteValue(
                              "Scaled JSON entry overflowed double",
                            ),
                          )
                        }
                        scaled[idx] = sv
                      }
                      match Tensor::from_array(final_shape, scaled) {
                        Err(e) => Err(e)
                        Ok(tensor) =>
                          Ok({
                            name,
                            units,
                            scale: effective_scale,
                            order,
                            source_format: "json-object",
                            tensor,
                          })
                      }
                    }
                  }
                }
              }
          }
        }
        JNull | JBool | JNum(_) | JStr(_) =>
          Err(
            ParseError(
              1, "Root JSON tensor document must be an object or numeric array",
            ),
          )
      }
    }
  }
}

///|
/// Auto-detects JSON vs structured Tensor Text format and parses fail-closed.
pub fn parse_tensor_auto(text : String) -> Result[TensorDocument, TensorError] {
  let trimmed = trim_ascii(text)
  if trimmed.length() == 0 {
    return Err(ParseError(1, "Empty tensor input"))
  }
  let first = trimmed.to_array()[0]
  if first == '{' || first == '[' {
    parse_tensor_json(text)
  } else {
    parse_tensor_text(text)
  }
}

///|
/// Decodes raw `Bytes` (strict UTF-8 / UTF-8 BOM / UTF-16 LE BOM / UTF-16 BE BOM, <= 16 MiB)
/// and parses the tensor document fail-closed.
pub fn parse_tensor_bytes(raw : Bytes) -> Result[TensorDocument, TensorError] {
  match decode_text_bytes(raw) {
    Err(e) => Err(e)
    Ok(text) => parse_tensor_auto(text)
  }
}

///|
fn json_escape(s : String) -> String {
  let buf = StringBuilder()
  for ch in s {
    match ch {
      '"' => buf.write_string("\\\"")
      '\\' => buf.write_string("\\\\")
      '\n' => buf.write_string("\\n")
      '\r' => buf.write_string("\\r")
      '\t' => buf.write_string("\\t")
      other => buf.write_char(other)
    }
  }
  buf.to_string()
}

///|
/// Serializes a `TensorDocument` into canonical C-order JSON (`format = "tensorly-v1"`).
/// When `doc.scale() != 1.0`, canonicalizes recognized scaled SI unit labels (e.g. `mV` -> `V`)
/// so the emitted `scale = 1.0` physical values remain physically truthful upon round-trip.
pub fn serialize_tensor_json(doc : TensorDocument) -> String {
  let emitted_units = if doc.scale != 1.0 {
    canonical_base_unit(doc.units)
  } else {
    doc.units
  }
  let buf = StringBuilder()
  buf.write_string("{\n")
  buf.write_string("  \"format\": \"tensorly-v1\",\n")
  buf.write_string("  \"name\": \"" + json_escape(doc.name) + "\",\n")
  buf.write_string("  \"units\": \"" + json_escape(emitted_units) + "\",\n")
  buf.write_string("  \"scale\": 1.0,\n")
  buf.write_string("  \"order\": \"C\",\n")
  buf.write_string("  \"shape\": " + format_shape(doc.tensor.shape) + ",\n")
  buf.write_string("  \"data\": [")
  for i = 0; i < doc.tensor.data.length(); i = i + 1 {
    if i > 0 {
      buf.write_string(", ")
    }
    buf.write_string(doc.tensor.data[i].to_string())
  }
  buf.write_string("]\n}\n")
  buf.to_string()
}

///|
/// Serializes a `TensorDocument` into canonical C-order `.tns` text format.
/// When `doc.scale() != 1.0`, canonicalizes recognized scaled SI unit labels (e.g. `mV` -> `V`)
/// so the emitted `# SCALE: 1.0` physical values remain physically truthful upon round-trip.
pub fn serialize_tensor_text(doc : TensorDocument) -> String {
  let emitted_units = if doc.scale != 1.0 {
    canonical_base_unit(doc.units)
  } else {
    doc.units
  }
  let buf = StringBuilder()
  buf.write_string("# TENSORLY-V1\n")
  buf.write_string("# NAME: " + doc.name + "\n")
  buf.write_string("# UNITS: " + emitted_units + "\n")
  buf.write_string("# SCALE: 1.0\n")
  buf.write_string("# ORDER: C\n")
  buf.write_string("# FORMAT: dense\n")
  buf.write_string("# SHAPE: ")
  for i = 0; i < doc.tensor.shape.length(); i = i + 1 {
    if i > 0 {
      buf.write_string(", ")
    }
    buf.write_string(doc.tensor.shape[i].to_string())
  }
  buf.write_string("\n")
  let cols = doc.tensor.shape[doc.tensor.shape.length() - 1]
  for i = 0; i < doc.tensor.data.length(); i = i + 1 {
    if i > 0 && i % cols == 0 {
      buf.write_string("\n")
    } else if i % cols > 0 {
      buf.write_string(", ")
    }
    buf.write_string(doc.tensor.data[i].to_string())
  }
  buf.write_string("\n")
  buf.to_string()
}
