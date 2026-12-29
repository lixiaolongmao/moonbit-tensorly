///|
/// Fail-closed maximum input byte limit (16 MiB) enforced by both library byte parsers and CLI.
pub let max_input_bytes : Int32 = 16777216

///|
/// Detected character encoding of a raw byte payload.
#derive(Eq, Debug)
pub(all) enum DetectedEncoding {
  Utf8
  Utf8Bom
  Utf16LeBom
  Utf16BeBom
}

///|
pub impl Show for DetectedEncoding with fn output(self, logger) {
  let label = match self {
    Utf8 => "UTF-8"
    Utf8Bom => "UTF-8-BOM"
    Utf16LeBom => "UTF-16LE-BOM"
    Utf16BeBom => "UTF-16BE-BOM"
  }
  logger.write_string(label)
}

///|
fn append_codepoint_normalized(
  buf : StringBuilder,
  cp : Int32,
  prev_was_cr : Bool,
) -> Result[Bool, TensorError] {
  if cp == 0 {
    return Err(EncodingError("NUL code point (U+0000) is not permitted"))
  }
  if cp == 0x0D {
    buf.write_char('\n')
    return Ok(true)
  }
  if cp == 0x0A {
    if !prev_was_cr {
      buf.write_char('\n')
    }
    return Ok(false)
  }
  match cp.to_char() {
    Some(ch) => {
      buf.write_char(ch)
      Ok(false)
    }
    None =>
      Err(EncodingError("Invalid Unicode scalar value: U+" + cp.to_string()))
  }
}

///|
fn decode_utf8_slice(raw : Bytes, start : Int32) -> Result[String, TensorError] {
  let len = raw.length()
  let buf = StringBuilder()
  let mut i = start
  let mut prev_cr = false
  while i < len {
    let b0 = raw[i].to_int()
    if b0 == 0 {
      return Err(
        EncodingError("NUL byte (0x00) at byte offset " + i.to_string()),
      )
    } else if b0 < 0x80 {
      match append_codepoint_normalized(buf, b0, prev_cr) {
        Err(e) => return Err(e)
        Ok(next_cr) => prev_cr = next_cr
      }
      i = i + 1
    } else if b0 >= 0xC2 && b0 <= 0xDF {
      if i + 1 >= len {
        return Err(
          EncodingError(
            "Truncated 2-byte UTF-8 sequence at offset " + i.to_string(),
          ),
        )
      }
      let b1 = raw[i + 1].to_int()
      if (b1 & 0xC0) != 0x80 {
        return Err(
          EncodingError(
            "Invalid UTF-8 continuation byte at offset " + (i + 1).to_string(),
          ),
        )
      }
      let cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F)
      match append_codepoint_normalized(buf, cp, prev_cr) {
        Err(e) => return Err(e)
        Ok(next_cr) => prev_cr = next_cr
      }
      i = i + 2
    } else if b0 >= 0xE0 && b0 <= 0xEF {
      if i + 2 >= len {
        return Err(
          EncodingError(
            "Truncated 3-byte UTF-8 sequence at offset " + i.to_string(),
          ),
        )
      }
      let b1 = raw[i + 1].to_int()
      let b2 = raw[i + 2].to_int()
      if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 {
        return Err(
          EncodingError(
            "Invalid 3-byte UTF-8 continuation at offset " + i.to_string(),
          ),
        )
      }
      if b0 == 0xE0 && b1 < 0xA0 {
        return Err(
          EncodingError(
            "Overlong 3-byte UTF-8 encoding at offset " + i.to_string(),
          ),
        )
      }
      if b0 == 0xED && b1 >= 0xA0 {
        return Err(
          EncodingError(
            "UTF-16 surrogate code point encoded in UTF-8 at offset " +
            i.to_string(),
          ),
        )
      }
      let cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
      match append_codepoint_normalized(buf, cp, prev_cr) {
        Err(e) => return Err(e)
        Ok(next_cr) => prev_cr = next_cr
      }
      i = i + 3
    } else if b0 >= 0xF0 && b0 <= 0xF4 {
      if i + 3 >= len {
        return Err(
          EncodingError(
            "Truncated 4-byte UTF-8 sequence at offset " + i.to_string(),
          ),
        )
      }
      let b1 = raw[i + 1].to_int()
      let b2 = raw[i + 2].to_int()
      let b3 = raw[i + 3].to_int()
      if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80 {
        return Err(
          EncodingError(
            "Invalid 4-byte UTF-8 continuation at offset " + i.to_string(),
          ),
        )
      }
      if b0 == 0xF0 && b1 < 0x90 {
        return Err(
          EncodingError(
            "Overlong 4-byte UTF-8 encoding at offset " + i.to_string(),
          ),
        )
      }
      if b0 == 0xF4 && b1 >= 0x90 {
        return Err(
          EncodingError(
            "UTF-8 code point exceeds U+10FFFF at offset " + i.to_string(),
          ),
        )
      }
      let cp = ((b0 & 0x07) << 18) |
        ((b1 & 0x3F) << 12) |
        ((b2 & 0x3F) << 6) |
        (b3 & 0x3F)
      match append_codepoint_normalized(buf, cp, prev_cr) {
        Err(e) => return Err(e)
        Ok(next_cr) => prev_cr = next_cr
      }
      i = i + 4
    } else {
      return Err(
        EncodingError(
          "Invalid UTF-8 lead byte 0x" +
          b0.to_string() +
          " at offset " +
          i.to_string(),
        ),
      )
    }
  }
  Ok(buf.to_string())
}

///|
fn decode_utf16_slice(
  raw : Bytes,
  start : Int32,
  little_endian : Bool,
) -> Result[String, TensorError] {
  let len = raw.length()
  let rem = len - start
  if rem % 2 != 0 {
    return Err(
      EncodingError(
        "Truncated odd-length UTF-16 payload (" + rem.to_string() + " bytes)",
      ),
    )
  }
  let buf = StringBuilder()
  let mut i = start
  let mut prev_cr = false
  while i < len {
    let b0 = raw[i].to_int()
    let b1 = raw[i + 1].to_int()
    let unit = if little_endian { b0 | (b1 << 8) } else { (b0 << 8) | b1 }
    if unit == 0 {
      return Err(
        EncodingError(
          "NUL UTF-16 code unit (U+0000) at byte offset " + i.to_string(),
        ),
      )
    } else if unit >= 0xD800 && unit <= 0xDBFF {
      if i + 3 >= len {
        return Err(
          EncodingError(
            "Truncated UTF-16 high surrogate at byte offset " + i.to_string(),
          ),
        )
      }
      let c0 = raw[i + 2].to_int()
      let c1 = raw[i + 3].to_int()
      let low = if little_endian { c0 | (c1 << 8) } else { (c0 << 8) | c1 }
      if low < 0xDC00 || low > 0xDFFF {
        return Err(
          EncodingError(
            "Unpaired UTF-16 high surrogate at byte offset " + i.to_string(),
          ),
        )
      }
      let cp = 0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00)
      match append_codepoint_normalized(buf, cp, prev_cr) {
        Err(e) => return Err(e)
        Ok(next_cr) => prev_cr = next_cr
      }
      i = i + 4
    } else if unit >= 0xDC00 && unit <= 0xDFFF {
      return Err(
        EncodingError(
          "Unpaired UTF-16 low surrogate at byte offset " + i.to_string(),
        ),
      )
    } else {
      match append_codepoint_normalized(buf, unit, prev_cr) {
        Err(e) => return Err(e)
        Ok(next_cr) => prev_cr = next_cr
      }
      i = i + 2
    }
  }
  Ok(buf.to_string())
}

///|
/// Pure-MoonBit strict byte-to-text decoder supporting UTF-8, UTF-8 BOM, UTF-16 LE BOM,
/// and UTF-16 BE BOM. Enforces `max_input_bytes` (16 MiB) and fails closed on overlong UTF-8,
/// invalid continuations, lone surrogates, odd-length UTF-16, and NUL bytes.
pub fn decode_text_bytes_with_encoding(
  raw : Bytes,
) -> Result[(String, DetectedEncoding), TensorError] {
  let len = raw.length()
  if len > max_input_bytes {
    return Err(SizeLimitExceeded(len, max_input_bytes))
  }
  if len >= 3 &&
    raw[0].to_int() == 0xEF &&
    raw[1].to_int() == 0xBB &&
    raw[2].to_int() == 0xBF {
    match decode_utf8_slice(raw, 3) {
      Err(e) => Err(e)
      Ok(txt) => Ok((txt, Utf8Bom))
    }
  } else if len >= 2 && raw[0].to_int() == 0xFF && raw[1].to_int() == 0xFE {
    match decode_utf16_slice(raw, 2, true) {
      Err(e) => Err(e)
      Ok(txt) => Ok((txt, Utf16LeBom))
    }
  } else if len >= 2 && raw[0].to_int() == 0xFE && raw[1].to_int() == 0xFF {
    match decode_utf16_slice(raw, 2, false) {
      Err(e) => Err(e)
      Ok(txt) => Ok((txt, Utf16BeBom))
    }
  } else {
    match decode_utf8_slice(raw, 0) {
      Err(e) => Err(e)
      Ok(txt) => Ok((txt, Utf8))
    }
  }
}

///|
/// Decodes raw `Bytes` into normalized LF `String`, failing closed on encoding or size errors.
pub fn decode_text_bytes(raw : Bytes) -> Result[String, TensorError] {
  match decode_text_bytes_with_encoding(raw) {
    Err(e) => Err(e)
    Ok((txt, _)) => Ok(txt)
  }
}

///|
/// Encodes a MoonBit `String` to UTF-8 `Bytes` with optional UTF-8 BOM (`EF BB BF`).
pub fn encode_utf8_bytes(text : String, with_bom : Bool) -> Bytes {
  let out : Array[Byte] = []
  if with_bom {
    out.push((0xEF).to_byte())
    out.push((0xBB).to_byte())
    out.push((0xBF).to_byte())
  }
  for ch in text {
    let cp = ch.to_int()
    if cp < 0x80 {
      out.push(cp.to_byte())
    } else if cp < 0x800 {
      out.push((0xC0 | (cp >> 6)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    } else if cp < 0x10000 {
      out.push((0xE0 | (cp >> 12)).to_byte())
      out.push((0x80 | ((cp >> 6) & 0x3F)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    } else {
      out.push((0xF0 | (cp >> 18)).to_byte())
      out.push((0x80 | ((cp >> 12) & 0x3F)).to_byte())
      out.push((0x80 | ((cp >> 6) & 0x3F)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    }
  }
  Bytes::from_array(out)
}

///|
/// Encodes a MoonBit `String` to UTF-16 LE or UTF-16 BE `Bytes` with BOM (`FF FE` or `FE FF`).
pub fn encode_utf16_bom_bytes(text : String, little_endian : Bool) -> Bytes {
  let out : Array[Byte] = []
  if little_endian {
    out.push((0xFF).to_byte())
    out.push((0xFE).to_byte())
  } else {
    out.push((0xFE).to_byte())
    out.push((0xFF).to_byte())
  }
  for ch in text {
    let cp = ch.to_int()
    if cp <= 0xFFFF {
      let lo = (cp & 0xFF).to_byte()
      let hi = ((cp >> 8) & 0xFF).to_byte()
      if little_endian {
        out.push(lo)
        out.push(hi)
      } else {
        out.push(hi)
        out.push(lo)
      }
    } else {
      let v = cp - 0x10000
      let high_u = 0xD800 | (v >> 10)
      let low_u = 0xDC00 | (v & 0x3FF)
      if little_endian {
        out.push((high_u & 0xFF).to_byte())
        out.push(((high_u >> 8) & 0xFF).to_byte())
        out.push((low_u & 0xFF).to_byte())
        out.push(((low_u >> 8) & 0xFF).to_byte())
      } else {
        out.push(((high_u >> 8) & 0xFF).to_byte())
        out.push((high_u & 0xFF).to_byte())
        out.push(((low_u >> 8) & 0xFF).to_byte())
        out.push((low_u & 0xFF).to_byte())
      }
    }
  }
  Bytes::from_array(out)
}
