///|
/// General N-dimensional dense row-major (C-order) real tensor.
/// Internal fields are private by design (abstract struct) to uphold shape,
/// stride, and finiteness invariants.
struct Tensor {
  shape : Array[Int32]
  strides : Array[Int32]
  data : Array[Double]
}

///|
let max_tensor_elements : Int32 = 16777216

///|
fn compute_strides_and_size(
  shape : Array[Int32],
) -> Result[(Array[Int32], Int32), TensorError] {
  let ndim = shape.length()
  if ndim == 0 {
    return Err(EmptyShape("Tensor must have at least 1 dimension"))
  }
  let strides : Array[Int32] = Array::make(ndim, 1)
  let mut total = 1
  let mut i = ndim - 1
  while i >= 0 {
    let d = shape[i]
    if d <= 0 {
      return Err(
        InvalidDimension(
          "Dimension at mode " +
          i.to_string() +
          " must be positive, got " +
          d.to_string(),
        ),
      )
    }
    if d > max_tensor_elements / total {
      return Err(
        InvalidDimension(
          "Tensor element count exceeds maximum supported size (" +
          max_tensor_elements.to_string() +
          ")",
        ),
      )
    }
    strides[i] = total
    total = total * d
    i = i - 1
  }
  Ok((strides, total))
}

///|
fn copy_int_array(src : Array[Int32]) -> Array[Int32] {
  let out : Array[Int32] = Array::make(src.length(), 0)
  for i = 0; i < src.length(); i = i + 1 {
    out[i] = src[i]
  }
  out
}

///|
fn copy_double_array(src : Array[Double]) -> Array[Double] {
  let out : Array[Double] = Array::make(src.length(), 0.0)
  for i = 0; i < src.length(); i = i + 1 {
    out[i] = src[i]
  }
  out
}

///|
fn shapes_equal(a : Array[Int32], b : Array[Int32]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i = 0; i < a.length(); i = i + 1 {
    if a[i] != b[i] {
      return false
    }
  }
  true
}

///|
fn format_shape(shape : Array[Int32]) -> String {
  let buf = StringBuilder()
  buf.write_string("[")
  for i = 0; i < shape.length(); i = i + 1 {
    if i > 0 {
      buf.write_string(", ")
    }
    buf.write_string(shape[i].to_string())
  }
  buf.write_string("]")
  buf.to_string()
}

///|
/// Constructs a validated N-D dense row-major (C-order) tensor from `shape` and flat `data`.
/// Fails closed on empty/non-positive dimensions, length mismatch, or any NaN/Inf entry.
pub fn Tensor::from_array(
  shape : Array[Int32],
  data : Array[Double],
) -> Result[Tensor, TensorError] {
  match compute_strides_and_size(shape) {
    Err(e) => Err(e)
    Ok((strides, total)) => {
      if data.length() != total {
        return Err(
          ShapeMismatch(
            "Expected " +
            total.to_string() +
            " elements for shape " +
            format_shape(shape) +
            ", got " +
            data.length().to_string(),
          ),
        )
      }
      let buf : Array[Double] = Array::make(total, 0.0)
      for i = 0; i < total; i = i + 1 {
        let v = data[i]
        if !is_finite(v) {
          return Err(
            NonFiniteValue("Non-finite value at flat index " + i.to_string()),
          )
        }
        buf[i] = v
      }
      Ok({ shape: copy_int_array(shape), strides, data: buf, })
    }
  }
}

///|
/// Constructs an N-D tensor filled with zeros.
pub fn Tensor::zeros(shape : Array[Int32]) -> Result[Tensor, TensorError] {
  match compute_strides_and_size(shape) {
    Err(e) => Err(e)
    Ok((strides, total)) =>
      Ok({
        shape: copy_int_array(shape),
        strides,
        data: Array::make(total, 0.0),
      })
  }
}

///|
/// Constructs an N-D tensor filled with ones.
pub fn Tensor::ones(shape : Array[Int32]) -> Result[Tensor, TensorError] {
  match compute_strides_and_size(shape) {
    Err(e) => Err(e)
    Ok((strides, total)) =>
      Ok({
        shape: copy_int_array(shape),
        strides,
        data: Array::make(total, 1.0),
      })
  }
}

///|
/// Constructs an N-D tensor filled with a constant finite `value`.
pub fn Tensor::full(
  shape : Array[Int32],
  value : Double,
) -> Result[Tensor, TensorError] {
  match validate_finite(value, "Tensor::full value") {
    Err(e) => Err(e)
    Ok(v) =>
      match compute_strides_and_size(shape) {
        Err(e) => Err(e)
        Ok((strides, total)) =>
          Ok({
            shape: copy_int_array(shape),
            strides,
            data: Array::make(total, v),
          })
      }
  }
}

///|
/// Constructs an `n x n` 2-D identity matrix tensor.
pub fn Tensor::eye(n : Int32) -> Result[Tensor, TensorError] {
  if n <= 0 {
    return Err(InvalidDimension("Identity matrix size must be positive"))
  }
  match Tensor::zeros([n, n]) {
    Err(e) => Err(e)
    Ok(t) => {
      for i = 0; i < n; i = i + 1 {
        t.data[i * n + i] = 1.0
      }
      Ok(t)
    }
  }
}

///|
/// Convenience constructor for a 2-D matrix tensor (`rows x cols`).
pub fn Tensor::matrix(
  rows : Int32,
  cols : Int32,
  data : Array[Double],
) -> Result[Tensor, TensorError] {
  Tensor::from_array([rows, cols], data)
}

///|
/// Convenience constructor for a 1-D vector tensor.
pub fn Tensor::vector(data : Array[Double]) -> Result[Tensor, TensorError] {
  Tensor::from_array([data.length()], data)
}

///|
/// Returns a deep copy of this tensor.
pub fn Tensor::copy(self : Tensor) -> Tensor {
  {
    shape: copy_int_array(self.shape),
    strides: copy_int_array(self.strides),
    data: copy_double_array(self.data),
  }
}

///|
/// Returns the order (number of modes / dimensions) of the tensor.
pub fn Tensor::ndim(self : Tensor) -> Int32 {
  self.shape.length()
}

///|
/// Returns the total number of scalar elements in the tensor.
pub fn Tensor::size(self : Tensor) -> Int32 {
  self.data.length()
}

///|
/// Returns a defensive copy of the tensor shape.
pub fn Tensor::shape(self : Tensor) -> Array[Int32] {
  copy_int_array(self.shape)
}

///|
/// Returns the dimension size along `mode` (`0 <= mode < ndim`).
pub fn Tensor::dim(self : Tensor, mode : Int32) -> Result[Int32, TensorError] {
  if mode < 0 || mode >= self.shape.length() {
    return Err(
      InvalidMode(
        "Mode " +
        mode.to_string() +
        " out of range for tensor of order " +
        self.shape.length().to_string(),
      ),
    )
  }
  Ok(self.shape[mode])
}

///|
/// Returns a defensive copy of the row-major strides.
pub fn Tensor::strides(self : Tensor) -> Array[Int32] {
  copy_int_array(self.strides)
}

///|
/// Returns a defensive copy of the flat C-order scalar buffer.
pub fn Tensor::to_array(self : Tensor) -> Array[Double] {
  copy_double_array(self.data)
}

///|
/// Reads a scalar element at flat C-order index `idx`.
pub fn Tensor::get_flat(
  self : Tensor,
  idx : Int32,
) -> Result[Double, TensorError] {
  if idx < 0 || idx >= self.data.length() {
    return Err(
      IndexOutOfBounds(
        "Flat index " +
        idx.to_string() +
        " out of range [0, " +
        self.data.length().to_string() +
        ")",
      ),
    )
  }
  Ok(self.data[idx])
}

///|
/// Reads a scalar element at multi-index `indices`.
pub fn Tensor::get(
  self : Tensor,
  indices : Array[Int32],
) -> Result[Double, TensorError] {
  if indices.length() != self.shape.length() {
    return Err(
      IndexOutOfBounds(
        "Expected " +
        self.shape.length().to_string() +
        " indices, got " +
        indices.length().to_string(),
      ),
    )
  }
  let mut flat = 0
  for i = 0; i < indices.length(); i = i + 1 {
    let idx = indices[i]
    if idx < 0 || idx >= self.shape[i] {
      return Err(
        IndexOutOfBounds(
          "Index " +
          idx.to_string() +
          " out of bounds for mode " +
          i.to_string() +
          " of size " +
          self.shape[i].to_string(),
        ),
      )
    }
    flat = flat + idx * self.strides[i]
  }
  Ok(self.data[flat])
}

///|
/// Returns a new tensor with element at `indices` replaced by finite `value`.
pub fn Tensor::with_value(
  self : Tensor,
  indices : Array[Int32],
  value : Double,
) -> Result[Tensor, TensorError] {
  match validate_finite(value, "Tensor::with_value") {
    Err(e) => Err(e)
    Ok(v) => {
      if indices.length() != self.shape.length() {
        return Err(
          IndexOutOfBounds(
            "Expected " +
            self.shape.length().to_string() +
            " indices, got " +
            indices.length().to_string(),
          ),
        )
      }
      let mut flat = 0
      for i = 0; i < indices.length(); i = i + 1 {
        let idx = indices[i]
        if idx < 0 || idx >= self.shape[i] {
          return Err(
            IndexOutOfBounds(
              "Index " +
              idx.to_string() +
              " out of bounds for mode " +
              i.to_string() +
              " of size " +
              self.shape[i].to_string(),
            ),
          )
        }
        flat = flat + idx * self.strides[i]
      }
      let copy = self.copy()
      copy.data[flat] = v
      Ok(copy)
    }
  }
}

///|
/// Reads `(row, col)` from a 2-D matrix tensor.
pub fn Tensor::get_mat(
  self : Tensor,
  row : Int32,
  col : Int32,
) -> Result[Double, TensorError] {
  if self.shape.length() != 2 {
    return Err(
      ShapeMismatch(
        "get_mat requires a 2-D tensor, got order " +
        self.shape.length().to_string(),
      ),
    )
  }
  if row < 0 || row >= self.shape[0] || col < 0 || col >= self.shape[1] {
    return Err(
      IndexOutOfBounds(
        "Matrix index (" +
        row.to_string() +
        ", " +
        col.to_string() +
        ") out of bounds for shape " +
        format_shape(self.shape),
      ),
    )
  }
  Ok(self.data[row * self.shape[1] + col])
}

///|
/// Reshapes the tensor to `new_shape` (C-order) without modifying the original.
pub fn Tensor::reshape(
  self : Tensor,
  new_shape : Array[Int32],
) -> Result[Tensor, TensorError] {
  match compute_strides_and_size(new_shape) {
    Err(e) => Err(e)
    Ok((strides, total)) => {
      if total != self.data.length() {
        return Err(
          ShapeMismatch(
            "Cannot reshape tensor of size " +
            self.data.length().to_string() +
            " into shape " +
            format_shape(new_shape),
          ),
        )
      }
      Ok({
        shape: copy_int_array(new_shape),
        strides,
        data: copy_double_array(self.data),
      })
    }
  }
}

///|
/// Returns the transpose of a 2-D matrix tensor.
pub fn Tensor::transpose_2d(self : Tensor) -> Result[Tensor, TensorError] {
  if self.shape.length() != 2 {
    return Err(
      ShapeMismatch(
        "transpose_2d requires a 2-D tensor, got order " +
        self.shape.length().to_string(),
      ),
    )
  }
  let rows = self.shape[0]
  let cols = self.shape[1]
  let out : Array[Double] = Array::make(rows * cols, 0.0)
  for r = 0; r < rows; r = r + 1 {
    let row_off = r * cols
    for c = 0; c < cols; c = c + 1 {
      out[c * rows + r] = self.data[row_off + c]
    }
  }
  Ok({ shape: [cols, rows], strides: [rows, 1], data: out, })
}

///|
/// Permutes tensor axes according to `axes` (a permutation of `0..ndim-1`).
pub fn Tensor::permute(
  self : Tensor,
  axes : Array[Int32],
) -> Result[Tensor, TensorError] {
  let ndim = self.shape.length()
  if axes.length() != ndim {
    return Err(
      InvalidMode(
        "Permutation length " +
        axes.length().to_string() +
        " does not match tensor order " +
        ndim.to_string(),
      ),
    )
  }
  let seen : Array[Bool] = Array::make(ndim, false)
  let new_shape : Array[Int32] = Array::make(ndim, 0)
  for i = 0; i < ndim; i = i + 1 {
    let ax = axes[i]
    if ax < 0 || ax >= ndim {
      return Err(
        InvalidMode("Permutation axis " + ax.to_string() + " out of bounds"),
      )
    }
    if seen[ax] {
      return Err(
        InvalidMode("Duplicate axis " + ax.to_string() + " in permutation"),
      )
    }
    seen[ax] = true
    new_shape[i] = self.shape[ax]
  }
  match compute_strides_and_size(new_shape) {
    Err(e) => Err(e)
    Ok((new_strides, total)) => {
      let out : Array[Double] = Array::make(total, 0.0)
      let coords : Array[Int32] = Array::make(ndim, 0)
      for dst_idx = 0; dst_idx < total; dst_idx = dst_idx + 1 {
        let mut src_idx = 0
        for i = 0; i < ndim; i = i + 1 {
          src_idx = src_idx + coords[i] * self.strides[axes[i]]
        }
        out[dst_idx] = self.data[src_idx]
        // Increment multi-index in C-order
        let mut k = ndim - 1
        while k >= 0 {
          coords[k] = coords[k] + 1
          if coords[k] < new_shape[k] {
            break
          }
          coords[k] = 0
          k = k - 1
        }
      }
      Ok({ shape: new_shape, strides: new_strides, data: out, })
    }
  }
}

///|
/// Element-wise tensor addition (`self + other`).
pub fn Tensor::add(
  self : Tensor,
  other : Tensor,
) -> Result[Tensor, TensorError] {
  if !shapes_equal(self.shape, other.shape) {
    return Err(
      ShapeMismatch(
        "Cannot add tensors of shapes " +
        format_shape(self.shape) +
        " and " +
        format_shape(other.shape),
      ),
    )
  }
  let n = self.data.length()
  let out : Array[Double] = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let v = self.data[i] + other.data[i]
    if !is_finite(v) {
      return Err(NonFiniteValue("Overflow in Tensor::add"))
    }
    out[i] = v
  }
  Ok({
    shape: copy_int_array(self.shape),
    strides: copy_int_array(self.strides),
    data: out,
  })
}

///|
/// Element-wise tensor subtraction (`self - other`).
pub fn Tensor::sub(
  self : Tensor,
  other : Tensor,
) -> Result[Tensor, TensorError] {
  if !shapes_equal(self.shape, other.shape) {
    return Err(
      ShapeMismatch(
        "Cannot subtract tensors of shapes " +
        format_shape(self.shape) +
        " and " +
        format_shape(other.shape),
      ),
    )
  }
  let n = self.data.length()
  let out : Array[Double] = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let v = self.data[i] - other.data[i]
    if !is_finite(v) {
      return Err(NonFiniteValue("Overflow in Tensor::sub"))
    }
    out[i] = v
  }
  Ok({
    shape: copy_int_array(self.shape),
    strides: copy_int_array(self.strides),
    data: out,
  })
}

///|
/// Scales all tensor entries by a finite scalar `factor`.
pub fn Tensor::scale(
  self : Tensor,
  factor : Double,
) -> Result[Tensor, TensorError] {
  match validate_finite(factor, "Tensor::scale factor") {
    Err(e) => Err(e)
    Ok(f) => {
      let n = self.data.length()
      let out : Array[Double] = Array::make(n, 0.0)
      for i = 0; i < n; i = i + 1 {
        let v = self.data[i] * f
        if !is_finite(v) {
          return Err(NonFiniteValue("Overflow in Tensor::scale"))
        }
        out[i] = v
      }
      Ok({
        shape: copy_int_array(self.shape),
        strides: copy_int_array(self.strides),
        data: out,
      })
    }
  }
}

///|
/// Element-wise Hadamard product (`self * other`).
pub fn Tensor::hadamard(
  self : Tensor,
  other : Tensor,
) -> Result[Tensor, TensorError] {
  if !shapes_equal(self.shape, other.shape) {
    return Err(
      ShapeMismatch(
        "Hadamard product requires equal shapes, got " +
        format_shape(self.shape) +
        " and " +
        format_shape(other.shape),
      ),
    )
  }
  let n = self.data.length()
  let out : Array[Double] = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let v = self.data[i] * other.data[i]
    if !is_finite(v) {
      return Err(NonFiniteValue("Overflow in Tensor::hadamard"))
    }
    out[i] = v
  }
  Ok({
    shape: copy_int_array(self.shape),
    strides: copy_int_array(self.strides),
    data: out,
  })
}

///|
/// Overflow-safe Frobenius norm `||X||_F`.
pub fn Tensor::frobenius_norm(self : Tensor) -> Double {
  let mut max_a = 0.0
  for i = 0; i < self.data.length(); i = i + 1 {
    let a = self.data[i].abs()
    if a > max_a {
      max_a = a
    }
  }
  if max_a == 0.0 {
    return 0.0
  }
  let mut sum_sq = 0.0
  for i = 0; i < self.data.length(); i = i + 1 {
    let r = self.data[i] / max_a
    sum_sq = sum_sq + r * r
  }
  max_a * sum_sq.sqrt()
}

///|
/// Maximum absolute scalar entry in the tensor.
pub fn Tensor::max_abs(self : Tensor) -> Double {
  let mut max_a = 0.0
  for i = 0; i < self.data.length(); i = i + 1 {
    let a = self.data[i].abs()
    if a > max_a {
      max_a = a
    }
  }
  max_a
}

///|
/// Minimum scalar entry in the tensor.
pub fn Tensor::min_value(self : Tensor) -> Double {
  if self.data.length() == 0 {
    return 0.0
  }
  let mut m = self.data[0]
  for i = 1; i < self.data.length(); i = i + 1 {
    if self.data[i] < m {
      m = self.data[i]
    }
  }
  m
}

///|
/// Exact inner product `<self, other> = sum_i self_i * other_i`.
pub fn Tensor::inner_product(
  self : Tensor,
  other : Tensor,
) -> Result[Double, TensorError] {
  if !shapes_equal(self.shape, other.shape) {
    return Err(
      ShapeMismatch(
        "Inner product requires equal shapes, got " +
        format_shape(self.shape) +
        " and " +
        format_shape(other.shape),
      ),
    )
  }
  let mut acc = 0.0
  for i = 0; i < self.data.length(); i = i + 1 {
    acc = acc + self.data[i] * other.data[i]
  }
  validate_finite(acc, "Tensor::inner_product")
}

///|
/// Relative Frobenius reconstruction error `||self - approx||_F / ||self||_F`
/// (returns `||approx||_F` when `||self||_F == 0`).
pub fn Tensor::relative_error(
  self : Tensor,
  approx : Tensor,
) -> Result[Double, TensorError] {
  match self.sub(approx) {
    Err(e) => Err(e)
    Ok(diff) => {
      let denom = self.frobenius_norm()
      let err_norm = diff.frobenius_norm()
      if denom == 0.0 {
        Ok(err_norm)
      } else {
        Ok(err_norm / denom)
      }
    }
  }
}

///|
/// Mode-`mode` matricization (unfolding) matching TensorLy C-order convention:
/// `moveaxis(tensor, mode, 0).reshape([shape[mode], -1])`.
pub fn unfold(tensor : Tensor, mode : Int32) -> Result[Tensor, TensorError] {
  let ndim = tensor.shape.length()
  if mode < 0 || mode >= ndim {
    return Err(
      InvalidMode(
        "unfold mode " +
        mode.to_string() +
        " out of bounds for order " +
        ndim.to_string(),
      ),
    )
  }
  let rows = tensor.shape[mode]
  let cols = tensor.data.length() / rows
  if ndim == 1 {
    return Ok({
      shape: [rows, 1],
      strides: [1, 1],
      data: copy_double_array(tensor.data),
    })
  }
  // Build axis order: [mode, 0, ..., mode-1, mode+1, ..., ndim-1]
  let axes : Array[Int32] = Array::make(ndim, 0)
  axes[0] = mode
  let mut pos = 1
  for i = 0; i < ndim; i = i + 1 {
    if i != mode {
      axes[pos] = i
      pos = pos + 1
    }
  }
  match tensor.permute(axes) {
    Err(e) => Err(e)
    Ok(perm) => perm.reshape([rows, cols])
  }
}

///|
/// Exact inverse of `unfold(tensor, mode)`: refolds a 2-D matrix of shape
/// `[shape[mode], prod(shape) / shape[mode]]` back into an N-D tensor of `shape`.
pub fn fold(
  unfolded : Tensor,
  mode : Int32,
  shape : Array[Int32],
) -> Result[Tensor, TensorError] {
  if unfolded.shape.length() != 2 {
    return Err(
      ShapeMismatch(
        "fold expects a 2-D unfolded matrix, got order " +
        unfolded.shape.length().to_string(),
      ),
    )
  }
  let ndim = shape.length()
  if mode < 0 || mode >= ndim {
    return Err(
      InvalidMode(
        "fold mode " +
        mode.to_string() +
        " out of bounds for target order " +
        ndim.to_string(),
      ),
    )
  }
  match compute_strides_and_size(shape) {
    Err(e) => Err(e)
    Ok((_, total)) => {
      let expected_rows = shape[mode]
      let expected_cols = total / expected_rows
      if unfolded.shape[0] != expected_rows ||
        unfolded.shape[1] != expected_cols {
        return Err(
          ShapeMismatch(
            "Unfolded matrix shape " +
            format_shape(unfolded.shape) +
            " does not match mode " +
            mode.to_string() +
            " of target shape " +
            format_shape(shape),
          ),
        )
      }
      if ndim == 1 {
        return unfolded.reshape(shape)
      }
      // Permuted shape was [shape[mode], shape[0], ..., shape[mode-1], shape[mode+1], ...]
      let perm_shape : Array[Int32] = Array::make(ndim, 0)
      let inv_axes : Array[Int32] = Array::make(ndim, 0)
      perm_shape[0] = shape[mode]
      inv_axes[mode] = 0
      let mut pos = 1
      for i = 0; i < ndim; i = i + 1 {
        if i != mode {
          perm_shape[pos] = shape[i]
          inv_axes[i] = pos
          pos = pos + 1
        }
      }
      match unfolded.reshape(perm_shape) {
        Err(e) => Err(e)
        Ok(reshaped) => reshaped.permute(inv_axes)
      }
    }
  }
}

///|
/// Standard 2-D matrix multiplication `A * B`.
pub fn matmul(a : Tensor, b : Tensor) -> Result[Tensor, TensorError] {
  if a.shape.length() != 2 || b.shape.length() != 2 {
    return Err(
      ShapeMismatch(
        "matmul requires two 2-D tensors, got orders " +
        a.shape.length().to_string() +
        " and " +
        b.shape.length().to_string(),
      ),
    )
  }
  let m = a.shape[0]
  let k = a.shape[1]
  let k2 = b.shape[0]
  let n = b.shape[1]
  if k != k2 {
    return Err(
      ShapeMismatch(
        "matmul inner dimensions mismatch: " +
        format_shape(a.shape) +
        " vs " +
        format_shape(b.shape),
      ),
    )
  }
  let out : Array[Double] = Array::make(m * n, 0.0)
  for i = 0; i < m; i = i + 1 {
    let a_row = i * k
    let o_row = i * n
    for p = 0; p < k; p = p + 1 {
      let a_ip = a.data[a_row + p]
      if a_ip != 0.0 {
        let b_row = p * n
        for j = 0; j < n; j = j + 1 {
          out[o_row + j] = out[o_row + j] + a_ip * b.data[b_row + j]
        }
      }
    }
  }
  for idx = 0; idx < out.length(); idx = idx + 1 {
    if !is_finite(out[idx]) {
      return Err(NonFiniteValue("Overflow in matmul"))
    }
  }
  Ok({ shape: [m, n], strides: [n, 1], data: out, })
}

///|
/// Computes `A^T * B` for 2-D matrices `A (m x p)` and `B (m x q)` -> `(p x q)`.
pub fn matmul_at_b(a : Tensor, b : Tensor) -> Result[Tensor, TensorError] {
  match a.transpose_2d() {
    Err(e) => Err(e)
    Ok(at) => matmul(at, b)
  }
}

///|
/// Computes `A * B^T` for 2-D matrices `A (m x k)` and `B (n x k)` -> `(m x n)`.
pub fn matmul_a_bt(a : Tensor, b : Tensor) -> Result[Tensor, TensorError] {
  match b.transpose_2d() {
    Err(e) => Err(e)
    Ok(bt) => matmul(a, bt)
  }
}

///|
/// Exact `n`-mode product `X x_mode M`.
/// - If `M` is 2-D `(J, I_mode)`, replaces mode `mode` size `I_mode` with `J`.
/// - If `M` is 1-D `(I_mode,)` and `X.ndim() > 1`, contracts out mode `mode`.
/// - If `M` is 1-D `(I_0,)` and `X.ndim() == 1`, returns a 1-element `[1]` tensor containing the dot product.
pub fn mode_dot(
  tensor : Tensor,
  matrix_or_vector : Tensor,
  mode : Int32,
) -> Result[Tensor, TensorError] {
  let ndim = tensor.shape.length()
  if mode < 0 || mode >= ndim {
    return Err(
      InvalidMode(
        "mode_dot mode " +
        mode.to_string() +
        " out of bounds for order " +
        ndim.to_string(),
      ),
    )
  }
  let mv_ndim = matrix_or_vector.shape.length()
  if mv_ndim == 2 {
    let j_dim = matrix_or_vector.shape[0]
    let i_dim = matrix_or_vector.shape[1]
    if i_dim != tensor.shape[mode] {
      return Err(
        ShapeMismatch(
          "mode_dot matrix columns (" +
          i_dim.to_string() +
          ") must match tensor mode " +
          mode.to_string() +
          " size (" +
          tensor.shape[mode].to_string() +
          ")",
        ),
      )
    }
    match unfold(tensor, mode) {
      Err(e) => Err(e)
      Ok(unf) =>
        match matmul(matrix_or_vector, unf) {
          Err(e) => Err(e)
          Ok(prod) => {
            let new_shape = copy_int_array(tensor.shape)
            new_shape[mode] = j_dim
            fold(prod, mode, new_shape)
          }
        }
    }
  } else if mv_ndim == 1 {
    let i_dim = matrix_or_vector.shape[0]
    if i_dim != tensor.shape[mode] {
      return Err(
        ShapeMismatch(
          "mode_dot vector length (" +
          i_dim.to_string() +
          ") must match tensor mode " +
          mode.to_string() +
          " size (" +
          tensor.shape[mode].to_string() +
          ")",
        ),
      )
    }
    match matrix_or_vector.reshape([1, i_dim]) {
      Err(e) => Err(e)
      Ok(row_mat) =>
        match unfold(tensor, mode) {
          Err(e) => Err(e)
          Ok(unf) =>
            match matmul(row_mat, unf) {
              Err(e) => Err(e)
              Ok(prod) =>
                if ndim == 1 {
                  prod.reshape([1])
                } else {
                  let new_shape : Array[Int32] = Array::make(ndim - 1, 0)
                  let mut p = 0
                  for m = 0; m < ndim; m = m + 1 {
                    if m != mode {
                      new_shape[p] = tensor.shape[m]
                      p = p + 1
                    }
                  }
                  prod.reshape(new_shape)
                }
            }
        }
    }
  } else {
    Err(
      ShapeMismatch(
        "mode_dot expects a 1-D vector or 2-D matrix, got order " +
        mv_ndim.to_string(),
      ),
    )
  }
}

///|
/// Chains `mode_dot` over a sequence of `(matrix, mode)` pairs.
/// When `transpose` is `true`, each 2-D matrix is transposed before contraction.
pub fn multi_mode_dot(
  tensor : Tensor,
  matrices : Array[Tensor],
  modes : Array[Int32],
  transpose : Bool,
) -> Result[Tensor, TensorError] {
  if matrices.length() != modes.length() {
    return Err(
      InvalidParameter(
        "multi_mode_dot requires matrices.length() == modes.length()",
      ),
    )
  }
  let mut cur = tensor
  for i = 0; i < matrices.length(); i = i + 1 {
    let mat_res = if transpose && matrices[i].shape.length() == 2 {
      matrices[i].transpose_2d()
    } else {
      Ok(matrices[i])
    }
    match mat_res {
      Err(e) => return Err(e)
      Ok(m) =>
        match mode_dot(cur, m, modes[i]) {
          Err(e) => return Err(e)
          Ok(next) => cur = next
        }
    }
  }
  Ok(cur)
}

///|
/// Exact Kronecker product `A_0 (x) A_1 (x) ... (x) A_{k-1}` of 2-D matrices.
pub fn kronecker(matrices : Array[Tensor]) -> Result[Tensor, TensorError] {
  if matrices.length() == 0 {
    return Err(InvalidParameter("kronecker requires at least one 2-D matrix"))
  }
  for idx = 0; idx < matrices.length(); idx = idx + 1 {
    if matrices[idx].shape.length() != 2 {
      return Err(
        ShapeMismatch(
          "kronecker expects all inputs to be 2-D matrices, index " +
          idx.to_string() +
          " has order " +
          matrices[idx].shape.length().to_string(),
        ),
      )
    }
  }
  let mut acc = matrices[0].copy()
  for idx = 1; idx < matrices.length(); idx = idx + 1 {
    let b = matrices[idx]
    let r1 = acc.shape[0]
    let c1 = acc.shape[1]
    let r2 = b.shape[0]
    let c2 = b.shape[1]
    let out_r64 = r1.to_int64() * r2.to_int64()
    let out_c64 = c1.to_int64() * c2.to_int64()
    if out_r64 > max_tensor_elements.to_int64() ||
      out_c64 > max_tensor_elements.to_int64() ||
      out_r64 * out_c64 > max_tensor_elements.to_int64() {
      return Err(InvalidDimension("kronecker output exceeds max tensor size"))
    }
    let out_r = out_r64.to_int()
    let out_c = out_c64.to_int()
    let out : Array[Double] = Array::make(out_r * out_c, 0.0)
    for i1 = 0; i1 < r1; i1 = i1 + 1 {
      for j1 = 0; j1 < c1; j1 = j1 + 1 {
        let a_val = acc.data[i1 * c1 + j1]
        for i2 = 0; i2 < r2; i2 = i2 + 1 {
          let row = (i1 * r2 + i2) * out_c + j1 * c2
          let b_row = i2 * c2
          for j2 = 0; j2 < c2; j2 = j2 + 1 {
            let prod = a_val * b.data[b_row + j2]
            if !is_finite(prod) {
              return Err(NonFiniteValue("Overflow in kronecker"))
            }
            out[row + j2] = prod
          }
        }
      }
    }
    acc = { shape: [out_r, out_c], strides: [out_c, 1], data: out, }
  }
  Ok(acc)
}

///|
/// Exact column-wise Khatri-Rao product of 2-D matrices sharing the same number of columns `R`.
/// Pass `skip_matrix >= 0` to omit one factor (matching `tl.tenalg.khatri_rao(..., skip_matrix=...)`),
/// or `skip_matrix = -1` to include all matrices.
pub fn khatri_rao(
  matrices : Array[Tensor],
  skip_matrix : Int32,
) -> Result[Tensor, TensorError] {
  if skip_matrix < -1 || skip_matrix >= matrices.length() {
    return Err(
      InvalidMode(
        "khatri_rao skip_matrix " +
        skip_matrix.to_string() +
        " out of bounds (expected -1 or 0.." +
        (matrices.length() - 1).to_string() +
        ")",
      ),
    )
  }
  let kept : Array[Tensor] = []
  for i = 0; i < matrices.length(); i = i + 1 {
    if i != skip_matrix {
      kept.push(matrices[i])
    }
  }
  if kept.length() == 0 {
    return Err(
      InvalidParameter("khatri_rao requires at least one non-skipped matrix"),
    )
  }
  if kept[0].shape.length() != 2 {
    return Err(ShapeMismatch("khatri_rao inputs must be 2-D matrices"))
  }
  let rank = kept[0].shape[1]
  for i = 1; i < kept.length(); i = i + 1 {
    if kept[i].shape.length() != 2 {
      return Err(ShapeMismatch("khatri_rao inputs must be 2-D matrices"))
    }
    if kept[i].shape[1] != rank {
      return Err(
        ShapeMismatch(
          "khatri_rao matrices must have identical column count (rank), got " +
          rank.to_string() +
          " and " +
          kept[i].shape[1].to_string(),
        ),
      )
    }
  }
  let mut acc = kept[0].copy()
  for idx = 1; idx < kept.length(); idx = idx + 1 {
    let b = kept[idx]
    let r1 = acc.shape[0]
    let r2 = b.shape[0]
    let out_r64 = r1.to_int64() * r2.to_int64()
    if out_r64 > max_tensor_elements.to_int64() ||
      out_r64 * rank.to_int64() > max_tensor_elements.to_int64() {
      return Err(InvalidDimension("khatri_rao output exceeds max tensor size"))
    }
    let out_r = out_r64.to_int()
    let out : Array[Double] = Array::make(out_r * rank, 0.0)
    for i1 = 0; i1 < r1; i1 = i1 + 1 {
      let a_off = i1 * rank
      for i2 = 0; i2 < r2; i2 = i2 + 1 {
        let b_off = i2 * rank
        let o_off = (i1 * r2 + i2) * rank
        for r = 0; r < rank; r = r + 1 {
          let prod = acc.data[a_off + r] * b.data[b_off + r]
          if !is_finite(prod) {
            return Err(NonFiniteValue("Overflow in khatri_rao"))
          }
          out[o_off + r] = prod
        }
      }
    }
    acc = { shape: [out_r, rank], strides: [rank, 1], data: out, }
  }
  Ok(acc)
}

///|
/// Matricized Tensor Times Khatri-Rao Product (MTTKRP) for mode `mode`:
/// equals `unfold(tensor, mode) * khatri_rao(factors, mode)` of shape `(I_mode, R)`.
/// Computed directly without materializing the full Khatri-Rao product matrix.
pub fn mttkrp(
  tensor : Tensor,
  factors : Array[Tensor],
  mode : Int32,
) -> Result[Tensor, TensorError] {
  let ndim = tensor.shape.length()
  if mode < 0 || mode >= ndim {
    return Err(InvalidMode("mttkrp mode out of bounds"))
  }
  if factors.length() != ndim {
    return Err(
      ShapeMismatch(
        "mttkrp expects " +
        ndim.to_string() +
        " factor matrices, got " +
        factors.length().to_string(),
      ),
    )
  }
  let mut rank = -1
  for m = 0; m < ndim; m = m + 1 {
    let f = factors[m]
    if f.shape.length() != 2 {
      return Err(ShapeMismatch("All factor matrices in mttkrp must be 2-D"))
    }
    if f.shape[0] != tensor.shape[m] {
      return Err(
        ShapeMismatch(
          "Factor " +
          m.to_string() +
          " has " +
          f.shape[0].to_string() +
          " rows, expected " +
          tensor.shape[m].to_string(),
        ),
      )
    }
    if rank < 0 {
      rank = f.shape[1]
    } else if f.shape[1] != rank {
      return Err(ShapeMismatch("All factors in mttkrp must have the same rank"))
    }
  }
  if rank <= 0 {
    return Err(InvalidRank("mttkrp rank must be positive"))
  }
  let out_rows = tensor.shape[mode]
  let out : Array[Double] = Array::make(out_rows * rank, 0.0)
  let total = tensor.data.length()
  let coords : Array[Int32] = Array::make(ndim, 0)
  for flat = 0; flat < total; flat = flat + 1 {
    let x_val = tensor.data[flat]
    if x_val != 0.0 {
      let row_off = coords[mode] * rank
      for r = 0; r < rank; r = r + 1 {
        let mut prod = x_val
        for m = 0; m < ndim; m = m + 1 {
          if m != mode {
            prod = prod * factors[m].data[coords[m] * rank + r]
          }
        }
        out[row_off + r] = out[row_off + r] + prod
      }
    }
    let mut k = ndim - 1
    while k >= 0 {
      coords[k] = coords[k] + 1
      if coords[k] < tensor.shape[k] {
        break
      }
      coords[k] = 0
      k = k - 1
    }
  }
  for idx = 0; idx < out.length(); idx = idx + 1 {
    if !is_finite(out[idx]) {
      return Err(NonFiniteValue("Overflow in mttkrp"))
    }
  }
  Ok({ shape: [out_rows, rank], strides: [rank, 1], data: out, })
}
