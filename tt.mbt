///|
/// Tensor-Train (TT / Matrix Product State) representation of an N-D tensor:
/// `cores[k]` has 3-D shape `(ranks[k], shape[k], ranks[k + 1])` with `ranks[0] = ranks[N] = 1`.
struct TtTensor {
  cores : Array[Tensor]
  shape : Array[Int32]
  ranks : Array[Int32]
  final_error : Double
}

///|
/// Constructs a validated `TtTensor` from 3-D TT `cores` and a `claimed_error`.
/// Validates boundary ranks (`r_0 = r_N = 1`), adjacent bond linkage, and finiteness.
pub fn TtTensor::from_parts(
  cores : Array[Tensor],
  claimed_error : Double,
) -> Result[TtTensor, TensorError] {
  if validate_finite(claimed_error, "TtTensor claimed_error") is Err(e) {
    return Err(e)
  }
  let ndim = cores.length()
  if ndim == 0 {
    return Err(EmptyShape("TtTensor requires at least one 3-D core"))
  }
  let shape : Array[Int32] = Array::make(ndim, 0)
  let ranks : Array[Int32] = Array::make(ndim + 1, 0)
  let copied : Array[Tensor] = []
  for k = 0; k < ndim; k = k + 1 {
    let c = cores[k]
    if c.shape.length() != 3 {
      return Err(
        ShapeMismatch(
          "TT core " +
          k.to_string() +
          " must be 3-D (r_k, I_k, r_{k+1}), got order " +
          c.shape.length().to_string(),
        ),
      )
    }
    let r_left = c.shape[0]
    let mode_dim = c.shape[1]
    let r_right = c.shape[2]
    if k == 0 && r_left != 1 {
      return Err(
        InvalidRank("TT boundary rank r_0 must be 1, got " + r_left.to_string()),
      )
    }
    if k > 0 && r_left != ranks[k] {
      return Err(
        ShapeMismatch(
          "TT bond mismatch between core " +
          (k - 1).to_string() +
          " (r_right=" +
          ranks[k].to_string() +
          ") and core " +
          k.to_string() +
          " (r_left=" +
          r_left.to_string() +
          ")",
        ),
      )
    }
    if k == ndim - 1 && r_right != 1 {
      return Err(
        InvalidRank(
          "TT boundary rank r_N must be 1, got " + r_right.to_string(),
        ),
      )
    }
    ranks[k] = r_left
    ranks[k + 1] = r_right
    shape[k] = mode_dim
    copied.push(c.copy())
  }
  Ok({ cores: copied, shape, ranks, final_error: claimed_error, })
}

///|
pub fn TtTensor::cores(self : TtTensor) -> Array[Tensor] {
  let out : Array[Tensor] = []
  for i = 0; i < self.cores.length(); i = i + 1 {
    out.push(self.cores[i].copy())
  }
  out
}

///|
pub fn TtTensor::shape(self : TtTensor) -> Array[Int32] {
  copy_int_array(self.shape)
}

///|
pub fn TtTensor::ranks(self : TtTensor) -> Array[Int32] {
  copy_int_array(self.ranks)
}

///|
pub fn TtTensor::final_error(self : TtTensor) -> Double {
  self.final_error
}

///|
/// Total scalar parameter count stored across all TT cores (`sum_k r_k * I_k * r_{k+1}`).
pub fn TtTensor::param_count(self : TtTensor) -> Int32 {
  let mut total = 0
  for k = 0; k < self.cores.length(); k = k + 1 {
    total = total + self.cores[k].size()
  }
  total
}

///|
/// Compression ratio `original_elements / tt_param_count`.
pub fn tt_compression_ratio(tt : TtTensor) -> Double {
  let mut orig = 1
  for k = 0; k < tt.shape.length(); k = k + 1 {
    orig = orig * tt.shape[k]
  }
  let params = tt.param_count()
  if params <= 0 {
    0.0
  } else {
    orig.to_double() / params.to_double()
  }
}

///|
fn resolve_tt_rank_caps(
  ndim : Int32,
  max_ranks : Array[Int32],
) -> Result[Array[Int32], TensorError] {
  if max_ranks.length() == 0 {
    let caps : Array[Int32] = Array::make(ndim + 1, max_tensor_elements)
    caps[0] = 1
    caps[ndim] = 1
    return Ok(caps)
  }
  if max_ranks.length() != ndim + 1 {
    return Err(
      InvalidRank(
        "TT max_ranks must be empty or have length ndim + 1 (" +
        (ndim + 1).to_string() +
        "), got " +
        max_ranks.length().to_string(),
      ),
    )
  }
  if max_ranks[0] != 1 || max_ranks[ndim] != 1 {
    return Err(
      InvalidRank(
        "TT boundary ranks max_ranks[0] and max_ranks[N] must equal 1",
      ),
    )
  }
  for k = 1; k < ndim; k = k + 1 {
    if max_ranks[k] <= 0 {
      return Err(
        InvalidRank(
          "TT rank cap at bond " +
          k.to_string() +
          " must be positive, got " +
          max_ranks[k].to_string(),
        ),
      )
    }
  }
  Ok(copy_int_array(max_ranks))
}

///|
/// Selects truncated singular value rank `r` in `[1, min(s.length(), cap)]` such that
/// discarded tail squared energy `sum_{j >= r} s_j^2 <= delta^2`.
fn select_tt_svd_rank(
  svals : Array[Double],
  cap : Int32,
  delta : Double,
) -> Int32 {
  let max_r = if svals.length() < cap { svals.length() } else { cap }
  if max_r <= 1 {
    return 1
  }
  if delta <= 0.0 {
    return max_r
  }
  let delta_sq = delta * delta
  // Accumulate tail squared singular values from the end
  let mut tail_sq = 0.0
  let mut idx = svals.length() - 1
  while idx >= 1 {
    let s = svals[idx]
    let next_tail = tail_sq + s * s
    if next_tail <= delta_sq {
      tail_sq = next_tail
      idx = idx - 1
    } else {
      break
    }
  }
  let r_tol = idx + 1
  if r_tol < 1 {
    1
  } else if r_tol > max_r {
    max_r
  } else {
    r_tol
  }
}

///|
/// Exact Oseledets (2011) TT-SVD decomposition (`matrix_product_state`).
/// - Pass `max_ranks = []` for purely tolerance-driven truncation, or length `ndim + 1`
///   with `max_ranks[0] = max_ranks[ndim] = 1`.
/// - When `rel_tol > 0.0` and ranks are not capped below the tolerance rank,
///   guarantees `||X - X_hat||_F <= rel_tol * ||X||_F`.
pub fn tt_svd(
  tensor : Tensor,
  max_ranks : Array[Int32],
  rel_tol : Double,
) -> Result[TtTensor, TensorError] {
  if !is_finite(rel_tol) || rel_tol < 0.0 {
    return Err(InvalidParameter("tt_svd rel_tol must be finite and >= 0.0"))
  }
  let ndim = tensor.shape.length()
  match resolve_tt_rank_caps(ndim, max_ranks) {
    Err(e) => Err(e)
    Ok(caps) => {
      if ndim == 1 {
        let core : Tensor = {
          shape: [1, tensor.shape[0], 1],
          strides: [tensor.shape[0], 1, 1],
          data: copy_double_array(tensor.data),
        }
        return Ok({
          cores: [core],
          shape: copy_int_array(tensor.shape),
          ranks: [1, 1],
          final_error: 0.0,
        })
      }
      let x_norm = tensor.frobenius_norm()
      let delta = if rel_tol > 0.0 {
        rel_tol * x_norm / (ndim - 1).to_double().sqrt()
      } else {
        0.0
      }
      let cores : Array[Tensor] = []
      let ranks : Array[Int32] = Array::make(ndim + 1, 1)
      let mut cur_data = copy_double_array(tensor.data)
      let mut r_prev = 1
      let mut remaining = tensor.data.length()
      for k = 0; k < ndim - 1; k = k + 1 {
        let mode_dim = tensor.shape[k]
        let rows = r_prev * mode_dim
        let cols = remaining / mode_dim
        let mat : Tensor = {
          shape: [rows, cols],
          strides: [cols, 1],
          data: cur_data,
        }
        match svd_thin(mat) {
          Err(e) => return Err(e)
          Ok(svd) => {
            let r_next = select_tt_svd_rank(
              svd.singular_values,
              caps[k + 1],
              delta,
            )
            ranks[k + 1] = r_next
            let full_k = svd.singular_values.length()
            let core_data : Array[Double] = Array::make(rows * r_next, 0.0)
            for r = 0; r < rows; r = r + 1 {
              for c = 0; c < r_next; c = c + 1 {
                core_data[r * r_next + c] = svd.u.data[r * full_k + c]
              }
            }
            cores.push({
              shape: [r_prev, mode_dim, r_next],
              strides: [mode_dim * r_next, r_next, 1],
              data: core_data,
            })
            // Next working matrix: diag(S[0..r_next]) * Vt[0..r_next, :]
            let next_data : Array[Double] = Array::make(r_next * cols, 0.0)
            for r = 0; r < r_next; r = r + 1 {
              let sv = svd.singular_values[r]
              let row_off = r * cols
              for c = 0; c < cols; c = c + 1 {
                next_data[row_off + c] = sv * svd.vt.data[row_off + c]
              }
            }
            cur_data = next_data
            r_prev = r_next
            remaining = cols
          }
        }
      }
      let last_dim = tensor.shape[ndim - 1]
      cores.push({
        shape: [r_prev, last_dim, 1],
        strides: [last_dim, 1, 1],
        data: cur_data,
      })
      let draft : TtTensor = {
        cores,
        shape: copy_int_array(tensor.shape),
        ranks,
        final_error: 0.0,
      }
      match tt_to_tensor(draft) {
        Err(e) => Err(e)
        Ok(recon) =>
          match tensor.relative_error(recon) {
            Err(e) => Err(e)
            Ok(err) => Ok({ ..draft, final_error: err, })
          }
      }
    }
  }
}

///|
/// Reconstructs the dense N-D tensor by sequentially contracting all TT cores.
pub fn tt_to_tensor(tt : TtTensor) -> Result[Tensor, TensorError] {
  let ndim = tt.cores.length()
  if ndim == 0 {
    return Err(EmptyShape("Cannot reconstruct TT tensor with zero cores"))
  }
  let mut acc = tt.cores[0]
  let mut left_prod = tt.shape[0]
  match acc.reshape([left_prod, tt.ranks[1]]) {
    Err(e) => return Err(e)
    Ok(m0) => acc = m0
  }
  for k = 1; k < ndim; k = k + 1 {
    let r_k = tt.ranks[k]
    let mode_dim = tt.shape[k]
    let r_next = tt.ranks[k + 1]
    match tt.cores[k].reshape([r_k, mode_dim * r_next]) {
      Err(e) => return Err(e)
      Ok(ck_mat) =>
        match matmul(acc, ck_mat) {
          Err(e) => return Err(e)
          Ok(prod) => {
            left_prod = left_prod * mode_dim
            match prod.reshape([left_prod, r_next]) {
              Err(e) => return Err(e)
              Ok(next_acc) => acc = next_acc
            }
          }
        }
    }
  }
  acc.reshape(tt.shape)
}

///|
/// Computes exact inner product `<A, B>` directly in Tensor-Train format
/// in `O(sum_k I_k r_k^3)` time WITHOUT expanding the full dense tensor.
pub fn tt_inner(a : TtTensor, b : TtTensor) -> Result[Double, TensorError] {
  if !shapes_equal(a.shape, b.shape) {
    return Err(
      ShapeMismatch(
        "tt_inner requires matching shapes, got " +
        format_shape(a.shape) +
        " and " +
        format_shape(b.shape),
      ),
    )
  }
  let ndim = a.shape.length()
  // Transfer matrix E has shape (r_a, r_b)
  let mut e_rows = 1
  let mut e_cols = 1
  let mut e_data : Array[Double] = [1.0]
  for k = 0; k < ndim; k = k + 1 {
    let core_a = a.cores[k]
    let core_b = b.cores[k]
    let ra_prev = core_a.shape[0]
    let mode_dim = core_a.shape[1]
    let ra_next = core_a.shape[2]
    let rb_prev = core_b.shape[0]
    let rb_next = core_b.shape[2]
    if ra_prev != e_rows || rb_prev != e_cols {
      return Err(ShapeMismatch("Internal TT rank mismatch in tt_inner"))
    }
    let next_e : Array[Double] = Array::make(ra_next * rb_next, 0.0)
    // For each slice i in 0..mode_dim:
    // T_i[rb, ra'] = sum_{ra} E[ra, rb] * A_k[ra, i, ra']
    // next_E[ra', rb'] += sum_{rb} T_i[rb, ra'] * B_k[rb, i, rb']
    let tmp : Array[Double] = Array::make(rb_prev * ra_next, 0.0)
    for i = 0; i < mode_dim; i = i + 1 {
      for idx = 0; idx < tmp.length(); idx = idx + 1 {
        tmp[idx] = 0.0
      }
      for ra = 0; ra < ra_prev; ra = ra + 1 {
        let a_slice_off = (ra * mode_dim + i) * ra_next
        let e_row_off = ra * rb_prev
        for rb = 0; rb < rb_prev; rb = rb + 1 {
          let e_val = e_data[e_row_off + rb]
          if e_val != 0.0 {
            let t_row = rb * ra_next
            for ra2 = 0; ra2 < ra_next; ra2 = ra2 + 1 {
              tmp[t_row + ra2] = tmp[t_row + ra2] +
                e_val * core_a.data[a_slice_off + ra2]
            }
          }
        }
      }
      for rb = 0; rb < rb_prev; rb = rb + 1 {
        let b_slice_off = (rb * mode_dim + i) * rb_next
        let t_row = rb * ra_next
        for ra2 = 0; ra2 < ra_next; ra2 = ra2 + 1 {
          let t_val = tmp[t_row + ra2]
          if t_val != 0.0 {
            let n_row = ra2 * rb_next
            for rb2 = 0; rb2 < rb_next; rb2 = rb2 + 1 {
              next_e[n_row + rb2] = next_e[n_row + rb2] +
                t_val * core_b.data[b_slice_off + rb2]
            }
          }
        }
      }
    }
    e_rows = ra_next
    e_cols = rb_next
    e_data = next_e
  }
  validate_finite(e_data[0], "tt_inner result")
}

///|
/// Right-to-left orthogonalization pass on a copy of TT cores.
/// After completion, cores `1..N-1` are right-orthogonal and `||G_0||_F == ||TT||_F`.
fn tt_right_orthogonalize(
  tt : TtTensor,
) -> Result[(Array[Tensor], Array[Int32]), TensorError] {
  let ndim = tt.cores.length()
  let cores : Array[Tensor] = []
  for k = 0; k < ndim; k = k + 1 {
    cores.push(tt.cores[k].copy())
  }
  let ranks = copy_int_array(tt.ranks)
  if ndim <= 1 {
    return Ok((cores, ranks))
  }
  let mut k = ndim - 1
  while k >= 1 {
    let r_k = cores[k].shape[0]
    let mode_dim = cores[k].shape[1]
    let r_next = cores[k].shape[2]
    let right_dim = mode_dim * r_next
    match cores[k].reshape([r_k, right_dim]) {
      Err(e) => return Err(e)
      Ok(ck_mat) =>
        match ck_mat.transpose_2d() {
          Err(e) => return Err(e)
          Ok(ck_t) =>
            // ck_t has shape (right_dim, r_k)
            if right_dim >= r_k {
              match qr_thin(ck_t) {
                Err(e) => return Err(e)
                Ok(qr) =>
                  // ck_t = Q * R => ck_mat = R^T * Q^T
                  match qr.q.transpose_2d() {
                    Err(e) => return Err(e)
                    Ok(qt) =>
                      match qt.reshape([r_k, mode_dim, r_next]) {
                        Err(e) => return Err(e)
                        Ok(new_ck) => {
                          cores[k] = new_ck
                          match qr.r.transpose_2d() {
                            Err(e) => return Err(e)
                            Ok(rt) => {
                              let prev_r = cores[k - 1].shape[0]
                              let prev_i = cores[k - 1].shape[1]
                              match
                                cores[k - 1].reshape([prev_r * prev_i, r_k]) {
                                Err(e) => return Err(e)
                                Ok(prev_mat) =>
                                  match matmul(prev_mat, rt) {
                                    Err(e) => return Err(e)
                                    Ok(merged) =>
                                      match
                                        merged.reshape([prev_r, prev_i, r_k]) {
                                        Err(e) => return Err(e)
                                        Ok(new_prev) => cores[k - 1] = new_prev
                                      }
                                  }
                              }
                            }
                          }
                        }
                      }
                  }
              }
            } else {
              // right_dim < r_k: use thin SVD ck_t = U * S * V^T => ck_mat = (V * S) * U^T
              match svd_thin(ck_t) {
                Err(e) => return Err(e)
                Ok(svd) => {
                  let new_r = right_dim
                  match svd.u.transpose_2d() {
                    Err(e) => return Err(e)
                    Ok(ut) =>
                      match ut.reshape([new_r, mode_dim, r_next]) {
                        Err(e) => return Err(e)
                        Ok(new_ck) => {
                          cores[k] = new_ck
                          ranks[k] = new_r
                          match svd.vt.transpose_2d() {
                            Err(e) => return Err(e)
                            Ok(v_mat) => {
                              // v_scaled = V * diag(S) (shape r_k x new_r)
                              let vs_data : Array[Double] = Array::make(
                                r_k * new_r,
                                0.0,
                              )
                              for row = 0; row < r_k; row = row + 1 {
                                for col = 0; col < new_r; col = col + 1 {
                                  vs_data[row * new_r + col] = v_mat.data[row *
                                    new_r +
                                    col] *
                                    svd.singular_values[col]
                                }
                              }
                              let vs_mat : Tensor = {
                                shape: [r_k, new_r],
                                strides: [new_r, 1],
                                data: vs_data,
                              }
                              let prev_r = cores[k - 1].shape[0]
                              let prev_i = cores[k - 1].shape[1]
                              match
                                cores[k - 1].reshape([prev_r * prev_i, r_k]) {
                                Err(e) => return Err(e)
                                Ok(prev_mat) =>
                                  match matmul(prev_mat, vs_mat) {
                                    Err(e) => return Err(e)
                                    Ok(merged) =>
                                      match
                                        merged.reshape([prev_r, prev_i, new_r]) {
                                        Err(e) => return Err(e)
                                        Ok(new_prev) => cores[k - 1] = new_prev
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
    k = k - 1
  }
  Ok((cores, ranks))
}

///|
/// Computes the exact Frobenius norm `||TT||_F` directly from TT cores via right-to-left
/// orthogonalization WITHOUT expanding the full dense tensor (preserving full 15-digit precision).
pub fn tt_norm(tt : TtTensor) -> Result[Double, TensorError] {
  match tt_right_orthogonalize(tt) {
    Err(e) => Err(e)
    Ok((cores, _)) => Ok(cores[0].frobenius_norm())
  }
}

///|
/// Scales a TT tensor by a finite scalar `factor` directly on core 0 without dense expansion.
pub fn tt_scale(
  tt : TtTensor,
  factor : Double,
) -> Result[TtTensor, TensorError] {
  match tt.cores[0].scale(factor) {
    Err(e) => Err(e)
    Ok(c0) => {
      let cores = tt.cores()
      cores[0] = c0
      Ok({
        cores,
        shape: copy_int_array(tt.shape),
        ranks: copy_int_array(tt.ranks),
        final_error: tt.final_error,
      })
    }
  }
}

///|
/// Exact core-level Tensor-Train addition `A + B` via block-diagonal core concatenation
/// (without expanding to dense tensors).
pub fn tt_add(a : TtTensor, b : TtTensor) -> Result[TtTensor, TensorError] {
  if !shapes_equal(a.shape, b.shape) {
    return Err(
      ShapeMismatch(
        "tt_add requires equal shapes, got " +
        format_shape(a.shape) +
        " and " +
        format_shape(b.shape),
      ),
    )
  }
  let ndim = a.shape.length()
  if ndim == 1 {
    match a.cores[0].add(b.cores[0]) {
      Err(e) => return Err(e)
      Ok(c0) =>
        return Ok({
          cores: [c0],
          shape: copy_int_array(a.shape),
          ranks: [1, 1],
          final_error: 0.0,
        })
    }
  }
  let cores : Array[Tensor] = []
  let ranks : Array[Int32] = Array::make(ndim + 1, 1)
  for k = 0; k < ndim; k = k + 1 {
    let ca = a.cores[k]
    let cb = b.cores[k]
    let ra_l = ca.shape[0]
    let mode_dim = ca.shape[1]
    let ra_r = ca.shape[2]
    let rb_l = cb.shape[0]
    let rb_r = cb.shape[2]
    let out_l = if k == 0 { 1 } else { ra_l + rb_l }
    let out_r = if k == ndim - 1 { 1 } else { ra_r + rb_r }
    ranks[k] = out_l
    ranks[k + 1] = out_r
    let data : Array[Double] = Array::make(out_l * mode_dim * out_r, 0.0)
    // Place A block at (0..ra_l, i, 0..ra_r)
    for l = 0; l < ra_l; l = l + 1 {
      for i = 0; i < mode_dim; i = i + 1 {
        for r = 0; r < ra_r; r = r + 1 {
          data[(l * mode_dim + i) * out_r + r] = ca.data[(l * mode_dim + i) *
            ra_r +
            r]
        }
      }
    }
    // Place B block at (off_l..off_l+rb_l, i, off_r..off_r+rb_r)
    let off_l = if k == 0 { 0 } else { ra_l }
    let off_r = if k == ndim - 1 { 0 } else { ra_r }
    for l = 0; l < rb_l; l = l + 1 {
      for i = 0; i < mode_dim; i = i + 1 {
        for r = 0; r < rb_r; r = r + 1 {
          let dst = ((off_l + l) * mode_dim + i) * out_r + (off_r + r)
          data[dst] = data[dst] + cb.data[(l * mode_dim + i) * rb_r + r]
        }
      }
    }
    cores.push({
      shape: [out_l, mode_dim, out_r],
      strides: [mode_dim * out_r, out_r, 1],
      data,
    })
  }
  Ok({ cores, shape: copy_int_array(a.shape), ranks, final_error: 0.0, })
}

///|
/// Exact core-level relative distance `||A - B||_F / ||A||_F` between two TT tensors
/// computed via TT subtraction and QR orthogonalization without dense expansion.
pub fn tt_relative_distance(
  a : TtTensor,
  b : TtTensor,
) -> Result[Double, TensorError] {
  match tt_scale(b, -1.0) {
    Err(e) => Err(e)
    Ok(neg_b) =>
      match tt_add(a, neg_b) {
        Err(e) => Err(e)
        Ok(diff_tt) =>
          match tt_norm(diff_tt) {
            Err(e) => Err(e)
            Ok(diff_n) =>
              match tt_norm(a) {
                Err(e) => Err(e)
                Ok(a_n) =>
                  if a_n == 0.0 {
                    Ok(diff_n)
                  } else {
                    Ok(diff_n / a_n)
                  }
              }
          }
      }
  }
}

///|
/// Exact Oseledets Algorithm 2 TT-Rounding:
/// right-to-left QR orthogonalization followed by left-to-right truncated SVD compression.
/// Compresses suboptimal TT representations directly in core space without full tensor expansion.
pub fn tt_round(
  tt : TtTensor,
  max_ranks : Array[Int32],
  rel_tol : Double,
) -> Result[TtTensor, TensorError] {
  if !is_finite(rel_tol) || rel_tol < 0.0 {
    return Err(InvalidParameter("tt_round rel_tol must be finite and >= 0.0"))
  }
  let ndim = tt.cores.length()
  match resolve_tt_rank_caps(ndim, max_ranks) {
    Err(e) => Err(e)
    Ok(caps) => {
      if ndim <= 1 {
        return Ok({
          cores: tt.cores(),
          shape: copy_int_array(tt.shape),
          ranks: copy_int_array(tt.ranks),
          final_error: 0.0,
        })
      }
      match tt_right_orthogonalize(tt) {
        Err(e) => Err(e)
        Ok((cores, ranks)) => {
          let norm_tt = cores[0].frobenius_norm()
          let delta = if rel_tol > 0.0 {
            rel_tol * norm_tt / (ndim - 1).to_double().sqrt()
          } else {
            0.0
          }
          for k = 0; k < ndim - 1; k = k + 1 {
            let r_k = cores[k].shape[0]
            let mode_dim = cores[k].shape[1]
            let r_next = cores[k].shape[2]
            match cores[k].reshape([r_k * mode_dim, r_next]) {
              Err(e) => return Err(e)
              Ok(ck_mat) =>
                match svd_thin(ck_mat) {
                  Err(e) => return Err(e)
                  Ok(svd) => {
                    let r_new = select_tt_svd_rank(
                      svd.singular_values,
                      caps[k + 1],
                      delta,
                    )
                    let full_k = svd.singular_values.length()
                    let rows = r_k * mode_dim
                    let u_trunc : Array[Double] = Array::make(rows * r_new, 0.0)
                    for r = 0; r < rows; r = r + 1 {
                      for c = 0; c < r_new; c = c + 1 {
                        u_trunc[r * r_new + c] = svd.u.data[r * full_k + c]
                      }
                    }
                    cores[k] = {
                      shape: [r_k, mode_dim, r_new],
                      strides: [mode_dim * r_new, r_new, 1],
                      data: u_trunc,
                    }
                    ranks[k + 1] = r_new
                    // Build transfer matrix M = diag(S[0..r_new]) * Vt[0..r_new, :] of shape (r_new, r_next)
                    let transfer : Array[Double] = Array::make(
                      r_new * r_next,
                      0.0,
                    )
                    for r = 0; r < r_new; r = r + 1 {
                      let sv = svd.singular_values[r]
                      for c = 0; c < r_next; c = c + 1 {
                        transfer[r * r_next + c] = sv *
                          svd.vt.data[r * r_next + c]
                      }
                    }
                    let transfer_mat : Tensor = {
                      shape: [r_new, r_next],
                      strides: [r_next, 1],
                      data: transfer,
                    }
                    let next_i = cores[k + 1].shape[1]
                    let next_r = cores[k + 1].shape[2]
                    match cores[k + 1].reshape([r_next, next_i * next_r]) {
                      Err(e) => return Err(e)
                      Ok(next_mat) =>
                        match matmul(transfer_mat, next_mat) {
                          Err(e) => return Err(e)
                          Ok(merged) =>
                            match merged.reshape([r_new, next_i, next_r]) {
                              Err(e) => return Err(e)
                              Ok(new_next) => cores[k + 1] = new_next
                            }
                        }
                    }
                  }
                }
            }
          }
          let rounded : TtTensor = {
            cores,
            shape: copy_int_array(tt.shape),
            ranks,
            final_error: 0.0,
          }
          match tt_relative_distance(tt, rounded) {
            Err(e) => Err(e)
            Ok(dist) => Ok({ ..rounded, final_error: dist, })
          }
        }
      }
    }
  }
}
