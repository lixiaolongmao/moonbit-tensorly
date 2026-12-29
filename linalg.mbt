///|
/// Result of a thin Singular Value Decomposition `A = U * diag(S) * V^T`.
struct SvdResult {
  u : Tensor
  singular_values : Array[Double]
  vt : Tensor
}

///|
pub fn SvdResult::u(self : SvdResult) -> Tensor {
  self.u.copy()
}

///|
pub fn SvdResult::singular_values(self : SvdResult) -> Array[Double] {
  copy_double_array(self.singular_values)
}

///|
pub fn SvdResult::vt(self : SvdResult) -> Tensor {
  self.vt.copy()
}

///|
/// Result of a thin Householder QR factorization `A = Q * R` (`m >= n`).
struct QrResult {
  q : Tensor
  r : Tensor
}

///|
pub fn QrResult::q(self : QrResult) -> Tensor {
  self.q.copy()
}

///|
pub fn QrResult::r(self : QrResult) -> Tensor {
  self.r.copy()
}

///|
/// Result of a symmetric eigendecomposition `A = V * diag(eigenvalues) * V^T`
/// sorted in descending eigenvalue order.
struct SymEigenResult {
  eigenvalues : Array[Double]
  eigenvectors : Tensor
}

///|
pub fn SymEigenResult::eigenvalues(self : SymEigenResult) -> Array[Double] {
  copy_double_array(self.eigenvalues)
}

///|
pub fn SymEigenResult::eigenvectors(self : SymEigenResult) -> Tensor {
  self.eigenvectors.copy()
}

///|
/// Thin Householder QR decomposition `A = Q * R` for an `m x n` matrix with `m >= n`.
/// Produces orthonormal `Q (m x n)` and upper-triangular `R (n x n)` with non-negative diagonal.
pub fn qr_thin(matrix : Tensor) -> Result[QrResult, TensorError] {
  if matrix.shape.length() != 2 {
    return Err(ShapeMismatch("qr_thin requires a 2-D matrix"))
  }
  let m = matrix.shape[0]
  let n = matrix.shape[1]
  if m < n {
    return Err(
      ShapeMismatch(
        "qr_thin requires rows >= cols, got " + format_shape(matrix.shape),
      ),
    )
  }
  let r_work = copy_double_array(matrix.data)
  let reflectors_v : Array[Array[Double]] = []
  let reflectors_beta : Array[Double] = Array::make(n, 0.0)
  for k = 0; k < n; k = k + 1 {
    let len = m - k
    let v : Array[Double] = Array::make(len, 0.0)
    let mut max_a = 0.0
    for i = 0; i < len; i = i + 1 {
      let val = r_work[(k + i) * n + k]
      v[i] = val
      let av = val.abs()
      if av > max_a {
        max_a = av
      }
    }
    if max_a == 0.0 {
      reflectors_v.push(v)
      reflectors_beta[k] = 0.0
    } else {
      let mut sum_sq = 0.0
      for i = 0; i < len; i = i + 1 {
        let s = v[i] / max_a
        sum_sq = sum_sq + s * s
      }
      let norm_x = max_a * sum_sq.sqrt()
      let alpha = if v[0] >= 0.0 { -norm_x } else { norm_x }
      v[0] = v[0] - alpha
      let mut v_norm_sq = 0.0
      for i = 0; i < len; i = i + 1 {
        v_norm_sq = v_norm_sq + v[i] * v[i]
      }
      if v_norm_sq == 0.0 {
        reflectors_v.push(v)
        reflectors_beta[k] = 0.0
      } else {
        let beta = 2.0 / v_norm_sq
        reflectors_v.push(v)
        reflectors_beta[k] = beta
        // Apply H_k to R[k..m, k..n]
        for j = k; j < n; j = j + 1 {
          let mut dot = 0.0
          for i = 0; i < len; i = i + 1 {
            dot = dot + v[i] * r_work[(k + i) * n + j]
          }
          let scale = beta * dot
          for i = 0; i < len; i = i + 1 {
            r_work[(k + i) * n + j] = r_work[(k + i) * n + j] - scale * v[i]
          }
        }
        r_work[k * n + k] = alpha
        for i = k + 1; i < m; i = i + 1 {
          r_work[i * n + k] = 0.0
        }
      }
    }
  }
  // Backward accumulate thin Q (m x n)
  let q_data : Array[Double] = Array::make(m * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    q_data[i * n + i] = 1.0
  }
  let mut k = n - 1
  while k >= 0 {
    let beta = reflectors_beta[k]
    if beta > 0.0 {
      let v = reflectors_v[k]
      let len = m - k
      for j = k; j < n; j = j + 1 {
        let mut dot = 0.0
        for i = 0; i < len; i = i + 1 {
          dot = dot + v[i] * q_data[(k + i) * n + j]
        }
        let scale = beta * dot
        for i = 0; i < len; i = i + 1 {
          q_data[(k + i) * n + j] = q_data[(k + i) * n + j] - scale * v[i]
        }
      }
    }
    k = k - 1
  }
  // Extract upper n x n of R and enforce non-negative diagonal on R
  let r_thin : Array[Double] = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let flip = r_work[i * n + i] < 0.0
    for j = i; j < n; j = j + 1 {
      let val = r_work[i * n + j]
      r_thin[i * n + j] = if flip { -val } else { val }
    }
    if flip {
      for row = 0; row < m; row = row + 1 {
        q_data[row * n + i] = -q_data[row * n + i]
      }
    }
  }
  Ok({
    q: { shape: [m, n], strides: [n, 1], data: q_data, },
    r: { shape: [n, n], strides: [n, 1], data: r_thin, },
  })
}

///|
/// Cyclic Jacobi symmetric eigensolver (`A = V * diag(eigenvalues) * V^T`).
/// Fails closed if `matrix` is not square or not symmetric within `1e-9 * max(1, ||A||_max)`.
pub fn sym_eigen(matrix : Tensor) -> Result[SymEigenResult, TensorError] {
  if matrix.shape.length() != 2 || matrix.shape[0] != matrix.shape[1] {
    return Err(ShapeMismatch("sym_eigen requires a square 2-D matrix"))
  }
  let n = matrix.shape[0]
  let max_a = matrix.max_abs()
  let sym_tol = 1.0e-9 * (if max_a > 1.0 { max_a } else { 1.0 })
  for i = 0; i < n; i = i + 1 {
    for j = i + 1; j < n; j = j + 1 {
      let diff = (matrix.data[i * n + j] - matrix.data[j * n + i]).abs()
      if diff > sym_tol {
        return Err(
          InvalidParameter(
            "Matrix is not symmetric at (" +
            i.to_string() +
            ", " +
            j.to_string() +
            ")",
          ),
        )
      }
    }
  }
  // Symmetrize working copy
  let a : Array[Double] = Array::make(n * n, 0.0)
  let v : Array[Double] = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    v[i * n + i] = 1.0
    a[i * n + i] = matrix.data[i * n + i]
    for j = i + 1; j < n; j = j + 1 {
      let avg = 0.5 * (matrix.data[i * n + j] + matrix.data[j * n + i])
      a[i * n + j] = avg
      a[j * n + i] = avg
    }
  }
  if max_a > 0.0 {
    let eps = 1.0e-15 * max_a
    let max_sweeps = 80
    for _sweep = 0; _sweep < max_sweeps; _sweep = _sweep + 1 {
      let mut max_off = 0.0
      for p = 0; p < n; p = p + 1 {
        for q = p + 1; q < n; q = q + 1 {
          let apq = a[p * n + q]
          let abs_apq = apq.abs()
          if abs_apq > max_off {
            max_off = abs_apq
          }
          if abs_apq > eps {
            let app = a[p * n + p]
            let aqq = a[q * n + q]
            let tau = (aqq - app) / (2.0 * apq)
            let t = if tau >= 0.0 {
              1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
              -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            }
            let c = 1.0 / (1.0 + t * t).sqrt()
            let s = t * c
            a[p * n + p] = app - t * apq
            a[q * n + q] = aqq + t * apq
            a[p * n + q] = 0.0
            a[q * n + p] = 0.0
            for r = 0; r < n; r = r + 1 {
              if r != p && r != q {
                let arp = a[r * n + p]
                let arq = a[r * n + q]
                let nrp = c * arp - s * arq
                let nrq = s * arp + c * arq
                a[r * n + p] = nrp
                a[p * n + r] = nrp
                a[r * n + q] = nrq
                a[q * n + r] = nrq
              }
            }
            for r = 0; r < n; r = r + 1 {
              let vrp = v[r * n + p]
              let vrq = v[r * n + q]
              v[r * n + p] = c * vrp - s * vrq
              v[r * n + q] = s * vrp + c * vrq
            }
          }
        }
      }
      if max_off <= eps {
        break
      }
    }
  }
  // Sort eigenvalues descending with deterministic selection sort
  let order : Array[Int32] = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    order[i] = i
  }
  for i = 0; i < n; i = i + 1 {
    let mut best = i
    for j = i + 1; j < n; j = j + 1 {
      if a[order[j] * n + order[j]] > a[order[best] * n + order[best]] {
        best = j
      }
    }
    if best != i {
      let tmp = order[i]
      order[i] = order[best]
      order[best] = tmp
    }
  }
  let eigvals : Array[Double] = Array::make(n, 0.0)
  let eigvecs : Array[Double] = Array::make(n * n, 0.0)
  for col = 0; col < n; col = col + 1 {
    let src = order[col]
    eigvals[col] = a[src * n + src]
    let mut max_idx = 0
    let mut max_val = -1.0
    for row = 0; row < n; row = row + 1 {
      let av = v[row * n + src].abs()
      if av > max_val {
        max_val = av
        max_idx = row
      }
    }
    let sign = if v[max_idx * n + src] < 0.0 { -1.0 } else { 1.0 }
    for row = 0; row < n; row = row + 1 {
      eigvecs[row * n + col] = sign * v[row * n + src]
    }
  }
  Ok({
    eigenvalues: eigvals,
    eigenvectors: { shape: [n, n], strides: [n, 1], data: eigvecs, },
  })
}

///|
/// Completes zero-norm columns in an `m x n` (`m >= n`) orthogonal factor matrix `u_data`
/// using Modified Gram-Schmidt with re-orthogonalization so `U^T U = I_n`.
fn complete_orthonormal_columns(
  u_data : Array[Double],
  m : Int32,
  n : Int32,
  valid_cols : Array[Bool],
) -> Unit {
  for col = 0; col < n; col = col + 1 {
    if valid_cols[col] {
      continue
    }
    // Try standard basis vectors e_0, e_1, ..., e_{m-1}
    let mut placed = false
    for basis = 0; basis < m; basis = basis + 1 {
      if placed {
        break
      }
      let cand : Array[Double] = Array::make(m, 0.0)
      cand[basis] = 1.0
      // Two passes of Modified Gram-Schmidt for full machine orthogonality
      for _pass = 0; _pass < 2; _pass = _pass + 1 {
        for prev = 0; prev < n; prev = prev + 1 {
          if valid_cols[prev] {
            let mut dot = 0.0
            for row = 0; row < m; row = row + 1 {
              dot = dot + u_data[row * n + prev] * cand[row]
            }
            for row = 0; row < m; row = row + 1 {
              cand[row] = cand[row] - dot * u_data[row * n + prev]
            }
          }
        }
      }
      let mut norm_sq = 0.0
      for row = 0; row < m; row = row + 1 {
        norm_sq = norm_sq + cand[row] * cand[row]
      }
      if norm_sq > 1.0e-12 {
        let inv_n = 1.0 / norm_sq.sqrt()
        for row = 0; row < m; row = row + 1 {
          u_data[row * n + col] = cand[row] * inv_n
        }
        valid_cols[col] = true
        placed = true
      }
    }
  }
}

///|
/// Core One-Sided Hestenes-Jacobi SVD for `m x n` matrix with `m >= n`.
fn svd_jacobi_tall(
  matrix : Tensor,
) -> Result[(Tensor, Array[Double], Tensor), TensorError] {
  let m = matrix.shape[0]
  let n = matrix.shape[1]
  // Precondition with thin QR when m > 2 * n to reduce work from O(m n^2 sweeps) to O(n^3 sweeps)
  if m > 2 * n {
    match qr_thin(matrix) {
      Err(e) => return Err(e)
      Ok(qr) =>
        match svd_jacobi_tall(qr.r) {
          Err(e) => return Err(e)
          Ok((u_r, svals, v_mat)) =>
            match matmul(qr.q, u_r) {
              Err(e) => return Err(e)
              Ok(u_full) => {
                // Canonicalize signs of U and V
                let u_buf = copy_double_array(u_full.data)
                let v_buf = copy_double_array(v_mat.data)
                for col = 0; col < n; col = col + 1 {
                  let mut best_row = 0
                  let mut best_abs = -1.0
                  for row = 0; row < m; row = row + 1 {
                    let av = u_buf[row * n + col].abs()
                    if av > best_abs {
                      best_abs = av
                      best_row = row
                    }
                  }
                  if u_buf[best_row * n + col] < 0.0 {
                    for row = 0; row < m; row = row + 1 {
                      u_buf[row * n + col] = -u_buf[row * n + col]
                    }
                    for row = 0; row < n; row = row + 1 {
                      v_buf[row * n + col] = -v_buf[row * n + col]
                    }
                  }
                }
                return Ok(
                  (
                    { shape: [m, n], strides: [n, 1], data: u_buf, },
                    svals,
                    { shape: [n, n], strides: [n, 1], data: v_buf, },
                  ),
                )
              }
            }
        }
    }
  }
  let scale = matrix.max_abs()
  if scale == 0.0 {
    let u_zero : Array[Double] = Array::make(m * n, 0.0)
    let v_zero : Array[Double] = Array::make(n * n, 0.0)
    for i = 0; i < n; i = i + 1 {
      u_zero[i * n + i] = 1.0
      v_zero[i * n + i] = 1.0
    }
    return Ok(
      (
        { shape: [m, n], strides: [n, 1], data: u_zero, },
        Array::make(n, 0.0),
        { shape: [n, n], strides: [n, 1], data: v_zero, },
      ),
    )
  }
  let inv_scale = 1.0 / scale
  let w : Array[Double] = Array::make(m * n, 0.0)
  for i = 0; i < m * n; i = i + 1 {
    w[i] = matrix.data[i] * inv_scale
  }
  let v : Array[Double] = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    v[i * n + i] = 1.0
  }
  let max_sweeps = 60
  let tol = 1.0e-15
  for _sweep = 0; _sweep < max_sweeps; _sweep = _sweep + 1 {
    let mut rotated = false
    for p = 0; p < n; p = p + 1 {
      for q = p + 1; q < n; q = q + 1 {
        let mut alpha = 0.0
        let mut beta = 0.0
        let mut gamma = 0.0
        for row = 0; row < m; row = row + 1 {
          let wp = w[row * n + p]
          let wq = w[row * n + q]
          alpha = alpha + wp * wp
          beta = beta + wq * wq
          gamma = gamma + wp * wq
        }
        let denom_scale = (alpha * beta).sqrt()
        if denom_scale > 0.0 && gamma.abs() > tol * denom_scale {
          rotated = true
          let zeta = (beta - alpha) / (2.0 * gamma)
          let t = if zeta >= 0.0 {
            1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
          } else {
            -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
          }
          let c = 1.0 / (1.0 + t * t).sqrt()
          let s = c * t
          for row = 0; row < m; row = row + 1 {
            let wp = w[row * n + p]
            let wq = w[row * n + q]
            w[row * n + p] = c * wp - s * wq
            w[row * n + q] = s * wp + c * wq
          }
          for row = 0; row < n; row = row + 1 {
            let vp = v[row * n + p]
            let vq = v[row * n + q]
            v[row * n + p] = c * vp - s * vq
            v[row * n + q] = s * vp + c * vq
          }
        }
      }
    }
    if !rotated {
      break
    }
  }
  // Compute unscaled column norms
  let norms : Array[Double] = Array::make(n, 0.0)
  for col = 0; col < n; col = col + 1 {
    let mut sum_sq = 0.0
    for row = 0; row < m; row = row + 1 {
      let val = w[row * n + col]
      sum_sq = sum_sq + val * val
    }
    norms[col] = sum_sq.sqrt()
  }
  // Sort columns descending by singular value
  let order : Array[Int32] = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    order[i] = i
  }
  for i = 0; i < n; i = i + 1 {
    let mut best = i
    for j = i + 1; j < n; j = j + 1 {
      if norms[order[j]] > norms[order[best]] {
        best = j
      }
    }
    if best != i {
      let tmp = order[i]
      order[i] = order[best]
      order[best] = tmp
    }
  }
  let svals : Array[Double] = Array::make(n, 0.0)
  let u_out : Array[Double] = Array::make(m * n, 0.0)
  let v_out : Array[Double] = Array::make(n * n, 0.0)
  let valid_cols : Array[Bool] = Array::make(n, false)
  let max_norm = if n > 0 { norms[order[0]] } else { 0.0 }
  let zero_thresh = 1.0e-14 * max_norm
  for col = 0; col < n; col = col + 1 {
    let src = order[col]
    let nrm = norms[src]
    svals[col] = nrm * scale
    for row = 0; row < n; row = row + 1 {
      v_out[row * n + col] = v[row * n + src]
    }
    if nrm > zero_thresh && nrm > 0.0 {
      let inv_n = 1.0 / nrm
      for row = 0; row < m; row = row + 1 {
        u_out[row * n + col] = w[row * n + src] * inv_n
      }
      valid_cols[col] = true
    }
  }
  complete_orthonormal_columns(u_out, m, n, valid_cols)
  // Canonicalize signs of U and V
  for col = 0; col < n; col = col + 1 {
    let mut best_row = 0
    let mut best_abs = -1.0
    for row = 0; row < m; row = row + 1 {
      let av = u_out[row * n + col].abs()
      if av > best_abs {
        best_abs = av
        best_row = row
      }
    }
    if u_out[best_row * n + col] < 0.0 {
      for row = 0; row < m; row = row + 1 {
        u_out[row * n + col] = -u_out[row * n + col]
      }
      for row = 0; row < n; row = row + 1 {
        v_out[row * n + col] = -v_out[row * n + col]
      }
    }
  }
  Ok(
    (
      { shape: [m, n], strides: [n, 1], data: u_out, },
      svals,
      { shape: [n, n], strides: [n, 1], data: v_out, },
    ),
  )
}

///|
/// High-precision thin Singular Value Decomposition `A = U * diag(S) * V^T`
/// for arbitrary `m x n` 2-D matrix (`k = min(m, n)`):
/// `U` has shape `(m, k)`, `singular_values` has length `k` (descending), `V^T` has shape `(k, n)`.
pub fn svd_thin(matrix : Tensor) -> Result[SvdResult, TensorError] {
  if matrix.shape.length() != 2 {
    return Err(ShapeMismatch("svd_thin requires a 2-D matrix"))
  }
  let m = matrix.shape[0]
  let n = matrix.shape[1]
  if m >= n {
    match svd_jacobi_tall(matrix) {
      Err(e) => Err(e)
      Ok((u_mat, svals, v_mat)) =>
        match v_mat.transpose_2d() {
          Err(e) => Err(e)
          Ok(vt) => Ok({ u: u_mat, singular_values: svals, vt, })
        }
    }
  } else {
    match matrix.transpose_2d() {
      Err(e) => Err(e)
      Ok(at) =>
        match svd_jacobi_tall(at) {
          Err(e) => Err(e)
          Ok((v_mat, svals, u_mat)) => {
            // A^T = V * S * U^T => A = U * S * V^T
            // Canonicalize signs of U (and corresponding rows of V^T)
            let k = m
            let u_buf = copy_double_array(u_mat.data)
            let v_buf = copy_double_array(v_mat.data)
            for col = 0; col < k; col = col + 1 {
              let mut best_row = 0
              let mut best_abs = -1.0
              for row = 0; row < m; row = row + 1 {
                let av = u_buf[row * k + col].abs()
                if av > best_abs {
                  best_abs = av
                  best_row = row
                }
              }
              if u_buf[best_row * k + col] < 0.0 {
                for row = 0; row < m; row = row + 1 {
                  u_buf[row * k + col] = -u_buf[row * k + col]
                }
                for row = 0; row < n; row = row + 1 {
                  v_buf[row * k + col] = -v_buf[row * k + col]
                }
              }
            }
            let u_final : Tensor = {
              shape: [m, k],
              strides: [k, 1],
              data: u_buf,
            }
            let v_final : Tensor = {
              shape: [n, k],
              strides: [k, 1],
              data: v_buf,
            }
            match v_final.transpose_2d() {
              Err(e) => Err(e)
              Ok(vt) => Ok({ u: u_final, singular_values: svals, vt, })
            }
          }
        }
    }
  }
}

///|
/// Truncates a thin SVD result to the leading `rank` components (`1 <= rank <= min(m, n)`).
pub fn truncated_svd(
  matrix : Tensor,
  rank : Int32,
) -> Result[SvdResult, TensorError] {
  if matrix.shape.length() != 2 {
    return Err(ShapeMismatch("truncated_svd requires a 2-D matrix"))
  }
  let m = matrix.shape[0]
  let n = matrix.shape[1]
  let max_r = if m < n { m } else { n }
  if rank <= 0 || rank > max_r {
    return Err(
      InvalidRank(
        "truncated_svd rank " +
        rank.to_string() +
        " must be in [1, " +
        max_r.to_string() +
        "]",
      ),
    )
  }
  match svd_thin(matrix) {
    Err(e) => Err(e)
    Ok(full) => {
      if rank == max_r {
        return Ok(full)
      }
      let u_trunc : Array[Double] = Array::make(m * rank, 0.0)
      for row = 0; row < m; row = row + 1 {
        for c = 0; c < rank; c = c + 1 {
          u_trunc[row * rank + c] = full.u.data[row * max_r + c]
        }
      }
      let s_trunc : Array[Double] = Array::make(rank, 0.0)
      for c = 0; c < rank; c = c + 1 {
        s_trunc[c] = full.singular_values[c]
      }
      let vt_trunc : Array[Double] = Array::make(rank * n, 0.0)
      for r = 0; r < rank; r = r + 1 {
        for c = 0; c < n; c = c + 1 {
          vt_trunc[r * n + c] = full.vt.data[r * n + c]
        }
      }
      Ok({
        u: { shape: [m, rank], strides: [rank, 1], data: u_trunc, },
        singular_values: s_trunc,
        vt: { shape: [rank, n], strides: [n, 1], data: vt_trunc, },
      })
    }
  }
}

///|
/// Solves the linear system `A * X = B` for square `A (n x n)` and `B (n x k)`
/// using Gaussian elimination with partial pivoting.
pub fn solve_linear(a : Tensor, b : Tensor) -> Result[Tensor, TensorError] {
  if a.shape.length() != 2 || a.shape[0] != a.shape[1] {
    return Err(ShapeMismatch("solve_linear requires a square 2-D matrix A"))
  }
  if b.shape.length() != 2 || b.shape[0] != a.shape[0] {
    return Err(
      ShapeMismatch("solve_linear requires 2-D matrix B with matching rows"),
    )
  }
  let n = a.shape[0]
  let k = b.shape[1]
  let lu = copy_double_array(a.data)
  let rhs = copy_double_array(b.data)
  let scale = a.max_abs()
  if scale == 0.0 {
    return Err(SingularMatrix("Zero coefficient matrix in solve_linear"))
  }
  let eps = 1.0e-14 * scale
  for col = 0; col < n; col = col + 1 {
    let mut pivot_row = col
    let mut pivot_abs = lu[col * n + col].abs()
    for row = col + 1; row < n; row = row + 1 {
      let av = lu[row * n + col].abs()
      if av > pivot_abs {
        pivot_abs = av
        pivot_row = row
      }
    }
    if pivot_abs <= eps {
      return Err(
        SingularMatrix(
          "Pivot near zero at column " +
          col.to_string() +
          " (" +
          pivot_abs.to_string() +
          ")",
        ),
      )
    }
    if pivot_row != col {
      for j = col; j < n; j = j + 1 {
        let tmp = lu[col * n + j]
        lu[col * n + j] = lu[pivot_row * n + j]
        lu[pivot_row * n + j] = tmp
      }
      for j = 0; j < k; j = j + 1 {
        let tmp = rhs[col * k + j]
        rhs[col * k + j] = rhs[pivot_row * k + j]
        rhs[pivot_row * k + j] = tmp
      }
    }
    let diag = lu[col * n + col]
    for row = col + 1; row < n; row = row + 1 {
      let factor = lu[row * n + col] / diag
      lu[row * n + col] = 0.0
      for j = col + 1; j < n; j = j + 1 {
        lu[row * n + j] = lu[row * n + j] - factor * lu[col * n + j]
      }
      for j = 0; j < k; j = j + 1 {
        rhs[row * k + j] = rhs[row * k + j] - factor * rhs[col * k + j]
      }
    }
  }
  let sol : Array[Double] = Array::make(n * k, 0.0)
  let mut row = n - 1
  while row >= 0 {
    let diag = lu[row * n + row]
    for j = 0; j < k; j = j + 1 {
      let mut sum = rhs[row * k + j]
      for c = row + 1; c < n; c = c + 1 {
        sum = sum - lu[row * n + c] * sol[c * k + j]
      }
      sol[row * k + j] = sum / diag
    }
    row = row - 1
  }
  Ok({ shape: [n, k], strides: [k, 1], data: sol, })
}

///|
/// Solves `(G + ridge * I) * X = B`, falling back to SVD pseudoinverse if `G` is rank-deficient.
/// Fails closed on non-square `G`, mismatched `rhs`, or negative/non-finite `ridge`.
pub fn solve_regularized_or_pinv(
  gram : Tensor,
  rhs : Tensor,
  ridge : Double,
) -> Result[Tensor, TensorError] {
  if gram.shape.length() != 2 || gram.shape[0] != gram.shape[1] {
    return Err(
      ShapeMismatch(
        "solve_regularized_or_pinv requires a square 2-D matrix G, got " +
        format_shape(gram.shape),
      ),
    )
  }
  if rhs.shape.length() != 2 || rhs.shape[0] != gram.shape[0] {
    return Err(
      ShapeMismatch(
        "solve_regularized_or_pinv requires 2-D rhs matching G rows (" +
        gram.shape[0].to_string() +
        "), got " +
        format_shape(rhs.shape),
      ),
    )
  }
  if !is_finite(ridge) || ridge < 0.0 {
    return Err(
      InvalidParameter(
        "solve_regularized_or_pinv ridge must be finite and >= 0.0",
      ),
    )
  }
  let n = gram.shape[0]
  let reg = gram.copy()
  if ridge > 0.0 {
    for i = 0; i < n; i = i + 1 {
      let d = reg.data[i * n + i] + ridge
      if !is_finite(d) {
        return Err(
          NonFiniteValue(
            "Overflow adding ridge to diagonal in solve_regularized_or_pinv",
          ),
        )
      }
      reg.data[i * n + i] = d
    }
  }
  match solve_linear(reg, rhs) {
    Ok(sol) => Ok(sol)
    Err(_) =>
      // Fallback: exact SVD pseudoinverse G^+ * B
      match svd_thin(reg) {
        Err(e) => Err(e)
        Ok(svd) => {
          let s0 = if svd.singular_values.length() > 0 {
            svd.singular_values[0]
          } else {
            0.0
          }
          let cutoff = 1.0e-12 * (if s0 > 1.0 { s0 } else { 1.0 })
          match matmul_at_b(svd.u, rhs) {
            Err(e) => Err(e)
            Ok(ut_b) => {
              let k_cols = ut_b.shape[1]
              let scaled : Array[Double] = Array::make(n * k_cols, 0.0)
              for r = 0; r < n; r = r + 1 {
                let sv = svd.singular_values[r]
                if sv > cutoff {
                  let inv_s = 1.0 / sv
                  for c = 0; c < k_cols; c = c + 1 {
                    scaled[r * k_cols + c] = ut_b.data[r * k_cols + c] * inv_s
                  }
                }
              }
              let scaled_t : Tensor = {
                shape: [n, k_cols],
                strides: [k_cols, 1],
                data: scaled,
              }
              match svd.vt.transpose_2d() {
                Err(e) => Err(e)
                Ok(v_mat) => matmul(v_mat, scaled_t)
              }
            }
          }
        }
      }
  }
}

///|
/// Computes the orthogonality defect `||U^T U - I_k||_F` for an `m x k` matrix `U`.
pub fn orthogonality_defect(u : Tensor) -> Result[Double, TensorError] {
  if u.shape.length() != 2 {
    return Err(ShapeMismatch("orthogonality_defect requires a 2-D matrix"))
  }
  let k = u.shape[1]
  match matmul_at_b(u, u) {
    Err(e) => Err(e)
    Ok(gram) =>
      match Tensor::eye(k) {
        Err(e) => Err(e)
        Ok(eye) =>
          match gram.sub(eye) {
            Err(e) => Err(e)
            Ok(diff) => Ok(diff.frobenius_norm())
          }
      }
  }
}
