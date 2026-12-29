///|
/// General N-D outer product `A (o) B`, producing a tensor of shape `A.shape ++ B.shape`.
pub fn outer_product(a : Tensor, b : Tensor) -> Result[Tensor, TensorError] {
  let out_shape : Array[Int32] = []
  for i = 0; i < a.shape.length(); i = i + 1 {
    out_shape.push(a.shape[i])
  }
  for j = 0; j < b.shape.length(); j = j + 1 {
    out_shape.push(b.shape[j])
  }
  match compute_strides_and_size(out_shape) {
    Err(e) => Err(e)
    Ok((strides, total)) => {
      let n_a = a.data.length()
      let n_b = b.data.length()
      let out : Array[Double] = Array::make(total, 0.0)
      for i = 0; i < n_a; i = i + 1 {
        let av = a.data[i]
        let base = i * n_b
        for j = 0; j < n_b; j = j + 1 {
          let v = av * b.data[j]
          if !is_finite(v) {
            return Err(NonFiniteValue("Overflow in outer_product"))
          }
          out[base + j] = v
        }
      }
      Ok({ shape: out_shape, strides, data: out, })
    }
  }
}

///|
/// General multi-axis tensor contraction matching `numpy.tensordot` / `tensorly.tenalg.tensordot`.
/// Contracts pairs `(axes_a[k], axes_b[k])` in order. If every axis of both tensors is contracted,
/// returns a 1-element `[1]` scalar tensor.
pub fn tensordot(
  a : Tensor,
  b : Tensor,
  axes_a : Array[Int32],
  axes_b : Array[Int32],
) -> Result[Tensor, TensorError] {
  let k_len = axes_a.length()
  if k_len != axes_b.length() {
    return Err(
      InvalidParameter(
        "tensordot axes_a length (" +
        k_len.to_string() +
        ") must equal axes_b length (" +
        axes_b.length().to_string() +
        ")",
      ),
    )
  }
  if k_len == 0 {
    return outer_product(a, b)
  }
  let ndim_a = a.shape.length()
  let ndim_b = b.shape.length()
  let used_a : Array[Bool] = Array::make(ndim_a, false)
  let used_b : Array[Bool] = Array::make(ndim_b, false)
  let mut contract_size : Int64 = 1L
  for k = 0; k < k_len; k = k + 1 {
    let ax_a = axes_a[k]
    let ax_b = axes_b[k]
    if ax_a < 0 || ax_a >= ndim_a {
      return Err(
        InvalidMode(
          "tensordot axis_a " +
          ax_a.to_string() +
          " out of bounds for order " +
          ndim_a.to_string(),
        ),
      )
    }
    if ax_b < 0 || ax_b >= ndim_b {
      return Err(
        InvalidMode(
          "tensordot axis_b " +
          ax_b.to_string() +
          " out of bounds for order " +
          ndim_b.to_string(),
        ),
      )
    }
    if used_a[ax_a] {
      return Err(
        InvalidMode("Duplicate axis " + ax_a.to_string() + " in axes_a"),
      )
    }
    if used_b[ax_b] {
      return Err(
        InvalidMode("Duplicate axis " + ax_b.to_string() + " in axes_b"),
      )
    }
    if a.shape[ax_a] != b.shape[ax_b] {
      return Err(
        ShapeMismatch(
          "tensordot dimension mismatch on pair (" +
          ax_a.to_string() +
          ", " +
          ax_b.to_string() +
          "): " +
          a.shape[ax_a].to_string() +
          " vs " +
          b.shape[ax_b].to_string(),
        ),
      )
    }
    used_a[ax_a] = true
    used_b[ax_b] = true
    contract_size = contract_size * a.shape[ax_a].to_int64()
    if contract_size > max_tensor_elements.to_int64() {
      return Err(
        InvalidDimension("tensordot contracted dimension product overflow"),
      )
    }
  }
  let perm_a : Array[Int32] = []
  let out_shape : Array[Int32] = []
  let mut free_a : Int64 = 1L
  for i = 0; i < ndim_a; i = i + 1 {
    if !used_a[i] {
      perm_a.push(i)
      out_shape.push(a.shape[i])
      free_a = free_a * a.shape[i].to_int64()
    }
  }
  for k = 0; k < k_len; k = k + 1 {
    perm_a.push(axes_a[k])
  }
  let perm_b : Array[Int32] = []
  let mut free_b : Int64 = 1L
  for k = 0; k < k_len; k = k + 1 {
    perm_b.push(axes_b[k])
  }
  for j = 0; j < ndim_b; j = j + 1 {
    if !used_b[j] {
      perm_b.push(j)
      out_shape.push(b.shape[j])
      free_b = free_b * b.shape[j].to_int64()
    }
  }
  let final_shape = if out_shape.length() == 0 { [1] } else { out_shape }
  if compute_strides_and_size(final_shape) is Err(e) {
    return Err(e)
  }
  match a.permute(perm_a) {
    Err(e) => Err(e)
    Ok(pa) =>
      match b.permute(perm_b) {
        Err(e) => Err(e)
        Ok(pb) =>
          match pa.reshape([free_a.to_int(), contract_size.to_int()]) {
            Err(e) => Err(e)
            Ok(ma) =>
              match pb.reshape([contract_size.to_int(), free_b.to_int()]) {
                Err(e) => Err(e)
                Ok(mb) =>
                  match matmul(ma, mb) {
                    Err(e) => Err(e)
                    Ok(prod) => prod.reshape(final_shape)
                  }
              }
          }
      }
  }
}

///|
/// Exact Kruskal (CP) inner product `<A, B>` computed purely in compressed factor space
/// in `O(R_a * R_b * sum_m I_m)` time without materializing dense tensors.
pub fn cp_inner(a : CpTensor, b : CpTensor) -> Result[Double, TensorError] {
  if !shapes_equal(a.shape, b.shape) {
    return Err(
      ShapeMismatch(
        "cp_inner shape mismatch: " +
        format_shape(a.shape) +
        " vs " +
        format_shape(b.shape),
      ),
    )
  }
  let ndim = a.factors.length()
  let ra = a.rank
  let rb = b.rank
  let prod_gram : Array[Double] = Array::make(ra * rb, 1.0)
  for m = 0; m < ndim; m = m + 1 {
    match matmul_at_b(a.factors[m], b.factors[m]) {
      Err(e) => return Err(e)
      Ok(gm) =>
        for idx = 0; idx < ra * rb; idx = idx + 1 {
          prod_gram[idx] = prod_gram[idx] * gm.data[idx]
        }
    }
  }
  let mut acc = 0.0
  for p = 0; p < ra; p = p + 1 {
    let wp = a.weights[p]
    let row_off = p * rb
    for q = 0; q < rb; q = q + 1 {
      acc = acc + wp * b.weights[q] * prod_gram[row_off + q]
    }
  }
  if !is_finite(acc) {
    return Err(NonFiniteValue("Non-finite result in cp_inner"))
  }
  Ok(acc)
}

///|
/// Exact Frobenius norm `||cp||_F` computed purely in Kruskal factor space without dense expansion.
pub fn cp_norm(cp : CpTensor) -> Result[Double, TensorError] {
  match cp_inner(cp, cp) {
    Err(e) => Err(e)
    Ok(sq) => Ok(if sq <= 0.0 { 0.0 } else { sq.sqrt() })
  }
}

///|
/// Contracts a 2-D matrix `M (J, I_mode)` along `mode` directly in compressed CP space
/// (`factors[mode] <- M * factors[mode]`) without forming the dense tensor.
pub fn cp_mode_dot(
  cp : CpTensor,
  matrix : Tensor,
  mode : Int32,
) -> Result[CpTensor, TensorError] {
  let ndim = cp.factors.length()
  if mode < 0 || mode >= ndim {
    return Err(
      InvalidMode(
        "cp_mode_dot mode " +
        mode.to_string() +
        " out of bounds for order " +
        ndim.to_string(),
      ),
    )
  }
  if matrix.shape.length() != 2 {
    return Err(
      ShapeMismatch(
        "cp_mode_dot expects a 2-D matrix, got order " +
        matrix.shape.length().to_string(),
      ),
    )
  }
  match matmul(matrix, cp.factors[mode]) {
    Err(e) => Err(e)
    Ok(new_fm) => {
      let new_factors = cp.factors()
      new_factors[mode] = new_fm
      CpTensor::from_parts(cp.weights(), new_factors, 0.0)
    }
  }
}

///|
/// Normalizes a `CpTensor`, disambiguates column signs deterministically (making the
/// largest-magnitude entry in each non-zero factor column of modes `0..N-2` positive and
/// absorbing sign flips into weights), and sorts components by descending `|weight|`.
pub fn cp_sort_components(cp : CpTensor) -> Result[CpTensor, TensorError] {
  match cp_normalize(cp) {
    Err(e) => Err(e)
    Ok(normed) => {
      let rank = normed.rank
      let ndim = normed.factors.length()
      let weights = copy_double_array(normed.weights)
      let factors = normed.factors()
      // Deterministic sign disambiguation on modes 0..ndim-1
      for r = 0; r < rank; r = r + 1 {
        for m = 0; m < ndim; m = m + 1 {
          let rows = factors[m].shape[0]
          let mut best_abs = 0.0
          let mut best_val = 0.0
          for i = 0; i < rows; i = i + 1 {
            let v = factors[m].data[i * rank + r]
            let av = v.abs()
            if av > best_abs {
              best_abs = av
              best_val = v
            }
          }
          if best_val < 0.0 {
            for i = 0; i < rows; i = i + 1 {
              factors[m].data[i * rank + r] = -factors[m].data[i * rank + r]
            }
            weights[r] = -weights[r]
          }
        }
      }
      // Stable insertion sort indices by descending |weight|
      let order : Array[Int32] = Array::make(rank, 0)
      for r = 0; r < rank; r = r + 1 {
        order[r] = r
      }
      for i = 1; i < rank; i = i + 1 {
        let key = order[i]
        let key_w = weights[key].abs()
        let mut j = i - 1
        while j >= 0 && weights[order[j]].abs() < key_w {
          order[j + 1] = order[j]
          j = j - 1
        }
        order[j + 1] = key
      }
      let sorted_w : Array[Double] = Array::make(rank, 0.0)
      for r = 0; r < rank; r = r + 1 {
        sorted_w[r] = weights[order[r]]
      }
      let sorted_factors : Array[Tensor] = []
      for m = 0; m < ndim; m = m + 1 {
        let rows = factors[m].shape[0]
        let new_data : Array[Double] = Array::make(rows * rank, 0.0)
        for r = 0; r < rank; r = r + 1 {
          let src_col = order[r]
          for i = 0; i < rows; i = i + 1 {
            new_data[i * rank + r] = factors[m].data[i * rank + src_col]
          }
        }
        sorted_factors.push({
          shape: [rows, rank],
          strides: [rank, 1],
          data: new_data,
        })
      }
      Ok({
        weights: sorted_w,
        factors: sorted_factors,
        shape: copy_int_array(normed.shape),
        rank,
        iterations: normed.iterations,
        converged: normed.converged,
        rec_errors: copy_double_array(normed.rec_errors),
        final_error: normed.final_error,
      })
    }
  }
}

///|
/// Exact Tucker inner product `<A, B>` computed purely in compressed core/factor space
/// via `<G_A, G_B x_0 (U_0^T V_0) ... x_{N-1} (U_{N-1}^T V_{N-1})>` without dense expansion.
pub fn tucker_inner(
  a : TuckerTensor,
  b : TuckerTensor,
) -> Result[Double, TensorError] {
  if !shapes_equal(a.original_shape, b.original_shape) {
    return Err(
      ShapeMismatch(
        "tucker_inner shape mismatch: " +
        format_shape(a.original_shape) +
        " vs " +
        format_shape(b.original_shape),
      ),
    )
  }
  let ndim = a.factors.length()
  let overlaps : Array[Tensor] = []
  let modes : Array[Int32] = Array::make(ndim, 0)
  for m = 0; m < ndim; m = m + 1 {
    modes[m] = m
    match matmul_at_b(a.factors[m], b.factors[m]) {
      Err(e) => return Err(e)
      Ok(ov) => overlaps.push(ov)
    }
  }
  match multi_mode_dot(b.core, overlaps, modes, false) {
    Err(e) => Err(e)
    Ok(projected_b) => a.core.inner_product(projected_b)
  }
}

///|
/// Exact Frobenius norm `||tucker||_F` computed purely in Tucker core/factor space without
/// dense materialization. Valid for both orthogonal HOSVD/HOOI and non-orthogonal Non-Negative Tucker.
pub fn tucker_norm(tucker : TuckerTensor) -> Result[Double, TensorError] {
  match tucker_inner(tucker, tucker) {
    Err(e) => Err(e)
    Ok(sq) => Ok(if sq <= 0.0 { 0.0 } else { sq.sqrt() })
  }
}

///|
/// Contracts a 2-D matrix `M (J, I_mode)` along `mode` directly in compressed Tucker space
/// (`factors[mode] <- M * factors[mode]`) without forming the dense tensor.
pub fn tucker_mode_dot(
  tucker : TuckerTensor,
  matrix : Tensor,
  mode : Int32,
) -> Result[TuckerTensor, TensorError] {
  let ndim = tucker.factors.length()
  if mode < 0 || mode >= ndim {
    return Err(
      InvalidMode(
        "tucker_mode_dot mode " +
        mode.to_string() +
        " out of bounds for order " +
        ndim.to_string(),
      ),
    )
  }
  if matrix.shape.length() != 2 {
    return Err(
      ShapeMismatch(
        "tucker_mode_dot expects a 2-D matrix, got order " +
        matrix.shape.length().to_string(),
      ),
    )
  }
  match matmul(matrix, tucker.factors[mode]) {
    Err(e) => Err(e)
    Ok(new_fm) => {
      let new_factors = tucker.factors()
      new_factors[mode] = new_fm
      TuckerTensor::from_parts(tucker.core(), new_factors, 0.0)
    }
  }
}

///|
/// Exact `O(n^3)` Hungarian (Kuhn-Munkres / Jonker-Volgenant potential) algorithm solving the
/// minimum-cost linear assignment problem on an `n x n` cost matrix stored row-major.
/// Returns `row_to_col` of length `n` (0-indexed permutation minimizing `sum_i cost[i, perm[i]]`).
fn hungarian_min_assignment(cost : Array[Double], n : Int32) -> Array[Int32] {
  let inf = 1.0e300
  // 1-indexed potentials u[0..n], v[0..n], matching p[0..n], predecessor way[0..n]
  let u : Array[Double] = Array::make(n + 1, 0.0)
  let v : Array[Double] = Array::make(n + 1, 0.0)
  let p : Array[Int32] = Array::make(n + 1, 0)
  let way : Array[Int32] = Array::make(n + 1, 0)
  for i = 1; i <= n; i = i + 1 {
    p[0] = i
    let mut j0 = 0
    let minv : Array[Double] = Array::make(n + 1, inf)
    let used : Array[Bool] = Array::make(n + 1, false)
    while true {
      used[j0] = true
      let i0 = p[j0]
      let mut delta = inf
      let mut j1 = 0
      for j = 1; j <= n; j = j + 1 {
        if !used[j] {
          let cur = cost[(i0 - 1) * n + (j - 1)] - u[i0] - v[j]
          if cur < minv[j] {
            minv[j] = cur
            way[j] = j0
          }
          if minv[j] < delta {
            delta = minv[j]
            j1 = j
          }
        }
      }
      for j = 0; j <= n; j = j + 1 {
        if used[j] {
          u[p[j]] = u[p[j]] + delta
          v[j] = v[j] - delta
        } else {
          minv[j] = minv[j] - delta
        }
      }
      j0 = j1
      if p[j0] == 0 {
        break
      }
    }
    while true {
      let j1 = way[j0]
      p[j0] = p[j1]
      j0 = j1
      if j0 == 0 {
        break
      }
    }
  }
  let assign : Array[Int32] = Array::make(n, 0)
  for j = 1; j <= n; j = j + 1 {
    if p[j] >= 1 && p[j] <= n {
      assign[p[j] - 1] = j - 1
    }
  }
  assign
}

///|
/// Computes Tucker's Congruence Coefficient (`tensorly.metrics.factors.congruence_coefficient`)
/// between two sets of CP factor matrices of identical shapes `(I_m, R)`.
/// Uses exact `O(R^3)` Hungarian linear sum assignment over the cross-factor cosine product
/// matrix `C_{p, q} = prod_m |<a_m[:, p], b_m[:, q]>| / (||a_m[:, p]|| * ||b_m[:, q]||)`
/// to resolve permutation and scaling ambiguity. Returns `(mean_congruence, best_permutation)`.
pub fn congruence_coefficient(
  factors_a : Array[Tensor],
  factors_b : Array[Tensor],
) -> Result[(Double, Array[Int32]), TensorError] {
  let ndim = factors_a.length()
  if ndim == 0 || ndim != factors_b.length() {
    return Err(
      ShapeMismatch(
        "congruence_coefficient requires non-empty factor lists of equal length",
      ),
    )
  }
  if factors_a[0].shape.length() != 2 || factors_b[0].shape.length() != 2 {
    return Err(
      ShapeMismatch("congruence_coefficient expects 2-D factor matrices"),
    )
  }
  let rank = factors_a[0].shape[1]
  if rank <= 0 {
    return Err(InvalidRank("Factor matrices must have positive rank"))
  }
  for m = 0; m < ndim; m = m + 1 {
    let fa = factors_a[m]
    let fb = factors_b[m]
    if fa.shape.length() != 2 || fb.shape.length() != 2 {
      return Err(
        ShapeMismatch(
          "All factors in congruence_coefficient must be 2-D matrices",
        ),
      )
    }
    if fa.shape[0] != fb.shape[0] || fa.shape[1] != rank || fb.shape[1] != rank {
      return Err(
        ShapeMismatch(
          "Factor shape mismatch at mode " +
          m.to_string() +
          ": " +
          format_shape(fa.shape) +
          " vs " +
          format_shape(fb.shape),
        ),
      )
    }
  }
  let sim : Array[Double] = Array::make(rank * rank, 1.0)
  for m = 0; m < ndim; m = m + 1 {
    let fa = factors_a[m]
    let fb = factors_b[m]
    let rows = fa.shape[0]
    let na : Array[Double] = Array::make(rank, 0.0)
    let nb : Array[Double] = Array::make(rank, 0.0)
    for r = 0; r < rank; r = r + 1 {
      let mut sa = 0.0
      let mut sb = 0.0
      for i = 0; i < rows; i = i + 1 {
        let va = fa.data[i * rank + r]
        let vb = fb.data[i * rank + r]
        sa = sa + va * va
        sb = sb + vb * vb
      }
      na[r] = sa.sqrt()
      nb[r] = sb.sqrt()
    }
    for p = 0; p < rank; p = p + 1 {
      for q = 0; q < rank; q = q + 1 {
        let denom = na[p] * nb[q]
        let cos_pq = if denom > 0.0 {
          let mut dot = 0.0
          for i = 0; i < rows; i = i + 1 {
            dot = dot + fa.data[i * rank + p] * fb.data[i * rank + q]
          }
          let c = dot.abs() / denom
          if c > 1.0 {
            1.0
          } else {
            c
          }
        } else {
          0.0
        }
        sim[p * rank + q] = sim[p * rank + q] * cos_pq
      }
    }
  }
  // Maximize sum_p sim[p, perm[p]] <=> minimize sum_p (1.0 - sim[p, perm[p]])
  let cost : Array[Double] = Array::make(rank * rank, 0.0)
  for idx = 0; idx < rank * rank; idx = idx + 1 {
    cost[idx] = 1.0 - sim[idx]
  }
  let perm = hungarian_min_assignment(cost, rank)
  let mut total_sim = 0.0
  for p = 0; p < rank; p = p + 1 {
    total_sim = total_sim + sim[p * rank + perm[p]]
  }
  Ok((total_sim / rank.to_double(), perm))
}
