///|
/// Configuration for Non-Negative Tucker decomposition (`non_negative_tucker`).
struct NonNegativeTuckerConfig {
  ranks : Array[Int32]
  init : CpInit
  n_iter_max : Int32
  tol : Double
  eps : Double
}

///|
/// Creates a default Non-Negative Tucker configuration for target multilinear `ranks`.
pub fn NonNegativeTuckerConfig::new(
  ranks : Array[Int32],
) -> NonNegativeTuckerConfig {
  {
    ranks: copy_int_array(ranks),
    init: SvdInit,
    n_iter_max: 200,
    tol: 1.0e-7,
    eps: 1.0e-12,
  }
}

///|
pub fn NonNegativeTuckerConfig::with_init(
  self : NonNegativeTuckerConfig,
  init : CpInit,
) -> NonNegativeTuckerConfig {
  { ..self, init, }
}

///|
pub fn NonNegativeTuckerConfig::with_max_iter(
  self : NonNegativeTuckerConfig,
  n_iter_max : Int32,
) -> NonNegativeTuckerConfig {
  { ..self, n_iter_max, }
}

///|
pub fn NonNegativeTuckerConfig::with_tol(
  self : NonNegativeTuckerConfig,
  tol : Double,
) -> NonNegativeTuckerConfig {
  { ..self, tol, }
}

///|
pub fn NonNegativeTuckerConfig::with_eps(
  self : NonNegativeTuckerConfig,
  eps : Double,
) -> NonNegativeTuckerConfig {
  { ..self, eps, }
}

///|
pub fn NonNegativeTuckerConfig::ranks(
  self : NonNegativeTuckerConfig,
) -> Array[Int32] {
  copy_int_array(self.ranks)
}

///|
pub fn NonNegativeTuckerConfig::init(self : NonNegativeTuckerConfig) -> CpInit {
  self.init
}

///|
pub fn NonNegativeTuckerConfig::n_iter_max(
  self : NonNegativeTuckerConfig,
) -> Int32 {
  self.n_iter_max
}

///|
pub fn NonNegativeTuckerConfig::tol(self : NonNegativeTuckerConfig) -> Double {
  self.tol
}

///|
pub fn NonNegativeTuckerConfig::eps(self : NonNegativeTuckerConfig) -> Double {
  self.eps
}

///|
/// Normalizes each non-zero factor column to unit L2 norm and absorbs the positive
/// scale factor into the corresponding mode slice of the non-negative core tensor,
/// preventing floating-point drift while preserving exact reconstruction and `>= 0`.
fn rebalance_ntucker(core : Tensor, factors : Array[Tensor]) -> Unit {
  let ndim = factors.length()
  let core_shape = core.shape
  let core_strides = core.strides
  let core_total = core.data.length()
  for m = 0; m < ndim; m = m + 1 {
    let f = factors[m]
    let rows = f.shape[0]
    let cols = f.shape[1]
    let scales : Array[Double] = Array::make(cols, 1.0)
    for c = 0; c < cols; c = c + 1 {
      let mut sum_sq = 0.0
      for r = 0; r < rows; r = r + 1 {
        let v = f.data[r * cols + c]
        sum_sq = sum_sq + v * v
      }
      let nrm = sum_sq.sqrt()
      if nrm > 1.0e-15 {
        let inv = 1.0 / nrm
        for r = 0; r < rows; r = r + 1 {
          f.data[r * cols + c] = f.data[r * cols + c] * inv
        }
        scales[c] = nrm
      }
    }
    let st_m = core_strides[m]
    let dim_m = core_shape[m]
    for flat = 0; flat < core_total; flat = flat + 1 {
      let idx_m = flat / st_m % dim_m
      core.data[flat] = core.data[flat] * scales[idx_m]
    }
  }
}

///|
/// Computes the spectral radius (largest eigenvalue) of a symmetric positive-semidefinite
/// `k x k` Gram matrix `G = U^T U` via deterministic power iteration (pure IEEE-754).
fn gram_spectral_radius(gram : Tensor) -> Double {
  let k = gram.shape[0]
  if k <= 0 {
    return 1.0
  }
  let mut frob_sq = 0.0
  for i = 0; i < gram.data.length(); i = i + 1 {
    frob_sq = frob_sq + gram.data[i] * gram.data[i]
  }
  if frob_sq <= 1.0e-30 {
    return 1.0e-12
  }
  let inv_s = 1.0 / k.to_double().sqrt()
  let v : Array[Double] = Array::make(k, inv_s)
  let w : Array[Double] = Array::make(k, 0.0)
  let mut lam = frob_sq.sqrt()
  for _it = 0; _it < 16; _it = _it + 1 {
    let mut norm_sq = 0.0
    for i = 0; i < k; i = i + 1 {
      let mut acc = 0.0
      let row_off = i * k
      for j = 0; j < k; j = j + 1 {
        acc = acc + gram.data[row_off + j] * v[j]
      }
      w[i] = acc
      norm_sq = norm_sq + acc * acc
    }
    if norm_sq <= 1.0e-30 {
      break
    }
    let nrm = norm_sq.sqrt()
    lam = nrm
    let inv_n = 1.0 / nrm
    for i = 0; i < k; i = i + 1 {
      v[i] = w[i] * inv_n
    }
  }
  lam * 1.01
}

///|
/// Computes Non-Negative Tucker decomposition (`tensorly.decomposition.non_negative_tucker_hals`)
/// via exact HALS rank-1 coordinate descent for factor matrices and adaptive-restart FISTA
/// projected gradient for the non-negative core tensor (pure IEEE-754, zero `@math.pow`).
/// Fails closed if `tensor` contains any negative scalar entry.
/// Guarantees non-negative core (`core >= 0`) and non-negative factors (`factors[m] >= 0`).
pub fn non_negative_tucker(
  tensor : Tensor,
  config : NonNegativeTuckerConfig,
) -> Result[TuckerTensor, TensorError] {
  if validate_tucker_ranks(tensor, config.ranks) is Err(e) {
    return Err(e)
  }
  if config.n_iter_max <= 0 {
    return Err(
      InvalidParameter("non_negative_tucker n_iter_max must be positive"),
    )
  }
  if !is_finite(config.tol) || config.tol < 0.0 {
    return Err(
      InvalidParameter(
        "non_negative_tucker tol must be finite and non-negative",
      ),
    )
  }
  if !is_finite(config.eps) || config.eps <= 0.0 {
    return Err(
      InvalidParameter("non_negative_tucker eps must be finite and positive"),
    )
  }
  if tensor.min_value() < 0.0 {
    return Err(
      InvalidParameter(
        "non_negative_tucker requires all tensor entries >= 0.0 (found min=" +
        tensor.min_value().to_string() +
        ")",
      ),
    )
  }
  let ndim = tensor.shape.length()
  let x_norm = tensor.frobenius_norm()
  if x_norm == 0.0 {
    match Tensor::zeros(config.ranks) {
      Err(e) => return Err(e)
      Ok(zero_core) => {
        let zf : Array[Tensor] = []
        for m = 0; m < ndim; m = m + 1 {
          let rows = tensor.shape[m]
          let cols = config.ranks[m]
          zf.push({
            shape: [rows, cols],
            strides: [cols, 1],
            data: Array::make(rows * cols, 0.0),
          })
        }
        return Ok({
          core: zero_core,
          factors: zf,
          original_shape: copy_int_array(tensor.shape),
          ranks: copy_int_array(config.ranks),
          iterations: 0,
          converged: true,
          rec_errors: [0.0],
          final_error: 0.0,
        })
      }
    }
  }
  let floor_val = 1.0e-6
  let mut core_opt : Tensor? = None
  let factors : Array[Tensor] = []
  match config.init {
    SvdInit =>
      match hosvd(tensor, config.ranks) {
        Err(e) => return Err(e)
        Ok(h) => {
          let hc = h.core()
          for i = 0; i < hc.data.length(); i = i + 1 {
            let av = hc.data[i].abs()
            hc.data[i] = if av > floor_val { av } else { floor_val }
          }
          core_opt = Some(hc)
          let hf = h.factors()
          for m = 0; m < ndim; m = m + 1 {
            let fm = hf[m]
            for i = 0; i < fm.data.length(); i = i + 1 {
              let av = fm.data[i].abs()
              fm.data[i] = if av > floor_val { av } else { floor_val }
            }
            factors.push(fm)
          }
        }
      }
    DeterministicInit(seed) => {
      let rng = SplitMix64::new(seed)
      let base_s = nth_root(x_norm / tensor.size().to_double().sqrt(), ndim + 1)
      let safe_s = if base_s > 1.0e-4 { base_s } else { 1.0 }
      match compute_strides_and_size(config.ranks) {
        Err(e) => return Err(e)
        Ok((c_strides, c_total)) => {
          let c_data : Array[Double] = Array::make(c_total, 0.0)
          for i = 0; i < c_total; i = i + 1 {
            c_data[i] = (0.1 + 0.9 * rng.next_unit()) * safe_s
          }
          core_opt = Some({
            shape: copy_int_array(config.ranks),
            strides: c_strides,
            data: c_data,
          })
        }
      }
      for m = 0; m < ndim; m = m + 1 {
        let rows = tensor.shape[m]
        let cols = config.ranks[m]
        let f_data : Array[Double] = Array::make(rows * cols, 0.0)
        for i = 0; i < rows * cols; i = i + 1 {
          f_data[i] = (0.1 + 0.9 * rng.next_unit()) * safe_s
        }
        factors.push({ shape: [rows, cols], strides: [cols, 1], data: f_data, })
      }
    }
  }
  let core = match core_opt {
    Some(c) => c
    None =>
      return Err(
        ConvergenceError("Failed to initialize non-negative Tucker core"),
      )
  }
  let all_modes : Array[Int32] = Array::make(ndim, 0)
  for m = 0; m < ndim; m = m + 1 {
    all_modes[m] = m
  }
  let rec_errors : Array[Double] = []
  let mut converged = false
  let mut iters = 0
  let mut prev_err = 1.0e300
  let eps = config.eps
  for iter = 0; iter < config.n_iter_max; iter = iter + 1 {
    iters = iter + 1
    // 1. Exact HALS rank-1 coordinate descent for each factor matrix U_m >= 0
    for m = 0; m < ndim; m = m + 1 {
      let other_factors : Array[Tensor] = []
      let other_grams : Array[Tensor] = []
      let other_modes : Array[Int32] = []
      for k = 0; k < ndim; k = k + 1 {
        if k != m {
          other_factors.push(factors[k])
          other_modes.push(k)
          match matmul_at_b(factors[k], factors[k]) {
            Err(e) => return Err(e)
            Ok(gk) => other_grams.push(gk)
          }
        }
      }
      match multi_mode_dot(tensor, other_factors, other_modes, true) {
        Err(e) => return Err(e)
        Ok(x_proj) =>
          match unfold(x_proj, m) {
            Err(e) => return Err(e)
            Ok(x_proj_m) =>
              match unfold(core, m) {
                Err(e) => return Err(e)
                Ok(g_m) =>
                  match matmul_a_bt(x_proj_m, g_m) {
                    Err(e) => return Err(e)
                    Ok(num) =>
                      match
                        multi_mode_dot(core, other_grams, other_modes, false) {
                        Err(e) => return Err(e)
                        Ok(g_gram) =>
                          match unfold(g_gram, m) {
                            Err(e) => return Err(e)
                            Ok(g_gram_m) =>
                              match matmul_a_bt(g_gram_m, g_m) {
                                Err(e) => return Err(e)
                                Ok(rhs_gram) => {
                                  let fm = factors[m]
                                  let rows = fm.shape[0]
                                  let cols = fm.shape[1]
                                  for _sw = 0; _sw < 2; _sw = _sw + 1 {
                                    for r = 0; r < cols; r = r + 1 {
                                      let denom = rhs_gram.data[r * cols + r] +
                                        eps
                                      if denom > 1.0e-15 {
                                        let inv_d = 1.0 / denom
                                        for i = 0; i < rows; i = i + 1 {
                                          let row_off = i * cols
                                          let mut acc = num.data[row_off + r]
                                          for j = 0; j < cols; j = j + 1 {
                                            if j != r {
                                              acc = acc -
                                                rhs_gram.data[j * cols + r] *
                                                fm.data[row_off + j]
                                            }
                                          }
                                          let upd = acc * inv_d
                                          fm.data[row_off + r] = if upd > 0.0 {
                                            upd
                                          } else {
                                            0.0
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
    }
    // 2. Adaptive-restart FISTA projected gradient update for non-negative core G >= 0
    let all_grams : Array[Tensor] = []
    let mut lip = 1.0
    for m = 0; m < ndim; m = m + 1 {
      match matmul_at_b(factors[m], factors[m]) {
        Err(e) => return Err(e)
        Ok(gm) => {
          lip = lip * gram_spectral_radius(gm)
          all_grams.push(gm)
        }
      }
    }
    let step = 1.0 / (lip + eps)
    match multi_mode_dot(tensor, factors, all_modes, true) {
      Err(e) => return Err(e)
      Ok(c_num) => {
        let c_len = core.data.length()
        let y_data = copy_double_array(core.data)
        let prev_g = copy_double_array(core.data)
        let mut t_fista = 1.0
        for _f_it = 0; _f_it < 12; _f_it = _f_it + 1 {
          let y_tensor : Tensor = {
            shape: core.shape,
            strides: core.strides,
            data: y_data,
          }
          match multi_mode_dot(y_tensor, all_grams, all_modes, false) {
            Err(e) => return Err(e)
            Ok(gy) => {
              let mut restart_dot = 0.0
              let mut step_sq = 0.0
              for idx = 0; idx < c_len; idx = idx + 1 {
                prev_g[idx] = core.data[idx]
                let grad = gy.data[idx] - c_num.data[idx]
                let cand = y_data[idx] - step * grad
                let g_new = if cand > 0.0 { cand } else { 0.0 }
                let diff = g_new - prev_g[idx]
                restart_dot = restart_dot + (y_data[idx] - g_new) * diff
                step_sq = step_sq + diff * diff
                core.data[idx] = g_new
              }
              if step_sq <= 1.0e-28 {
                break
              }
              if restart_dot > 0.0 {
                t_fista = 1.0
                for idx = 0; idx < c_len; idx = idx + 1 {
                  y_data[idx] = core.data[idx]
                }
              } else {
                let t_next = 0.5 *
                  (1.0 + (1.0 + 4.0 * t_fista * t_fista).sqrt())
                let beta = (t_fista - 1.0) / t_next
                for idx = 0; idx < c_len; idx = idx + 1 {
                  y_data[idx] = core.data[idx] +
                    beta * (core.data[idx] - prev_g[idx])
                }
                t_fista = t_next
              }
            }
          }
        }
      }
    }
    rebalance_ntucker(core, factors)
    let draft : TuckerTensor = {
      core,
      factors,
      original_shape: copy_int_array(tensor.shape),
      ranks: copy_int_array(config.ranks),
      iterations: iters,
      converged: false,
      rec_errors,
      final_error: 0.0,
    }
    match tucker_to_tensor(draft) {
      Err(e) => return Err(e)
      Ok(recon) =>
        match tensor.relative_error(recon) {
          Err(e) => return Err(e)
          Ok(err) => {
            rec_errors.push(err)
            if err <= config.tol {
              converged = true
              prev_err = err
              break
            }
            if iter > 0 {
              let delta = (prev_err - err).abs()
              let ref_s = if prev_err > 1.0e-12 { prev_err } else { 1.0e-12 }
              if delta / ref_s <= config.tol && delta <= config.tol {
                converged = true
                prev_err = err
                break
              }
            }
            prev_err = err
          }
        }
    }
  }
  Ok({
    core,
    factors,
    original_shape: copy_int_array(tensor.shape),
    ranks: copy_int_array(config.ranks),
    iterations: iters,
    converged,
    rec_errors,
    final_error: prev_err,
  })
}
