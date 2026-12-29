///|
/// Initialization strategy for CP / PARAFAC tensor decompositions.
#derive(Eq, Debug)
pub(all) enum CpInit {
  SvdInit
  DeterministicInit(Int32)
}

///|
/// Configuration for CP / PARAFAC (`parafac_als`) and Non-Negative CP (`non_negative_parafac`).
struct CpConfig {
  rank : Int32
  init : CpInit
  n_iter_max : Int32
  tol : Double
  ridge : Double
  normalize_factors : Bool
}

///|
/// Creates a default CP configuration for the target `rank`.
pub fn CpConfig::new(rank : Int32) -> CpConfig {
  {
    rank,
    init: SvdInit,
    n_iter_max: 200,
    tol: 1.0e-8,
    ridge: 1.0e-12,
    normalize_factors: true,
  }
}

///|
pub fn CpConfig::with_init(self : CpConfig, init : CpInit) -> CpConfig {
  { ..self, init, }
}

///|
pub fn CpConfig::with_max_iter(self : CpConfig, n_iter_max : Int32) -> CpConfig {
  { ..self, n_iter_max, }
}

///|
pub fn CpConfig::with_tol(self : CpConfig, tol : Double) -> CpConfig {
  { ..self, tol, }
}

///|
pub fn CpConfig::with_ridge(self : CpConfig, ridge : Double) -> CpConfig {
  { ..self, ridge, }
}

///|
pub fn CpConfig::with_normalize(
  self : CpConfig,
  normalize_factors : Bool,
) -> CpConfig {
  { ..self, normalize_factors, }
}

///|
pub fn CpConfig::rank(self : CpConfig) -> Int32 {
  self.rank
}

///|
pub fn CpConfig::init(self : CpConfig) -> CpInit {
  self.init
}

///|
pub fn CpConfig::n_iter_max(self : CpConfig) -> Int32 {
  self.n_iter_max
}

///|
pub fn CpConfig::tol(self : CpConfig) -> Double {
  self.tol
}

///|
pub fn CpConfig::ridge(self : CpConfig) -> Double {
  self.ridge
}

///|
pub fn CpConfig::normalize_factors(self : CpConfig) -> Bool {
  self.normalize_factors
}

///|
/// Kruskal (CP / PARAFAC) tensor representation:
/// `X ~= sum_{r=0}^{R-1} weights[r] * (factors[0][:, r] (o) ... (o) factors[N-1][:, r])`.
struct CpTensor {
  weights : Array[Double]
  factors : Array[Tensor]
  shape : Array[Int32]
  rank : Int32
  iterations : Int32
  converged : Bool
  rec_errors : Array[Double]
  final_error : Double
}

///|
/// Constructs a validated `CpTensor` from explicit `weights`, `factors`, and a `claimed_error`.
/// Useful for deserialization, manual construction, and independent audit verification.
pub fn CpTensor::from_parts(
  weights : Array[Double],
  factors : Array[Tensor],
  claimed_error : Double,
) -> Result[CpTensor, TensorError] {
  if validate_finite(claimed_error, "CpTensor claimed_error") is Err(e) {
    return Err(e)
  }
  if factors.length() == 0 {
    return Err(EmptyShape("CpTensor requires at least one factor matrix"))
  }
  let rank = weights.length()
  if rank <= 0 {
    return Err(InvalidRank("CpTensor rank must be positive"))
  }
  for r = 0; r < rank; r = r + 1 {
    if !is_finite(weights[r]) {
      return Err(
        NonFiniteValue("Non-finite CP weight at index " + r.to_string()),
      )
    }
  }
  let shape : Array[Int32] = Array::make(factors.length(), 0)
  let copied_factors : Array[Tensor] = []
  for m = 0; m < factors.length(); m = m + 1 {
    let f = factors[m]
    if f.shape.length() != 2 {
      return Err(
        ShapeMismatch(
          "CP factor " +
          m.to_string() +
          " must be 2-D, got order " +
          f.shape.length().to_string(),
        ),
      )
    }
    if f.shape[1] != rank {
      return Err(
        ShapeMismatch(
          "CP factor " +
          m.to_string() +
          " has " +
          f.shape[1].to_string() +
          " columns, expected rank " +
          rank.to_string(),
        ),
      )
    }
    shape[m] = f.shape[0]
    copied_factors.push(f.copy())
  }
  Ok({
    weights: copy_double_array(weights),
    factors: copied_factors,
    shape,
    rank,
    iterations: 0,
    converged: true,
    rec_errors: [claimed_error],
    final_error: claimed_error,
  })
}

///|
pub fn CpTensor::weights(self : CpTensor) -> Array[Double] {
  copy_double_array(self.weights)
}

///|
pub fn CpTensor::factors(self : CpTensor) -> Array[Tensor] {
  let out : Array[Tensor] = []
  for i = 0; i < self.factors.length(); i = i + 1 {
    out.push(self.factors[i].copy())
  }
  out
}

///|
pub fn CpTensor::shape(self : CpTensor) -> Array[Int32] {
  copy_int_array(self.shape)
}

///|
pub fn CpTensor::rank(self : CpTensor) -> Int32 {
  self.rank
}

///|
pub fn CpTensor::iterations(self : CpTensor) -> Int32 {
  self.iterations
}

///|
pub fn CpTensor::converged(self : CpTensor) -> Bool {
  self.converged
}

///|
pub fn CpTensor::rec_errors(self : CpTensor) -> Array[Double] {
  copy_double_array(self.rec_errors)
}

///|
pub fn CpTensor::final_error(self : CpTensor) -> Double {
  self.final_error
}

///|
/// Total scalar parameter count stored by this CP tensor (`R + R * sum_m I_m`).
pub fn CpTensor::param_count(self : CpTensor) -> Int32 {
  let mut sum_dims = 0
  for i = 0; i < self.shape.length(); i = i + 1 {
    sum_dims = sum_dims + self.shape[i]
  }
  self.rank + self.rank * sum_dims
}

///|
/// Compression ratio `original_elements / cp_param_count`.
pub fn cp_compression_ratio(cp : CpTensor) -> Double {
  let mut total = 1
  for i = 0; i < cp.shape.length(); i = i + 1 {
    total = total * cp.shape[i]
  }
  let params = cp.param_count()
  if params <= 0 {
    0.0
  } else {
    total.to_double() / params.to_double()
  }
}

///|
/// Deterministic SplitMix64 PRNG state for bit-identical initialization across JS, Wasm-GC, and Native.
priv struct SplitMix64 {
  mut state : UInt64
}

///|
fn SplitMix64::new(seed : Int32) -> SplitMix64 {
  let s = seed.to_int64().reinterpret_as_uint64()
  { state: s ^ 0x9E3779B97F4A7C15UL, }
}

///|
fn SplitMix64::next_u64(self : SplitMix64) -> UInt64 {
  self.state = self.state + 0x9E3779B97F4A7C15UL
  let mut z = self.state
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL
  z ^ (z >> 31)
}

///|
/// Returns a deterministic uniform double in `[0.0, 1.0)`.
fn SplitMix64::next_unit(self : SplitMix64) -> Double {
  let u = self.next_u64() >> 11
  u.to_double() * (1.0 / 9007199254740992.0)
}

///|
/// Reconstructs the dense N-D tensor from a `CpTensor`.
pub fn cp_to_tensor(cp : CpTensor) -> Result[Tensor, TensorError] {
  let ndim = cp.factors.length()
  if ndim == 0 {
    return Err(EmptyShape("Cannot reconstruct CP tensor with zero factors"))
  }
  match compute_strides_and_size(cp.shape) {
    Err(e) => Err(e)
    Ok((strides, total)) => {
      let out : Array[Double] = Array::make(total, 0.0)
      let coords : Array[Int32] = Array::make(ndim, 0)
      let rank = cp.rank
      for flat = 0; flat < total; flat = flat + 1 {
        let mut acc = 0.0
        for r = 0; r < rank; r = r + 1 {
          let mut term = cp.weights[r]
          for m = 0; m < ndim; m = m + 1 {
            term = term * cp.factors[m].data[coords[m] * rank + r]
          }
          acc = acc + term
        }
        if !is_finite(acc) {
          return Err(NonFiniteValue("Overflow during cp_to_tensor"))
        }
        out[flat] = acc
        let mut k = ndim - 1
        while k >= 0 {
          coords[k] = coords[k] + 1
          if coords[k] < cp.shape[k] {
            break
          }
          coords[k] = 0
          k = k - 1
        }
      }
      Ok({ shape: copy_int_array(cp.shape), strides, data: out, })
    }
  }
}

///|
/// Normalizes every factor column to unit L2 norm, absorbs column norms into `weights`,
/// canonicalizes factor column signs (modes `1..N-1` have positive dominant entry),
/// and sorts components in descending order of `|weights[r]|`.
pub fn cp_normalize(cp : CpTensor) -> Result[CpTensor, TensorError] {
  let ndim = cp.factors.length()
  let rank = cp.rank
  let weights = copy_double_array(cp.weights)
  let factors : Array[Tensor] = []
  for m = 0; m < ndim; m = m + 1 {
    factors.push(cp.factors[m].copy())
  }
  for r = 0; r < rank; r = r + 1 {
    let mut w = weights[r]
    for m = 0; m < ndim; m = m + 1 {
      let rows = factors[m].shape[0]
      let mut sum_sq = 0.0
      for i = 0; i < rows; i = i + 1 {
        let v = factors[m].data[i * rank + r]
        sum_sq = sum_sq + v * v
      }
      let col_norm = sum_sq.sqrt()
      if col_norm > 0.0 {
        w = w * col_norm
        let inv = 1.0 / col_norm
        // Canonical sign on modes > 0 (and mode 0 if w < 0 handled via weight)
        let mut best_i = 0
        let mut best_abs = -1.0
        for i = 0; i < rows; i = i + 1 {
          let av = factors[m].data[i * rank + r].abs()
          if av > best_abs {
            best_abs = av
            best_i = i
          }
        }
        let flip = factors[m].data[best_i * rank + r] < 0.0
        let sgn = if flip { -1.0 } else { 1.0 }
        if flip {
          w = -w
        }
        for i = 0; i < rows; i = i + 1 {
          factors[m].data[i * rank + r] = factors[m].data[i * rank + r] *
            inv *
            sgn
        }
      } else {
        w = 0.0
      }
    }
    weights[r] = w
  }
  // Sort components by descending |weights[r]|
  let order : Array[Int32] = Array::make(rank, 0)
  for r = 0; r < rank; r = r + 1 {
    order[r] = r
  }
  for i = 0; i < rank; i = i + 1 {
    let mut best = i
    for j = i + 1; j < rank; j = j + 1 {
      if weights[order[j]].abs() > weights[order[best]].abs() {
        best = j
      }
    }
    if best != i {
      let tmp = order[i]
      order[i] = order[best]
      order[best] = tmp
    }
  }
  let sorted_w : Array[Double] = Array::make(rank, 0.0)
  for r = 0; r < rank; r = r + 1 {
    sorted_w[r] = weights[order[r]]
  }
  let sorted_factors : Array[Tensor] = []
  for m = 0; m < ndim; m = m + 1 {
    let rows = factors[m].shape[0]
    let fdata : Array[Double] = Array::make(rows * rank, 0.0)
    for r = 0; r < rank; r = r + 1 {
      let src = order[r]
      for i = 0; i < rows; i = i + 1 {
        fdata[i * rank + r] = factors[m].data[i * rank + src]
      }
    }
    sorted_factors.push({
      shape: [rows, rank],
      strides: [rank, 1],
      data: fdata,
    })
  }
  Ok({
    weights: sorted_w,
    factors: sorted_factors,
    shape: copy_int_array(cp.shape),
    rank,
    iterations: cp.iterations,
    converged: cp.converged,
    rec_errors: copy_double_array(cp.rec_errors),
    final_error: cp.final_error,
  })
}

///|
fn validate_cp_config(config : CpConfig) -> Result[Unit, TensorError] {
  if config.rank <= 0 {
    return Err(
      InvalidRank("CP rank must be positive, got " + config.rank.to_string()),
    )
  }
  if config.n_iter_max <= 0 {
    return Err(
      InvalidParameter(
        "n_iter_max must be positive, got " + config.n_iter_max.to_string(),
      ),
    )
  }
  if !is_finite(config.tol) || config.tol < 0.0 {
    return Err(InvalidParameter("tol must be finite and non-negative"))
  }
  if !is_finite(config.ridge) || config.ridge < 0.0 {
    return Err(InvalidParameter("ridge must be finite and non-negative"))
  }
  Ok(())
}

///|
/// Computes the Hadamard product of factor Gramians `V = *_{k != skip_mode} (A_k^T A_k)`.
fn cp_hadamard_gram(
  factors : Array[Tensor],
  skip_mode : Int32,
  rank : Int32,
) -> Result[Tensor, TensorError] {
  let v_data : Array[Double] = Array::make(rank * rank, 1.0)
  for m = 0; m < factors.length(); m = m + 1 {
    if m == skip_mode {
      continue
    }
    match matmul_at_b(factors[m], factors[m]) {
      Err(e) => return Err(e)
      Ok(gram) =>
        for idx = 0; idx < rank * rank; idx = idx + 1 {
          v_data[idx] = v_data[idx] * gram.data[idx]
        }
    }
  }
  Ok({ shape: [rank, rank], strides: [rank, 1], data: v_data, })
}

///|
/// Exact binary exponentiation `base^exp` for non-negative integer `exp`.
fn pow_int_ieee(base : Double, exp : Int32) -> Double {
  let mut result = 1.0
  let mut b = base
  let mut e = exp
  while e > 0 {
    if (e & 1) == 1 {
      result = result * b
    }
    e = e >> 1
    if e > 0 {
      b = b * b
    }
  }
  result
}

///|
/// Computes the positive `n`-th root of `x > 0` using only IEEE-754 exact
/// operations (`+`, `*`, `/`, `sqrt`, and exact power-of-2 scaling) so results
/// are bit-identical across JS (V8), Wasm-GC, and Native (glibc/MSVC) libm.
fn nth_root(x : Double, n : Int32) -> Double {
  if x <= 0.0 || n <= 1 {
    return x
  }
  if n == 2 {
    return x.sqrt()
  }
  // Exact power-of-2 range reduction: x = m * 2^e2 with m in [1, 2)
  let mut m = x
  let mut e2 = 0
  while m >= 2.0 {
    m = m * 0.5
    e2 = e2 + 1
  }
  while m < 1.0 {
    m = m * 2.0
    e2 = e2 - 1
  }
  // Split e2 = q * n + rem with rem in [0, n - 1]
  let mut q = e2 / n
  let mut rem = e2 - q * n
  if rem < 0 {
    rem = rem + n
    q = q - 1
  }
  // scaled = m * 2^rem is in [1, 2^n), so its n-th root lies strictly in [1, 2)
  let mut scaled = m
  for _i = 0; _i < rem; _i = _i + 1 {
    scaled = scaled * 2.0
  }
  let nf = n.to_double()
  let nm1 = n - 1
  let nf_m1 = nm1.to_double()
  let mut y = 1.5
  for _iter = 0; _iter < 28; _iter = _iter + 1 {
    let y_nm1 = pow_int_ieee(y, nm1)
    let next_y = (nf_m1 * y + scaled / y_nm1) / nf
    if next_y == y {
      break
    }
    y = next_y
  }
  while q > 0 {
    y = y * 2.0
    q = q - 1
  }
  while q < 0 {
    y = y * 0.5
    q = q + 1
  }
  y
}

///|
/// Rebalances column norms symmetrically across all factor matrices to prevent
/// intermediate overflow/underflow during ALS/HALS iterations.
fn rebalance_factors(factors : Array[Tensor], rank : Int32) -> Unit {
  let ndim = factors.length()
  if ndim <= 1 {
    return
  }
  for r = 0; r < rank; r = r + 1 {
    let mut prod_norm = 1.0
    let col_norms : Array[Double] = Array::make(ndim, 0.0)
    let mut zero_found = false
    for m = 0; m < ndim; m = m + 1 {
      let rows = factors[m].shape[0]
      let mut sum_sq = 0.0
      for i = 0; i < rows; i = i + 1 {
        let v = factors[m].data[i * rank + r]
        sum_sq = sum_sq + v * v
      }
      let nrm = sum_sq.sqrt()
      col_norms[m] = nrm
      if nrm <= 1.0e-30 {
        zero_found = true
      } else {
        prod_norm = prod_norm * nrm
      }
    }
    if !zero_found && prod_norm > 0.0 {
      let target = nth_root(prod_norm, ndim)
      for m = 0; m < ndim; m = m + 1 {
        let scale = target / col_norms[m]
        let rows = factors[m].shape[0]
        for i = 0; i < rows; i = i + 1 {
          factors[m].data[i * rank + r] = factors[m].data[i * rank + r] * scale
        }
      }
    }
  }
}

///|
fn init_cp_factors(
  tensor : Tensor,
  config : CpConfig,
  non_negative : Bool,
) -> Result[Array[Tensor], TensorError] {
  let ndim = tensor.shape.length()
  let rank = config.rank
  let factors : Array[Tensor] = []
  let tensor_norm = tensor.frobenius_norm()
  let base_scale = if tensor_norm > 0.0 {
    nth_root(tensor_norm / tensor.size().to_double().sqrt(), ndim)
  } else {
    1.0
  }
  let safe_scale = if base_scale > 1.0e-6 { base_scale } else { 1.0 }
  match config.init {
    DeterministicInit(seed) => {
      let rng = SplitMix64::new(seed)
      for m = 0; m < ndim; m = m + 1 {
        let rows = tensor.shape[m]
        let data : Array[Double] = Array::make(rows * rank, 0.0)
        for i = 0; i < rows * rank; i = i + 1 {
          let u = rng.next_unit()
          data[i] = if non_negative {
            (0.1 + 0.9 * u) * safe_scale
          } else {
            (2.0 * u - 1.0) * safe_scale
          }
        }
        factors.push({ shape: [rows, rank], strides: [rank, 1], data, })
      }
      Ok(factors)
    }
    SvdInit => {
      let rng = SplitMix64::new(20261229)
      for m = 0; m < ndim; m = m + 1 {
        let rows = tensor.shape[m]
        match unfold(tensor, m) {
          Err(e) => return Err(e)
          Ok(unf) =>
            match svd_thin(unf) {
              Err(e) => return Err(e)
              Ok(svd) => {
                let avail = svd.u.shape[1]
                let data : Array[Double] = Array::make(rows * rank, 0.0)
                for r = 0; r < rank; r = r + 1 {
                  if r < avail {
                    for i = 0; i < rows; i = i + 1 {
                      let v = svd.u.data[i * avail + r]
                      data[i * rank + r] = if non_negative {
                        v.abs() * safe_scale + 1.0e-3 * safe_scale
                      } else {
                        v
                      }
                    }
                  } else {
                    for i = 0; i < rows; i = i + 1 {
                      let u = rng.next_unit()
                      data[i * rank + r] = if non_negative {
                        (0.1 + 0.9 * u) * safe_scale
                      } else {
                        (2.0 * u - 1.0) * 0.5
                      }
                    }
                  }
                }
                factors.push({ shape: [rows, rank], strides: [rank, 1], data, })
              }
            }
        }
      }
      Ok(factors)
    }
  }
}

///|
/// Computes CP / PARAFAC tensor decomposition via Alternating Least Squares (ALS).
pub fn parafac_als(
  tensor : Tensor,
  config : CpConfig,
) -> Result[CpTensor, TensorError] {
  if validate_cp_config(config) is Err(e) {
    return Err(e)
  }
  let ndim = tensor.shape.length()
  let rank = config.rank
  let x_norm = tensor.frobenius_norm()
  if x_norm == 0.0 {
    let zero_factors : Array[Tensor] = []
    for m = 0; m < ndim; m = m + 1 {
      let rows = tensor.shape[m]
      let fdata : Array[Double] = Array::make(rows * rank, 0.0)
      for r = 0; r < rank; r = r + 1 {
        fdata[r % rows * rank + r] = 1.0
      }
      zero_factors.push({
        shape: [rows, rank],
        strides: [rank, 1],
        data: fdata,
      })
    }
    return Ok({
      weights: Array::make(rank, 0.0),
      factors: zero_factors,
      shape: copy_int_array(tensor.shape),
      rank,
      iterations: 0,
      converged: true,
      rec_errors: [0.0],
      final_error: 0.0,
    })
  }
  if ndim == 1 {
    let rows = tensor.shape[0]
    let fdata : Array[Double] = Array::make(rows * rank, 0.0)
    for i = 0; i < rows; i = i + 1 {
      fdata[i * rank] = tensor.data[i]
    }
    let w : Array[Double] = Array::make(rank, 0.0)
    w[0] = 1.0
    let raw_cp : CpTensor = {
      weights: w,
      factors: [{ shape: [rows, rank], strides: [rank, 1], data: fdata, }],
      shape: copy_int_array(tensor.shape),
      rank,
      iterations: 1,
      converged: true,
      rec_errors: [0.0],
      final_error: 0.0,
    }
    return if config.normalize_factors {
      cp_normalize(raw_cp)
    } else {
      Ok(raw_cp)
    }
  }
  match init_cp_factors(tensor, config, false) {
    Err(e) => Err(e)
    Ok(factors) => {
      let ones_w : Array[Double] = Array::make(rank, 1.0)
      let rec_errors : Array[Double] = []
      let mut converged = false
      let mut iters = 0
      let mut prev_err = 1.0e300
      for iter = 0; iter < config.n_iter_max; iter = iter + 1 {
        iters = iter + 1
        for m = 0; m < ndim; m = m + 1 {
          match cp_hadamard_gram(factors, m, rank) {
            Err(e) => return Err(e)
            Ok(gram) =>
              match mttkrp(tensor, factors, m) {
                Err(e) => return Err(e)
                Ok(rhs_mat) =>
                  match rhs_mat.transpose_2d() {
                    Err(e) => return Err(e)
                    Ok(rhs_t) =>
                      match
                        solve_regularized_or_pinv(gram, rhs_t, config.ridge) {
                        Err(e) => return Err(e)
                        Ok(sol_t) =>
                          match sol_t.transpose_2d() {
                            Err(e) => return Err(e)
                            Ok(new_f) => factors[m] = new_f
                          }
                      }
                  }
              }
          }
        }
        rebalance_factors(factors, rank)
        let cur_cp : CpTensor = {
          weights: ones_w,
          factors,
          shape: copy_int_array(tensor.shape),
          rank,
          iterations: iters,
          converged: false,
          rec_errors,
          final_error: 0.0,
        }
        match cp_to_tensor(cur_cp) {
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
                  let ref_scale = if prev_err > 1.0e-12 {
                    prev_err
                  } else {
                    1.0e-12
                  }
                  if delta / ref_scale <= config.tol && delta <= config.tol {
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
      let raw_cp : CpTensor = {
        weights: ones_w,
        factors,
        shape: copy_int_array(tensor.shape),
        rank,
        iterations: iters,
        converged,
        rec_errors,
        final_error: prev_err,
      }
      let final_cp_res = if config.normalize_factors {
        cp_normalize(raw_cp)
      } else {
        Ok(raw_cp)
      }
      match final_cp_res {
        Err(e) => Err(e)
        Ok(cp_norm) =>
          match cp_to_tensor(cp_norm) {
            Err(e) => Err(e)
            Ok(recon) =>
              match tensor.relative_error(recon) {
                Err(e) => Err(e)
                Ok(exact_err) => Ok({ ..cp_norm, final_error: exact_err, })
              }
          }
      }
    }
  }
}

///|
/// Computes Non-Negative CP / PARAFAC decomposition via Hierarchical Alternating Least Squares (HALS).
/// Fails closed if the input tensor contains any negative scalar entry.
/// Guarantees non-negative weights and non-negative factor matrices.
pub fn non_negative_parafac(
  tensor : Tensor,
  config : CpConfig,
) -> Result[CpTensor, TensorError] {
  if validate_cp_config(config) is Err(e) {
    return Err(e)
  }
  if tensor.min_value() < 0.0 {
    return Err(
      InvalidParameter(
        "non_negative_parafac requires all tensor entries >= 0.0 (found min=" +
        tensor.min_value().to_string() +
        ")",
      ),
    )
  }
  let ndim = tensor.shape.length()
  let rank = config.rank
  let x_norm = tensor.frobenius_norm()
  if x_norm == 0.0 {
    let zero_factors : Array[Tensor] = []
    for m = 0; m < ndim; m = m + 1 {
      let rows = tensor.shape[m]
      zero_factors.push({
        shape: [rows, rank],
        strides: [rank, 1],
        data: Array::make(rows * rank, 0.0),
      })
    }
    return Ok({
      weights: Array::make(rank, 0.0),
      factors: zero_factors,
      shape: copy_int_array(tensor.shape),
      rank,
      iterations: 0,
      converged: true,
      rec_errors: [0.0],
      final_error: 0.0,
    })
  }
  match init_cp_factors(tensor, config, true) {
    Err(e) => Err(e)
    Ok(factors) => {
      let ones_w : Array[Double] = Array::make(rank, 1.0)
      let rec_errors : Array[Double] = []
      let mut converged = false
      let mut iters = 0
      let mut prev_err = 1.0e300
      let eps_diag = 1.0e-15
      for iter = 0; iter < config.n_iter_max; iter = iter + 1 {
        iters = iter + 1
        for m = 0; m < ndim; m = m + 1 {
          match cp_hadamard_gram(factors, m, rank) {
            Err(e) => return Err(e)
            Ok(gram) =>
              match mttkrp(tensor, factors, m) {
                Err(e) => return Err(e)
                Ok(mtt) => {
                  let rows = tensor.shape[m]
                  let f_cur = factors[m]
                  // Exact HALS rank-1 coordinate descent sweeps with non-negative projection
                  for r = 0; r < rank; r = r + 1 {
                    let denom = gram.data[r * rank + r] + config.ridge
                    if denom > eps_diag {
                      let inv_d = 1.0 / denom
                      for i = 0; i < rows; i = i + 1 {
                        let mut num = mtt.data[i * rank + r]
                        for j = 0; j < rank; j = j + 1 {
                          if j != r {
                            num = num -
                              gram.data[j * rank + r] * f_cur.data[i * rank + j]
                          }
                        }
                        let updated = num * inv_d
                        f_cur.data[i * rank + r] = if updated > 0.0 {
                          updated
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
        rebalance_factors(factors, rank)
        let cur_cp : CpTensor = {
          weights: ones_w,
          factors,
          shape: copy_int_array(tensor.shape),
          rank,
          iterations: iters,
          converged: false,
          rec_errors,
          final_error: 0.0,
        }
        match cp_to_tensor(cur_cp) {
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
                  let ref_scale = if prev_err > 1.0e-12 {
                    prev_err
                  } else {
                    1.0e-12
                  }
                  if delta / ref_scale <= config.tol && delta <= config.tol {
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
      let raw_cp : CpTensor = {
        weights: ones_w,
        factors,
        shape: copy_int_array(tensor.shape),
        rank,
        iterations: iters,
        converged,
        rec_errors,
        final_error: prev_err,
      }
      let final_cp_res = if config.normalize_factors {
        cp_normalize(raw_cp)
      } else {
        Ok(raw_cp)
      }
      match final_cp_res {
        Err(e) => Err(e)
        Ok(cp_norm) =>
          match cp_to_tensor(cp_norm) {
            Err(e) => Err(e)
            Ok(recon) =>
              match tensor.relative_error(recon) {
                Err(e) => Err(e)
                Ok(exact_err) => Ok({ ..cp_norm, final_error: exact_err, })
              }
          }
      }
    }
  }
}

///|
/// Validates a binary observation mask (`0.0` = missing, `1.0` = observed) matching `shape`,
/// returning `(observed_count, observed_frobenius_norm)`. Fails closed on non-binary values
/// or all-missing masks.
fn validate_binary_mask(
  tensor : Tensor,
  mask : Tensor,
) -> Result[(Int32, Double), TensorError] {
  if !shapes_equal(tensor.shape, mask.shape) {
    return Err(
      ShapeMismatch(
        "Mask shape " +
        format_shape(mask.shape) +
        " does not match tensor shape " +
        format_shape(tensor.shape),
      ),
    )
  }
  let mut obs_count = 0
  let mut obs_sq = 0.0
  for i = 0; i < mask.data.length(); i = i + 1 {
    let mv = mask.data[i]
    if mv == 1.0 {
      obs_count = obs_count + 1
      let xv = tensor.data[i]
      obs_sq = obs_sq + xv * xv
    } else if mv != 0.0 {
      return Err(
        InvalidParameter(
          "Mask entries must be strictly binary (0.0 or 1.0), got " +
          mv.to_string() +
          " at flat index " +
          i.to_string(),
        ),
      )
    }
  }
  if obs_count == 0 {
    return Err(
      InvalidParameter("Mask must contain at least one observed entry (1.0)"),
    )
  }
  Ok((obs_count, obs_sq.sqrt()))
}

///|
/// Computes masked relative Frobenius error `||M * (X - X_hat)||_F / ||M * X||_F`.
fn masked_relative_error(
  original : Tensor,
  recon : Tensor,
  mask : Tensor,
  obs_norm : Double,
) -> Double {
  let mut diff_sq = 0.0
  for i = 0; i < mask.data.length(); i = i + 1 {
    if mask.data[i] == 1.0 {
      let d = original.data[i] - recon.data[i]
      diff_sq = diff_sq + d * d
    }
  }
  let diff_norm = diff_sq.sqrt()
  if obs_norm == 0.0 {
    diff_norm
  } else {
    diff_norm / obs_norm
  }
}

///|
/// Computes Missing-Data / Masked CP-ALS Tensor Completion (`tensorly.decomposition.parafac(..., mask=mask)`).
/// `mask` must match `tensor.shape()` with strictly binary entries (`1.0` observed, `0.0` missing).
/// Uses EM-ALS imputation (initializing missing entries with the observed mean and iteratively
/// updating missing entries from the low-rank Kruskal reconstruction).
/// Records exact observed-mask relative error `||M * (X - X_hat)||_F / ||M * X||_F` in `final_error()`.
pub fn parafac_als_masked(
  tensor : Tensor,
  mask : Tensor,
  config : CpConfig,
) -> Result[CpTensor, TensorError] {
  if validate_cp_config(config) is Err(e) {
    return Err(e)
  }
  match validate_binary_mask(tensor, mask) {
    Err(e) => Err(e)
    Ok((obs_count, obs_norm)) => {
      let ndim = tensor.shape.length()
      let rank = config.rank
      if obs_norm == 0.0 {
        let zero_factors : Array[Tensor] = []
        for m = 0; m < ndim; m = m + 1 {
          let rows = tensor.shape[m]
          zero_factors.push({
            shape: [rows, rank],
            strides: [rank, 1],
            data: Array::make(rows * rank, 0.0),
          })
        }
        return Ok({
          weights: Array::make(rank, 0.0),
          factors: zero_factors,
          shape: copy_int_array(tensor.shape),
          rank,
          iterations: 0,
          converged: true,
          rec_errors: [0.0],
          final_error: 0.0,
        })
      }
      // Compute observed mean to initialize unobserved entries without zero-bias
      let mut obs_sum = 0.0
      for i = 0; i < tensor.data.length(); i = i + 1 {
        if mask.data[i] == 1.0 {
          obs_sum = obs_sum + tensor.data[i]
        }
      }
      let obs_mean = obs_sum / obs_count.to_double()
      let filled_data : Array[Double] = Array::make(tensor.data.length(), 0.0)
      for i = 0; i < tensor.data.length(); i = i + 1 {
        filled_data[i] = if mask.data[i] == 1.0 {
          tensor.data[i]
        } else {
          obs_mean
        }
      }
      let mut work_tensor : Tensor = {
        shape: copy_int_array(tensor.shape),
        strides: copy_int_array(tensor.strides),
        data: filled_data,
      }
      match init_cp_factors(work_tensor, config, false) {
        Err(e) => Err(e)
        Ok(factors) => {
          let ones_w : Array[Double] = Array::make(rank, 1.0)
          let rec_errors : Array[Double] = []
          let mut converged = false
          let mut iters = 0
          let mut prev_err = 1.0e300
          for iter = 0; iter < config.n_iter_max; iter = iter + 1 {
            iters = iter + 1
            for m = 0; m < ndim; m = m + 1 {
              match cp_hadamard_gram(factors, m, rank) {
                Err(e) => return Err(e)
                Ok(gram) =>
                  match mttkrp(work_tensor, factors, m) {
                    Err(e) => return Err(e)
                    Ok(mtt) =>
                      match mtt.transpose_2d() {
                        Err(e) => return Err(e)
                        Ok(rhs) =>
                          match
                            solve_regularized_or_pinv(gram, rhs, config.ridge) {
                            Err(e) => return Err(e)
                            Ok(sol_t) =>
                              match sol_t.transpose_2d() {
                                Err(e) => return Err(e)
                                Ok(new_f) => factors[m] = new_f
                              }
                          }
                      }
                  }
              }
            }
            rebalance_factors(factors, rank)
            let cur_cp : CpTensor = {
              weights: ones_w,
              factors,
              shape: copy_int_array(tensor.shape),
              rank,
              iterations: iters,
              converged: false,
              rec_errors,
              final_error: 0.0,
            }
            match cp_to_tensor(cur_cp) {
              Err(e) => return Err(e)
              Ok(recon) => {
                // EM imputation: retain observed entries, impute missing entries from recon
                let next_data : Array[Double] = Array::make(
                  tensor.data.length(),
                  0.0,
                )
                for i = 0; i < tensor.data.length(); i = i + 1 {
                  next_data[i] = if mask.data[i] == 1.0 {
                    tensor.data[i]
                  } else {
                    recon.data[i]
                  }
                }
                work_tensor = {
                  shape: work_tensor.shape,
                  strides: work_tensor.strides,
                  data: next_data,
                }
                let err = masked_relative_error(tensor, recon, mask, obs_norm)
                rec_errors.push(err)
                if err <= config.tol {
                  converged = true
                  prev_err = err
                  break
                }
                if iter > 0 {
                  let delta = (prev_err - err).abs()
                  let ref_s = if prev_err > 1.0e-12 {
                    prev_err
                  } else {
                    1.0e-12
                  }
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
          let raw_cp : CpTensor = {
            weights: ones_w,
            factors,
            shape: copy_int_array(tensor.shape),
            rank,
            iterations: iters,
            converged,
            rec_errors,
            final_error: prev_err,
          }
          let final_cp_res = if config.normalize_factors {
            cp_normalize(raw_cp)
          } else {
            Ok(raw_cp)
          }
          match final_cp_res {
            Err(e) => Err(e)
            Ok(cp_norm) =>
              match cp_to_tensor(cp_norm) {
                Err(e) => Err(e)
                Ok(recon) => {
                  let exact_obs_err = masked_relative_error(
                    tensor, recon, mask, obs_norm,
                  )
                  Ok({ ..cp_norm, final_error: exact_obs_err, })
                }
              }
          }
        }
      }
    }
  }
}
