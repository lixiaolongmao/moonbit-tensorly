///|
/// Configuration for Tucker decomposition (`tucker_hooi`).
struct TuckerConfig {
  ranks : Array[Int32]
  n_iter_max : Int32
  tol : Double
  use_hooi : Bool
}

///|
/// Creates a default Tucker HOOI configuration for the target multilinear `ranks`.
pub fn TuckerConfig::new(ranks : Array[Int32]) -> TuckerConfig {
  {
    ranks: copy_int_array(ranks),
    n_iter_max: 100,
    tol: 1.0e-10,
    use_hooi: true,
  }
}

///|
pub fn TuckerConfig::with_max_iter(
  self : TuckerConfig,
  n_iter_max : Int32,
) -> TuckerConfig {
  { ..self, n_iter_max, }
}

///|
pub fn TuckerConfig::with_tol(
  self : TuckerConfig,
  tol : Double,
) -> TuckerConfig {
  { ..self, tol, }
}

///|
pub fn TuckerConfig::with_hooi(
  self : TuckerConfig,
  use_hooi : Bool,
) -> TuckerConfig {
  { ..self, use_hooi, }
}

///|
pub fn TuckerConfig::ranks(self : TuckerConfig) -> Array[Int32] {
  copy_int_array(self.ranks)
}

///|
pub fn TuckerConfig::n_iter_max(self : TuckerConfig) -> Int32 {
  self.n_iter_max
}

///|
pub fn TuckerConfig::tol(self : TuckerConfig) -> Double {
  self.tol
}

///|
pub fn TuckerConfig::use_hooi(self : TuckerConfig) -> Bool {
  self.use_hooi
}

///|
/// Orthogonal Tucker tensor representation:
/// `X ~= core x_0 factors[0] x_1 factors[1] ... x_{N-1} factors[N-1]`.
struct TuckerTensor {
  core : Tensor
  factors : Array[Tensor]
  original_shape : Array[Int32]
  ranks : Array[Int32]
  iterations : Int32
  converged : Bool
  rec_errors : Array[Double]
  final_error : Double
}

///|
/// Constructs a validated `TuckerTensor` from explicit `core`, `factors`, and `claimed_error`.
/// Useful for deserialization, manual construction, and independent audit verification.
pub fn TuckerTensor::from_parts(
  core : Tensor,
  factors : Array[Tensor],
  claimed_error : Double,
) -> Result[TuckerTensor, TensorError] {
  if validate_finite(claimed_error, "TuckerTensor claimed_error") is Err(e) {
    return Err(e)
  }
  let ndim = core.shape.length()
  if factors.length() != ndim {
    return Err(
      ShapeMismatch(
        "Tucker core order (" +
        ndim.to_string() +
        ") does not match number of factors (" +
        factors.length().to_string() +
        ")",
      ),
    )
  }
  let original_shape : Array[Int32] = Array::make(ndim, 0)
  let ranks : Array[Int32] = Array::make(ndim, 0)
  let copied_factors : Array[Tensor] = []
  for m = 0; m < ndim; m = m + 1 {
    let f = factors[m]
    if f.shape.length() != 2 {
      return Err(
        ShapeMismatch("Tucker factor " + m.to_string() + " must be 2-D"),
      )
    }
    if f.shape[1] != core.shape[m] {
      return Err(
        ShapeMismatch(
          "Tucker factor " +
          m.to_string() +
          " columns (" +
          f.shape[1].to_string() +
          ") must match core dim (" +
          core.shape[m].to_string() +
          ")",
        ),
      )
    }
    original_shape[m] = f.shape[0]
    ranks[m] = f.shape[1]
    copied_factors.push(f.copy())
  }
  Ok({
    core: core.copy(),
    factors: copied_factors,
    original_shape,
    ranks,
    iterations: 0,
    converged: true,
    rec_errors: [claimed_error],
    final_error: claimed_error,
  })
}

///|
pub fn TuckerTensor::core(self : TuckerTensor) -> Tensor {
  self.core.copy()
}

///|
pub fn TuckerTensor::factors(self : TuckerTensor) -> Array[Tensor] {
  let out : Array[Tensor] = []
  for i = 0; i < self.factors.length(); i = i + 1 {
    out.push(self.factors[i].copy())
  }
  out
}

///|
pub fn TuckerTensor::original_shape(self : TuckerTensor) -> Array[Int32] {
  copy_int_array(self.original_shape)
}

///|
pub fn TuckerTensor::ranks(self : TuckerTensor) -> Array[Int32] {
  copy_int_array(self.ranks)
}

///|
pub fn TuckerTensor::iterations(self : TuckerTensor) -> Int32 {
  self.iterations
}

///|
pub fn TuckerTensor::converged(self : TuckerTensor) -> Bool {
  self.converged
}

///|
pub fn TuckerTensor::rec_errors(self : TuckerTensor) -> Array[Double] {
  copy_double_array(self.rec_errors)
}

///|
pub fn TuckerTensor::final_error(self : TuckerTensor) -> Double {
  self.final_error
}

///|
/// Total scalar parameter count stored by this Tucker tensor (`|G| + sum_m I_m * R_m`).
pub fn TuckerTensor::param_count(self : TuckerTensor) -> Int32 {
  let mut total = self.core.size()
  for m = 0; m < self.factors.length(); m = m + 1 {
    total = total + self.factors[m].size()
  }
  total
}

///|
/// Compression ratio `original_elements / tucker_param_count`.
pub fn tucker_compression_ratio(tucker : TuckerTensor) -> Double {
  let mut orig = 1
  for m = 0; m < tucker.original_shape.length(); m = m + 1 {
    orig = orig * tucker.original_shape[m]
  }
  let params = tucker.param_count()
  if params <= 0 {
    0.0
  } else {
    orig.to_double() / params.to_double()
  }
}

///|
/// Reconstructs the dense N-D tensor `core x_0 U_0 x_1 U_1 ... x_{N-1} U_{N-1}`.
pub fn tucker_to_tensor(tucker : TuckerTensor) -> Result[Tensor, TensorError] {
  let ndim = tucker.factors.length()
  let modes : Array[Int32] = Array::make(ndim, 0)
  for m = 0; m < ndim; m = m + 1 {
    modes[m] = m
  }
  multi_mode_dot(tucker.core, tucker.factors, modes, false)
}

///|
/// Extracts `target_rank` orthonormal left singular vectors of an `rows x cols` unfolding matrix,
/// completing the orthonormal basis via re-orthogonalized Modified Gram-Schmidt if `target_rank > cols`.
fn leading_orthonormal_left_basis(
  unfolded : Tensor,
  target_rank : Int32,
) -> Result[Tensor, TensorError] {
  let rows = unfolded.shape[0]
  if target_rank <= 0 || target_rank > rows {
    return Err(
      InvalidRank(
        "Target mode rank " +
        target_rank.to_string() +
        " must be in [1, " +
        rows.to_string() +
        "]",
      ),
    )
  }
  match svd_thin(unfolded) {
    Err(e) => Err(e)
    Ok(svd) => {
      let avail = svd.u.shape[1]
      let take = if target_rank < avail { target_rank } else { avail }
      let u_data : Array[Double] = Array::make(rows * target_rank, 0.0)
      let valid : Array[Bool] = Array::make(target_rank, false)
      for c = 0; c < take; c = c + 1 {
        for r = 0; r < rows; r = r + 1 {
          u_data[r * target_rank + c] = svd.u.data[r * avail + c]
        }
        valid[c] = true
      }
      if take < target_rank {
        complete_orthonormal_columns(u_data, rows, target_rank, valid)
      }
      Ok({
        shape: [rows, target_rank],
        strides: [target_rank, 1],
        data: u_data,
      })
    }
  }
}

///|
fn validate_tucker_ranks(
  tensor : Tensor,
  ranks : Array[Int32],
) -> Result[Unit, TensorError] {
  let ndim = tensor.shape.length()
  if ranks.length() != ndim {
    return Err(
      InvalidRank(
        "Expected " +
        ndim.to_string() +
        " Tucker ranks, got " +
        ranks.length().to_string(),
      ),
    )
  }
  for m = 0; m < ndim; m = m + 1 {
    if ranks[m] <= 0 || ranks[m] > tensor.shape[m] {
      return Err(
        InvalidRank(
          "Tucker rank at mode " +
          m.to_string() +
          " must be in [1, " +
          tensor.shape[m].to_string() +
          "], got " +
          ranks[m].to_string(),
        ),
      )
    }
  }
  Ok(())
}

///|
/// Exact Higher-Order Singular Value Decomposition (HOSVD, De Lathauwer et al. 2000).
/// Produces orthonormal factor matrices `U_m` (`U_m^T U_m = I_{R_m}`) and projected core
/// `G = X x_0 U_0^T ... x_{N-1} U_{N-1}^T`.
pub fn hosvd(
  tensor : Tensor,
  ranks : Array[Int32],
) -> Result[TuckerTensor, TensorError] {
  if validate_tucker_ranks(tensor, ranks) is Err(e) {
    return Err(e)
  }
  let ndim = tensor.shape.length()
  let factors : Array[Tensor] = []
  let all_modes : Array[Int32] = Array::make(ndim, 0)
  for m = 0; m < ndim; m = m + 1 {
    all_modes[m] = m
    match unfold(tensor, m) {
      Err(e) => return Err(e)
      Ok(unf) =>
        match leading_orthonormal_left_basis(unf, ranks[m]) {
          Err(e) => return Err(e)
          Ok(u_m) => factors.push(u_m)
        }
    }
  }
  match multi_mode_dot(tensor, factors, all_modes, true) {
    Err(e) => Err(e)
    Ok(core) => {
      let draft : TuckerTensor = {
        core,
        factors,
        original_shape: copy_int_array(tensor.shape),
        ranks: copy_int_array(ranks),
        iterations: 1,
        converged: true,
        rec_errors: [],
        final_error: 0.0,
      }
      match tucker_to_tensor(draft) {
        Err(e) => Err(e)
        Ok(recon) =>
          match tensor.relative_error(recon) {
            Err(e) => Err(e)
            Ok(err) => Ok({ ..draft, rec_errors: [err], final_error: err, })
          }
      }
    }
  }
}

///|
/// Higher-Order Orthogonal Iteration (HOOI) initialized by exact HOSVD.
/// Monotonically maximizes `||G||_F` (minimizing reconstruction error `||X - X_hat||_F`)
/// subject to orthonormal factor matrices `U_m^T U_m = I_{R_m}`.
pub fn tucker_hooi(
  tensor : Tensor,
  config : TuckerConfig,
) -> Result[TuckerTensor, TensorError] {
  if validate_tucker_ranks(tensor, config.ranks) is Err(e) {
    return Err(e)
  }
  if config.n_iter_max <= 0 {
    return Err(InvalidParameter("tucker_hooi n_iter_max must be positive"))
  }
  if !is_finite(config.tol) || config.tol < 0.0 {
    return Err(
      InvalidParameter("tucker_hooi tol must be finite and non-negative"),
    )
  }
  match hosvd(tensor, config.ranks) {
    Err(e) => Err(e)
    Ok(init) => {
      if !config.use_hooi || tensor.shape.length() <= 1 {
        return Ok(init)
      }
      let ndim = tensor.shape.length()
      let factors = init.factors()
      let mut core = init.core()
      let x_norm = tensor.frobenius_norm()
      let rec_errors : Array[Double] = [init.final_error]
      if x_norm == 0.0 || init.final_error <= config.tol {
        return Ok(init)
      }
      let all_modes : Array[Int32] = Array::make(ndim, 0)
      for m = 0; m < ndim; m = m + 1 {
        all_modes[m] = m
      }
      let mut prev_core_norm = core.frobenius_norm()
      let mut converged = false
      let mut iters = 0
      let mut last_err = init.final_error
      for iter = 0; iter < config.n_iter_max; iter = iter + 1 {
        iters = iter + 1
        for m = 0; m < ndim; m = m + 1 {
          let other_factors : Array[Tensor] = []
          let other_modes : Array[Int32] = []
          for k = 0; k < ndim; k = k + 1 {
            if k != m {
              other_factors.push(factors[k])
              other_modes.push(k)
            }
          }
          match multi_mode_dot(tensor, other_factors, other_modes, true) {
            Err(e) => return Err(e)
            Ok(projected) =>
              match unfold(projected, m) {
                Err(e) => return Err(e)
                Ok(unf) =>
                  match leading_orthonormal_left_basis(unf, config.ranks[m]) {
                    Err(e) => return Err(e)
                    Ok(u_m) => factors[m] = u_m
                  }
              }
          }
        }
        match multi_mode_dot(tensor, factors, all_modes, true) {
          Err(e) => return Err(e)
          Ok(new_core) => {
            core = new_core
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
                    last_err = err
                    let cur_core_norm = core.frobenius_norm()
                    let delta_core = (cur_core_norm - prev_core_norm).abs() /
                      x_norm
                    prev_core_norm = cur_core_norm
                    if err <= config.tol || delta_core <= config.tol {
                      converged = true
                      break
                    }
                  }
                }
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
        final_error: last_err,
      })
    }
  }
}

///|
/// Selects minimal multilinear ranks `R_m` per mode capturing at least `energy_threshold`
/// (in `(0.0, 1.0]`) of mode-wise squared singular-value energy.
pub fn tucker_energy_ranks(
  tensor : Tensor,
  energy_threshold : Double,
) -> Result[Array[Int32], TensorError] {
  if !is_finite(energy_threshold) ||
    energy_threshold <= 0.0 ||
    energy_threshold > 1.0 {
    return Err(
      InvalidParameter(
        "energy_threshold must lie in (0.0, 1.0], got " +
        energy_threshold.to_string(),
      ),
    )
  }
  let ndim = tensor.shape.length()
  let ranks : Array[Int32] = Array::make(ndim, 1)
  for m = 0; m < ndim; m = m + 1 {
    match unfold(tensor, m) {
      Err(e) => return Err(e)
      Ok(unf) =>
        match svd_thin(unf) {
          Err(e) => return Err(e)
          Ok(svd) => {
            let mut total_energy = 0.0
            for i = 0; i < svd.singular_values.length(); i = i + 1 {
              let s = svd.singular_values[i]
              total_energy = total_energy + s * s
            }
            if total_energy == 0.0 {
              ranks[m] = 1
            } else {
              let mut cum = 0.0
              let mut chosen = svd.singular_values.length()
              for i = 0; i < svd.singular_values.length(); i = i + 1 {
                let s = svd.singular_values[i]
                cum = cum + s * s
                if cum / total_energy >= energy_threshold - 1.0e-15 {
                  chosen = i + 1
                  break
                }
              }
              if chosen < 1 {
                chosen = 1
              }
              if chosen > tensor.shape[m] {
                chosen = tensor.shape[m]
              }
              ranks[m] = chosen
            }
          }
        }
    }
  }
  Ok(ranks)
}
