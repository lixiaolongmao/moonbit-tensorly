///|
/// Unified fail-closed error type for all `lixiaolongmao/tensorly` tensor operations,
/// multilinear decompositions, byte/text/JSON parsers, and verification routines.
#derive(Eq, Debug)
pub(all) enum TensorError {
  EmptyShape(String)
  InvalidDimension(String)
  ShapeMismatch(String)
  IndexOutOfBounds(String)
  InvalidMode(String)
  InvalidRank(String)
  InvalidParameter(String)
  NonFiniteValue(String)
  NonPositiveWeight(String)
  ConvergenceError(String)
  ParseError(Int32, String)
  EncodingError(String)
  SizeLimitExceeded(Int32, Int32)
  SingularMatrix(String)
}

///|
/// Returns a stable machine-readable error code string for JSON and CLI reporting.
pub fn TensorError::code(self : TensorError) -> String {
  match self {
    EmptyShape(_) => "EMPTY_SHAPE"
    InvalidDimension(_) => "INVALID_DIMENSION"
    ShapeMismatch(_) => "SHAPE_MISMATCH"
    IndexOutOfBounds(_) => "INDEX_OUT_OF_BOUNDS"
    InvalidMode(_) => "INVALID_MODE"
    InvalidRank(_) => "INVALID_RANK"
    InvalidParameter(_) => "INVALID_PARAMETER"
    NonFiniteValue(_) => "NON_FINITE_VALUE"
    NonPositiveWeight(_) => "NON_POSITIVE_WEIGHT"
    ConvergenceError(_) => "CONVERGENCE_ERROR"
    ParseError(_, _) => "PARSE_ERROR"
    EncodingError(_) => "ENCODING_ERROR"
    SizeLimitExceeded(_, _) => "SIZE_LIMIT_EXCEEDED"
    SingularMatrix(_) => "SINGULAR_MATRIX"
  }
}

///|
/// Returns a human-readable diagnostic message (with 1-based line number for parse errors).
pub fn TensorError::message(self : TensorError) -> String {
  match self {
    EmptyShape(msg) => "Empty shape: " + msg
    InvalidDimension(msg) => "Invalid dimension: " + msg
    ShapeMismatch(msg) => "Shape mismatch: " + msg
    IndexOutOfBounds(msg) => "Index out of bounds: " + msg
    InvalidMode(msg) => "Invalid mode: " + msg
    InvalidRank(msg) => "Invalid rank: " + msg
    InvalidParameter(msg) => "Invalid parameter: " + msg
    NonFiniteValue(msg) => "Non-finite numeric value: " + msg
    NonPositiveWeight(msg) => "Non-positive weight: " + msg
    ConvergenceError(msg) => "Convergence error: " + msg
    ParseError(line, msg) => "Line " + line.to_string() + ": " + msg
    EncodingError(msg) => "Encoding error: " + msg
    SizeLimitExceeded(actual, limit) =>
      "Input size " +
      actual.to_string() +
      " bytes exceeds limit of " +
      limit.to_string() +
      " bytes"
    SingularMatrix(msg) => "Singular matrix: " + msg
  }
}

///|
pub impl Show for TensorError with fn output(self, logger) {
  logger.write_string(self.message())
}

///|
fn is_finite(x : Double) -> Bool {
  !x.is_nan() && !x.is_inf()
}

///|
fn validate_finite(x : Double, context : String) -> Result[Double, TensorError] {
  if is_finite(x) {
    Ok(x)
  } else {
    Err(NonFiniteValue(context))
  }
}
