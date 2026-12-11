use crate::ir::ValidationError;
use std::fmt;

/// An error returned when tensor data does not match its declared shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDataError {
    shape: Vec<usize>,
    expected: usize,
    actual: usize,
}

impl TensorDataError {
    pub(crate) fn new(shape: Vec<usize>, expected: usize, actual: usize) -> Self {
        Self {
            shape,
            expected,
            actual,
        }
    }

    /// Returns the shape that was declared for the tensor.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the number of elements required by the shape.
    #[must_use]
    pub fn expected(&self) -> usize {
        self.expected
    }

    /// Returns the number of elements actually supplied.
    #[must_use]
    pub fn actual(&self) -> usize {
        self.actual
    }
}

impl fmt::Display for TensorDataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "tensor shape {:?} requires {} elements, found {}",
            self.shape, self.expected, self.actual
        )
    }
}

impl std::error::Error for TensorDataError {}

/// An error that occurs while executing a validated graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeError {
    message: String,
}

impl RuntimeError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Returns the human-readable runtime error message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RuntimeError {}

/// An error returned by graph validation or CPU reference interpretation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InterpretError {
    /// The graph failed validation before execution.
    Validation(ValidationError),
    /// The graph was valid, but execution failed.
    Runtime(RuntimeError),
}

impl fmt::Display for InterpretError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InterpretError::Validation(error) => write!(f, "{error}"),
            InterpretError::Runtime(error) => write!(f, "runtime error: {error}"),
        }
    }
}

impl std::error::Error for InterpretError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            InterpretError::Validation(error) => Some(error),
            InterpretError::Runtime(error) => Some(error),
        }
    }
}

impl From<ValidationError> for InterpretError {
    fn from(error: ValidationError) -> Self {
        Self::Validation(error)
    }
}

impl From<RuntimeError> for InterpretError {
    fn from(error: RuntimeError) -> Self {
        Self::Runtime(error)
    }
}
