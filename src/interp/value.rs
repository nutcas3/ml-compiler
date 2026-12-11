use super::{error::TensorDataError, layout::num_elements};
use crate::ir::DType;

/// Concrete dense tensor data used by the CPU reference interpreter.
///
/// The shape and data fields are encapsulated so callers cannot accidentally
/// violate the invariant that the data length equals the shape's element count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorData<T> {
    pub(crate) shape: Vec<usize>,
    pub(crate) data: Vec<T>,
}

impl<T> TensorData<T> {
    /// Creates dense row-major tensor data.
    ///
    /// # Errors
    ///
    /// Returns [`TensorDataError`] when `data.len()` does not equal the
    /// product of the dimensions in `shape`.
    pub fn new(shape: Vec<usize>, data: Vec<T>) -> Result<Self, TensorDataError> {
        let expected = num_elements(&shape);
        if data.len() != expected {
            return Err(TensorDataError::new(shape, expected, data.len()));
        }
        Ok(Self { shape, data })
    }

    /// Returns the concrete tensor shape.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the dense row-major tensor elements.
    #[must_use]
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// Consumes the tensor and returns its shape and data.
    #[must_use]
    pub fn into_parts(self) -> (Vec<usize>, Vec<T>) {
        (self.shape, self.data)
    }
}

/// A concrete tensor value accepted or produced by the CPU reference interpreter.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// A dense `f32` tensor.
    F32(TensorData<f32>),
    /// A dense `i32` tensor.
    I32(TensorData<i32>),
    /// A dense boolean tensor.
    Bool(TensorData<bool>),
}

impl Value {
    /// Creates an `f32` tensor value.
    ///
    /// # Errors
    ///
    /// Returns [`TensorDataError`] when the data length does not match `shape`.
    pub fn f32(shape: Vec<usize>, data: Vec<f32>) -> Result<Self, TensorDataError> {
        TensorData::new(shape, data).map(Value::F32)
    }

    /// Creates an `i32` tensor value.
    ///
    /// # Errors
    ///
    /// Returns [`TensorDataError`] when the data length does not match `shape`.
    pub fn i32(shape: Vec<usize>, data: Vec<i32>) -> Result<Self, TensorDataError> {
        TensorData::new(shape, data).map(Value::I32)
    }

    /// Creates a boolean tensor value.
    ///
    /// # Errors
    ///
    /// Returns [`TensorDataError`] when the data length does not match `shape`.
    pub fn bool(shape: Vec<usize>, data: Vec<bool>) -> Result<Self, TensorDataError> {
        TensorData::new(shape, data).map(Value::Bool)
    }

    /// Returns the scalar dtype of this value.
    #[must_use]
    pub fn dtype(&self) -> DType {
        match self {
            Value::F32(_) => DType::F32,
            Value::I32(_) => DType::I32,
            Value::Bool(_) => DType::Bool,
        }
    }

    /// Returns the concrete tensor shape.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        match self {
            Value::F32(tensor) => &tensor.shape,
            Value::I32(tensor) => &tensor.shape,
            Value::Bool(tensor) => &tensor.shape,
        }
    }
}
