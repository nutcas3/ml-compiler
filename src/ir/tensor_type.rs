use crate::ir::{DType, Dim};

/// The dtype and shape of a tensor value in the IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorType {
    /// Scalar element type.
    pub dtype: DType,
    /// Dimensions in row-major axis order.
    pub shape: Vec<Dim>,
}

impl TensorType {
    /// Returns the number of tensor axes.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.shape.len()
    }
}
