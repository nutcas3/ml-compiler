use std::fmt;

/// Scalar element types supported by the compiler core.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DType {
    /// 32-bit floating-point values.
    F32,
    /// 32-bit signed integer values.
    I32,
    /// Boolean values.
    Bool,
}

impl DType {
    /// Returns whether values of this dtype support numeric arithmetic.
    #[must_use]
    pub fn is_numeric(self) -> bool {
        matches!(self, DType::F32 | DType::I32)
    }

    /// Returns the storage width of one element in bytes.
    #[must_use]
    pub fn size_in_bytes(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::Bool => 1,
        }
    }

    /// Returns whether this is a floating-point dtype.
    #[must_use]
    pub fn is_float(self) -> bool {
        matches!(self, DType::F32)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DType::F32 => write!(f, "f32"),
            DType::I32 => write!(f, "i32"),
            DType::Bool => write!(f, "bool"),
        }
    }
}
