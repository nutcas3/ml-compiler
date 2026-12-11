use crate::ir::DType;

mod sealed {
    pub trait Sealed {}

    impl Sealed for f32 {}
    impl Sealed for i32 {}
    impl Sealed for bool {}
}

/// Associates a Rust scalar type with a tensor IR dtype.
///
/// This trait is sealed because the compiler currently supports only the
/// scalar dtypes implemented by the crate.
pub trait DtypeOf: sealed::Sealed {
    /// The IR dtype corresponding to the Rust scalar type.
    const DTYPE: DType;
}

impl DtypeOf for f32 {
    const DTYPE: DType = DType::F32;
}

impl DtypeOf for i32 {
    const DTYPE: DType = DType::I32;
}

impl DtypeOf for bool {
    const DTYPE: DType = DType::Bool;
}
