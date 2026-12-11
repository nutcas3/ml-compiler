pub mod dsl;
pub mod interp;
pub mod ir;

pub use dsl::{DtypeOf, Graph, Tensor};
pub use interp::{InterpretError, TensorData, Value, interpret};
pub use ir::{
    BinaryOp, DType, Diagnostic, Dim, IntoShape, Node, NodeId, Op, Provenance, ReduceOp,
    TensorType, UnaryOp,
};
