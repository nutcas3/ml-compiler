use crate::ir::{DType, Dim, NodeId};
use std::fmt;

/// Unary elementwise operations supported by the IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    /// Arithmetic negation.
    Neg,
    /// Natural exponential.
    Exp,
    /// Natural logarithm.
    Log,
    /// Square root.
    Sqrt,
    /// Hyperbolic tangent.
    Tanh,
    /// Logistic sigmoid.
    Sigmoid,
    /// Rectified linear unit.
    Relu,
}

/// Binary elementwise operations supported by the IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    /// Elementwise addition.
    Add,
    /// Elementwise subtraction.
    Sub,
    /// Elementwise multiplication.
    Mul,
    /// Elementwise division.
    Div,
}

/// Reduction operations supported by the IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    /// Sum reduction.
    Sum,
    /// Mean reduction.
    Mean,
    /// Maximum reduction.
    Max,
    /// Minimum reduction.
    Min,
}

impl fmt::Display for UnaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            UnaryOp::Neg => "neg",
            UnaryOp::Exp => "exp",
            UnaryOp::Log => "log",
            UnaryOp::Sqrt => "sqrt",
            UnaryOp::Tanh => "tanh",
            UnaryOp::Sigmoid => "sigmoid",
            UnaryOp::Relu => "relu",
        };
        f.write_str(name)
    }
}

impl fmt::Display for BinaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            BinaryOp::Add => "add",
            BinaryOp::Sub => "sub",
            BinaryOp::Mul => "mul",
            BinaryOp::Div => "div",
        };
        f.write_str(name)
    }
}

impl fmt::Display for ReduceOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            ReduceOp::Sum => "sum",
            ReduceOp::Mean => "mean",
            ReduceOp::Max => "max",
            ReduceOp::Min => "min",
        };
        f.write_str(name)
    }
}

/// A high-level tensor IR operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    /// An external tensor input.
    Input {
        /// Input name used by callers to provide runtime data.
        name: String,
    },
    /// Unary elementwise operation.
    Unary {
        /// Unary operator.
        op: UnaryOp,
        /// Input tensor node.
        input: NodeId,
    },
    /// Binary elementwise operation with broadcasting.
    Binary {
        /// Binary operator.
        op: BinaryOp,
        /// Left-hand input tensor node.
        lhs: NodeId,
        /// Right-hand input tensor node.
        rhs: NodeId,
    },
    /// Matrix multiplication.
    Matmul {
        /// Left-hand matrix node.
        lhs: NodeId,
        /// Right-hand matrix node.
        rhs: NodeId,
    },
    /// Reduction over one or more axes.
    Reduce {
        /// Reduction operator.
        op: ReduceOp,
        /// Input tensor node.
        input: NodeId,
        /// Reduced axes in ascending order.
        axes: Vec<usize>,
        /// Whether reduced axes remain in the output with extent one.
        keepdims: bool,
    },
    /// Explicit broadcast to a target shape.
    BroadcastTo {
        /// Input tensor node.
        input: NodeId,
        /// Result shape after broadcasting.
        target_shape: Vec<Dim>,
    },
    /// Reshape while preserving element count and row-major ordering.
    Reshape {
        /// Input tensor node.
        input: NodeId,
        /// Result shape after reshaping.
        target_shape: Vec<Dim>,
    },
    /// Permute tensor axes.
    Transpose {
        /// Input tensor node.
        input: NodeId,
        /// Axis permutation in output-axis order.
        permutation: Vec<usize>,
    },
    /// Convert tensor elements to another dtype.
    Cast {
        /// Input tensor node.
        input: NodeId,
        /// Destination element type.
        dtype: DType,
    },
}

impl Op {
    pub(crate) fn for_each_operand(&self, mut visit: impl FnMut(NodeId)) {
        match self {
            Op::Input { .. } => {}
            Op::Unary { input, .. }
            | Op::BroadcastTo { input, .. }
            | Op::Reshape { input, .. }
            | Op::Transpose { input, .. }
            | Op::Reduce { input, .. }
            | Op::Cast { input, .. } => visit(*input),
            Op::Binary { lhs, rhs, .. } | Op::Matmul { lhs, rhs } => {
                visit(*lhs);
                visit(*rhs);
            }
        }
    }
    /// Returns the operation input nodes in deterministic operand order.
    #[must_use]
    pub fn operands(&self) -> Vec<NodeId> {
        match self {
            Op::Input { .. } => Vec::new(),
            Op::Unary { input, .. }
            | Op::BroadcastTo { input, .. }
            | Op::Reshape { input, .. }
            | Op::Transpose { input, .. }
            | Op::Cast { input, .. }
            | Op::Reduce { input, .. } => vec![*input],
            Op::Binary { lhs, rhs, .. } | Op::Matmul { lhs, rhs } => vec![*lhs, *rhs],
        }
    }

    /// Returns a stable lowercase operation-kind name.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Op::Input { .. } => "input",
            Op::Unary { .. } => "unary",
            Op::Binary { .. } => "binary",
            Op::Matmul { .. } => "matmul",
            Op::Reduce { .. } => "reduce",
            Op::BroadcastTo { .. } => "broadcast_to",
            Op::Reshape { .. } => "reshape",
            Op::Transpose { .. } => "transpose",
            Op::Cast { .. } => "cast",
        }
    }
}

impl Op {
    pub(crate) fn map_operands(&mut self, mut map: impl FnMut(NodeId) -> NodeId) {
        match self {
            Op::Input { .. } => {}
            Op::Unary { input, .. }
            | Op::BroadcastTo { input, .. }
            | Op::Reshape { input, .. }
            | Op::Transpose { input, .. }
            | Op::Reduce { input, .. }
            | Op::Cast { input, .. } => {
                *input = map(*input);
            }
            Op::Binary { lhs, rhs, .. } | Op::Matmul { lhs, rhs } => {
                *lhs = map(*lhs);
                *rhs = map(*rhs);
            }
        }
    }
}
