use super::type_mismatch;
use crate::ir::{
    BinaryOp, DType, Diagnostic, Node, ReduceOp, TensorType, UnaryOp, broadcast_shapes,
    format_shape, reduce_shape,
};

pub(super) fn validate_unary(
    op: UnaryOp,
    input_ty: &TensorType,
    node: &Node,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let requires_float = matches!(
        op,
        UnaryOp::Exp
            | UnaryOp::Log
            | UnaryOp::Sqrt
            | UnaryOp::Tanh
            | UnaryOp::Sigmoid
            | UnaryOp::Relu
    );
    if requires_float && !input_ty.dtype.is_float() {
        diagnostics.push(Diagnostic::error(
            "invalid_unary_dtype",
            format!(
                "{op} requires a floating-point input, found {}",
                input_ty.dtype
            ),
            Some(node.id),
        ));
    }
    if matches!(op, UnaryOp::Neg) && !input_ty.dtype.is_numeric() {
        diagnostics.push(Diagnostic::error(
            "invalid_unary_dtype",
            format!("Neg requires a numeric input, found {}", input_ty.dtype),
            Some(node.id),
        ));
    }
}

pub(super) fn validate_binary(
    op: BinaryOp,
    lhs_ty: &TensorType,
    rhs_ty: &TensorType,
    node: &Node,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if lhs_ty.dtype != rhs_ty.dtype {
        diagnostics.push(Diagnostic::error(
            "binary_dtype_mismatch",
            format!(
                "{op} requires equal operand dtypes, found {} and {}",
                lhs_ty.dtype, rhs_ty.dtype
            ),
            Some(node.id),
        ));
    }
    if !lhs_ty.dtype.is_numeric() {
        diagnostics.push(Diagnostic::error(
            "invalid_binary_dtype",
            format!("{op} requires numeric operands, found {}", lhs_ty.dtype),
            Some(node.id),
        ));
    }
    match broadcast_shapes(&lhs_ty.shape, &rhs_ty.shape) {
        Ok(shape) => {
            let expected = TensorType {
                dtype: lhs_ty.dtype,
                shape,
            };
            if node.ty != expected {
                diagnostics.push(type_mismatch(node, &expected, "binary output"));
            }
        }
        Err(reason) => diagnostics.push(Diagnostic::error(
            "broadcast_incompatible",
            format!(
                "{op} operands with shapes {} and {} cannot broadcast: {reason}",
                format_shape(&lhs_ty.shape),
                format_shape(&rhs_ty.shape)
            ),
            Some(node.id),
        )),
    }
}

pub(super) fn validate_matmul(
    lhs_ty: &TensorType,
    rhs_ty: &TensorType,
    node: &Node,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if lhs_ty.dtype != DType::F32 || rhs_ty.dtype != DType::F32 {
        diagnostics.push(Diagnostic::error(
            "invalid_matmul_dtype",
            format!(
                "matmul currently requires f32 operands, found {} and {}",
                lhs_ty.dtype, rhs_ty.dtype
            ),
            Some(node.id),
        ));
    }
    if lhs_ty.rank() != 2 || rhs_ty.rank() != 2 {
        diagnostics.push(Diagnostic::error(
            "invalid_matmul_rank",
            format!(
                "matmul currently requires rank-2 operands, found ranks {} and {}",
                lhs_ty.rank(),
                rhs_ty.rank()
            ),
            Some(node.id),
        ));
        return;
    }
    if lhs_ty.shape[1] != rhs_ty.shape[0] {
        diagnostics.push(Diagnostic::error(
            "matmul_dimension_mismatch",
            format!(
                "matmul contraction dimensions differ: left shape {} right shape {}",
                format_shape(&lhs_ty.shape),
                format_shape(&rhs_ty.shape)
            ),
            Some(node.id),
        ));
        return;
    }
    let expected = TensorType {
        dtype: DType::F32,
        shape: vec![lhs_ty.shape[0].clone(), rhs_ty.shape[1].clone()],
    };
    if node.ty != expected {
        diagnostics.push(type_mismatch(node, &expected, "matmul output"));
    }
}

pub(super) fn validate_reduce(
    op: ReduceOp,
    input_ty: &TensorType,
    axes: &[usize],
    keepdims: bool,
    node: &Node,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if !input_ty.dtype.is_numeric() {
        diagnostics.push(Diagnostic::error(
            "invalid_reduce_dtype",
            format!("{op} requires a numeric input, found {}", input_ty.dtype),
            Some(node.id),
        ));
    }
    if matches!(op, ReduceOp::Mean) && !input_ty.dtype.is_float() {
        diagnostics.push(Diagnostic::error(
            "invalid_mean_dtype",
            format!(
                "Mean requires a floating-point input, found {}",
                input_ty.dtype
            ),
            Some(node.id),
        ));
    }
    match reduce_shape(&input_ty.shape, axes, keepdims) {
        Ok(shape) => {
            let expected = TensorType {
                dtype: input_ty.dtype,
                shape,
            };
            if node.ty != expected {
                diagnostics.push(type_mismatch(node, &expected, "reduction output"));
            }
        }
        Err(reason) => diagnostics.push(Diagnostic::error(
            "invalid_reduction_axes",
            reason,
            Some(node.id),
        )),
    }
}
