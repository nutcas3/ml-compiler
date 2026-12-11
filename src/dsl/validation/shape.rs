use super::type_mismatch;
use crate::ir::{
    Diagnostic, Dim, Node, TensorType, broadcast_shapes, format_shape, static_num_elements,
};

pub(super) fn validate_broadcast(
    input_ty: &TensorType,
    target_shape: &[Dim],
    node: &Node,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if target_shape.len() < input_ty.rank() {
        diagnostics.push(Diagnostic::error(
            "invalid_broadcast_rank",
            format!(
                "broadcast target rank {} is smaller than input rank {}",
                target_shape.len(),
                input_ty.rank()
            ),
            Some(node.id),
        ));
        return;
    }
    match broadcast_shapes(&input_ty.shape, target_shape) {
        Ok(shape) if shape == target_shape => {
            let expected = TensorType {
                dtype: input_ty.dtype,
                shape: target_shape.to_vec(),
            };
            if node.ty != expected {
                diagnostics.push(type_mismatch(node, &expected, "broadcast output"));
            }
        }
        Ok(shape) => diagnostics.push(Diagnostic::error(
            "invalid_broadcast_shape",
            format!(
                "input shape {} cannot broadcast exactly to {}; nearest compatible shape is {}",
                format_shape(&input_ty.shape),
                format_shape(target_shape),
                format_shape(&shape)
            ),
            Some(node.id),
        )),
        Err(reason) => diagnostics.push(Diagnostic::error(
            "invalid_broadcast_shape",
            format!(
                "input shape {} cannot broadcast to {}: {reason}",
                format_shape(&input_ty.shape),
                format_shape(target_shape)
            ),
            Some(node.id),
        )),
    }
}

pub(super) fn validate_reshape(
    input_ty: &TensorType,
    target_shape: &[Dim],
    node: &Node,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if let (Some(input_elements), Some(target_elements)) = (
        static_num_elements(&input_ty.shape),
        static_num_elements(target_shape),
    ) && input_elements != target_elements
    {
        diagnostics.push(Diagnostic::error(
            "reshape_element_count_mismatch",
            format!(
                "reshape from {} to {} changes element count from {} to {}",
                format_shape(&input_ty.shape),
                format_shape(target_shape),
                input_elements,
                target_elements
            ),
            Some(node.id),
        ));
    }
    let expected = TensorType {
        dtype: input_ty.dtype,
        shape: target_shape.to_vec(),
    };
    if node.ty != expected {
        diagnostics.push(type_mismatch(node, &expected, "reshape output"));
    }
}

pub(super) fn validate_transpose(
    input_ty: &TensorType,
    permutation: &[usize],
    node: &Node,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let rank = input_ty.rank();
    let mut sorted = permutation.to_vec();
    sorted.sort_unstable();
    let valid = permutation.len() == rank && sorted == (0..rank).collect::<Vec<_>>();
    if !valid {
        diagnostics.push(Diagnostic::error(
            "invalid_transpose_permutation",
            format!(
                "transpose permutation {permutation:?} is not a permutation of rank {rank} axes"
            ),
            Some(node.id),
        ));
        return;
    }
    let expected = TensorType {
        dtype: input_ty.dtype,
        shape: permutation
            .iter()
            .map(|axis| input_ty.shape[*axis].clone())
            .collect(),
    };
    if node.ty != expected {
        diagnostics.push(type_mismatch(node, &expected, "transpose output"));
    }
}
