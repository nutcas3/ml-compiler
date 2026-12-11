use crate::dsl::validation::arithmetic::{
    validate_binary, validate_matmul, validate_reduce, validate_unary,
};
use crate::dsl::validation::shape::{validate_broadcast, validate_reshape, validate_transpose};
use crate::ir::{Diagnostic, Node, NodeId, Op, TensorType, format_shape};
use std::collections::BTreeSet;

mod arithmetic;
mod shape;

pub(crate) fn validate_graph_parts(
    nodes: &[Node],
    outputs: &[(String, NodeId)],
) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();

    if outputs.is_empty() {
        diagnostics.push(Diagnostic::error(
            "no_outputs",
            "graph has no declared outputs",
            None,
        ));
    }

    validate_nodes(nodes, &mut diagnostics);
    let mut output_names = BTreeSet::new();

    for (name, output) in outputs {
        if name.is_empty() {
            diagnostics.push(Diagnostic::error(
                "empty_output_name",
                "output name must not be empty",
                Some(*output),
            ));
        }
        if !output_names.insert(name.clone()) {
            diagnostics.push(Diagnostic::error(
                "duplicate_output",
                format!("duplicate output name '{name}'"),
                Some(*output),
            ));
        }
        if output.index() >= nodes.len() {
            diagnostics.push(Diagnostic::error(
                "missing_output",
                format!("output '{name}' references missing node {output}"),
                None,
            ));
        }
    }

    diagnostics
}

pub(crate) fn validate_nodes(nodes: &[Node], diagnostics: &mut Vec<Diagnostic>) {
    let mut input_names = BTreeSet::new();

    for node in nodes {
        for operand in node.op.operands() {
            if operand.index() >= nodes.len() {
                diagnostics.push(Diagnostic::error(
                    "missing_operand",
                    format!("{} references missing operand {}", node.id, operand),
                    Some(node.id),
                ));
            }
        }

        match &node.op {
            Op::Input { name } => {
                if name.is_empty() {
                    diagnostics.push(Diagnostic::error(
                        "empty_input_name",
                        "input name must not be empty",
                        Some(node.id),
                    ));
                }
                if !input_names.insert(name.clone()) {
                    diagnostics.push(Diagnostic::error(
                        "duplicate_input",
                        format!("duplicate input name '{name}'"),
                        Some(node.id),
                    ));
                }
            }
            Op::Unary { op, input } => {
                if let Some(input_ty) = type_of(nodes, *input) {
                    validate_unary(*op, input_ty, node, diagnostics);
                    if node.ty != *input_ty {
                        diagnostics.push(type_mismatch(node, input_ty, "unary output"));
                    }
                }
            }
            Op::Binary { op, lhs, rhs } => {
                if let (Some(lhs_ty), Some(rhs_ty)) = (type_of(nodes, *lhs), type_of(nodes, *rhs)) {
                    validate_binary(*op, lhs_ty, rhs_ty, node, diagnostics);
                }
            }
            Op::Matmul { lhs, rhs } => {
                if let (Some(lhs_ty), Some(rhs_ty)) = (type_of(nodes, *lhs), type_of(nodes, *rhs)) {
                    validate_matmul(lhs_ty, rhs_ty, node, diagnostics);
                }
            }
            Op::Reduce {
                op,
                input,
                axes,
                keepdims,
            } => {
                if let Some(input_ty) = type_of(nodes, *input) {
                    validate_reduce(*op, input_ty, axes, *keepdims, node, diagnostics);
                }
            }
            Op::BroadcastTo {
                input,
                target_shape,
            } => {
                if let Some(input_ty) = type_of(nodes, *input) {
                    validate_broadcast(input_ty, target_shape, node, diagnostics);
                }
            }
            Op::Reshape {
                input,
                target_shape,
            } => {
                if let Some(input_ty) = type_of(nodes, *input) {
                    validate_reshape(input_ty, target_shape, node, diagnostics);
                }
            }
            Op::Transpose { input, permutation } => {
                if let Some(input_ty) = type_of(nodes, *input) {
                    validate_transpose(input_ty, permutation, node, diagnostics);
                }
            }
            Op::Cast { input, dtype } => {
                if let Some(input_ty) = type_of(nodes, *input)
                    && (node.ty.dtype != *dtype || node.ty.shape != input_ty.shape)
                {
                    diagnostics.push(Diagnostic::error(
                        "invalid_cast_type",
                        format!(
                            "cast output should have dtype {} and input shape {}, found dtype {} and shape {}",
                            dtype,
                            format_shape(&input_ty.shape),
                            node.ty.dtype,
                            format_shape(&node.ty.shape)
                        ),
                        Some(node.id),
                    ));
                }
            }
        }
    }
}

fn type_of(nodes: &[Node], id: NodeId) -> Option<&TensorType> {
    nodes.get(id.index()).map(|node| &node.ty)
}

fn type_mismatch(node: &Node, expected: &TensorType, subject: &str) -> Diagnostic {
    Diagnostic::error(
        "invalid_inferred_type",
        format!(
            "{} for {} should have dtype {} and shape {}, found dtype {} and shape {}",
            subject,
            node.op.kind(),
            expected.dtype,
            format_shape(&expected.shape),
            node.ty.dtype,
            format_shape(&node.ty.shape)
        ),
        Some(node.id),
    )
}
