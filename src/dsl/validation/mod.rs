use crate::dsl::validation::arithmetic::{
    validate_binary, validate_matmul, validate_reduce, validate_unary,
};
use crate::dsl::validation::shape::{validate_broadcast, validate_reshape, validate_transpose};
use crate::ir::{Diagnostic, Node, NodeId, Op, TensorType, attach_provenance, format_shape};
use std::collections::{BTreeMap, BTreeSet};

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
        if !nodes.iter().any(|node| node.id == *output) {
            diagnostics.push(Diagnostic::error(
                "missing_output",
                format!("output '{name}' references missing node {output}"),
                None,
            ));
        }
    }

    attach_provenance(nodes, diagnostics)
}

pub(crate) fn validate_nodes(nodes: &[Node], diagnostics: &mut Vec<Diagnostic>) {
    let mut input_names = BTreeSet::new();
    let mut positions = BTreeMap::new();
    let mut types = BTreeMap::new();

    for (position, node) in nodes.iter().enumerate() {
        if positions.insert(node.id, position).is_some() {
            diagnostics.push(Diagnostic::error(
                "duplicate_node_id",
                format!("node identifier {} appears more than once", node.id),
                Some(node.id),
            ));
        }
        types.entry(node.id).or_insert(&node.ty);
    }

    validate_operand_references(nodes, &positions, diagnostics);

    for node in nodes {
        match &node.op {
            Op::Input { name } => validate_input_name(node, name, &mut input_names, diagnostics),
            Op::Unary { op, input } => {
                if let Some(input_ty) = type_of(&types, *input) {
                    validate_unary(*op, input_ty, node, diagnostics);
                    if node.ty != *input_ty {
                        diagnostics.push(type_mismatch(node, input_ty, "unary output"));
                    }
                }
            }
            Op::Binary { op, lhs, rhs } => {
                if let (Some(lhs_ty), Some(rhs_ty)) = (type_of(&types, *lhs), type_of(&types, *rhs))
                {
                    validate_binary(*op, lhs_ty, rhs_ty, node, diagnostics);
                }
            }
            Op::Matmul { lhs, rhs } => {
                if let (Some(lhs_ty), Some(rhs_ty)) = (type_of(&types, *lhs), type_of(&types, *rhs))
                {
                    validate_matmul(lhs_ty, rhs_ty, node, diagnostics);
                }
            }
            Op::Reduce {
                op,
                input,
                axes,
                keepdims,
            } => {
                if let Some(input_ty) = type_of(&types, *input) {
                    validate_reduce(*op, input_ty, axes, *keepdims, node, diagnostics);
                }
            }
            Op::BroadcastTo {
                input,
                target_shape,
            } => {
                if let Some(input_ty) = type_of(&types, *input) {
                    validate_broadcast(input_ty, target_shape, node, diagnostics);
                }
            }
            Op::Reshape {
                input,
                target_shape,
            } => {
                if let Some(input_ty) = type_of(&types, *input) {
                    validate_reshape(input_ty, target_shape, node, diagnostics);
                }
            }
            Op::Transpose { input, permutation } => {
                if let Some(input_ty) = type_of(&types, *input) {
                    validate_transpose(input_ty, permutation, node, diagnostics);
                }
            }
            Op::Cast { input, dtype } => {
                if let Some(input_ty) = type_of(&types, *input)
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

fn validate_input_name(
    node: &Node,
    name: &str,
    input_names: &mut BTreeSet<String>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if name.is_empty() {
        diagnostics.push(Diagnostic::error(
            "empty_input_name",
            "input name must not be empty",
            Some(node.id),
        ));
    }
    if !input_names.insert(name.to_string()) {
        diagnostics.push(Diagnostic::error(
            "duplicate_input",
            format!("duplicate input name '{name}'"),
            Some(node.id),
        ));
    }
}

fn validate_operand_references(
    nodes: &[Node],
    positions: &BTreeMap<NodeId, usize>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for node in nodes {
        for operand in node.op.operands() {
            match positions.get(&operand) {
                None => diagnostics.push(Diagnostic::error(
                    "missing_operand",
                    format!("{} references missing operand {}", node.id, operand),
                    Some(node.id),
                )),
                Some(operand_position)
                    if positions
                        .get(&node.id)
                        .is_some_and(|node_position| operand_position >= node_position) =>
                {
                    diagnostics.push(Diagnostic::error(
                        "invalid_operand_order",
                        format!(
                            "{} references operand {} before that operand is computed",
                            node.id, operand
                        ),
                        Some(node.id),
                    ));
                }
                Some(_) => {}
            }
        }
    }
}

fn type_of<'a>(types: &BTreeMap<NodeId, &'a TensorType>, id: NodeId) -> Option<&'a TensorType> {
    types.get(&id).copied()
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
