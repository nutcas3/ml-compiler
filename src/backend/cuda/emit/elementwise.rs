use super::shared::{
    broadcast_index_expr, cast_expression, ctype, emit_flat_thread_prologue, node_at, static_shape,
    transpose_index_expr,
};
use crate::backend::cuda::CudaKernel;
use crate::ir::{BinaryOp, CompilerIr, Diagnostic, Node, NodeId, Op, UnaryOp};
use std::collections::BTreeSet;
use std::fmt::Write as _;

pub(super) fn emit_elementwise_body(
    ir: &CompilerIr,
    kernel: &CudaKernel,
    source: &mut String,
) -> Result<(), Vec<Diagnostic>> {
    emit_flat_thread_prologue(source, kernel.output_shape());
    let kernel_nodes = kernel.nodes().iter().copied().collect::<BTreeSet<_>>();
    let mut diagnostics = Vec::new();

    for node_id in kernel.nodes() {
        let node = node_at(ir, *node_id);
        match elementwise_expression(ir, kernel, &kernel_nodes, node) {
            Ok(expression) => {
                let _ = writeln!(
                    source,
                    "        const {} mlc_value_{} = {};",
                    ctype(node.ty.dtype),
                    node.id.index(),
                    expression
                );
            }
            Err(mut errors) => diagnostics.append(&mut errors),
        }
    }

    if diagnostics.is_empty() {
        let _ = writeln!(
            source,
            "        mlc_tensor_{}[mlc_linear] = mlc_value_{};",
            kernel.output().index(),
            kernel.output().index()
        );
        source.push_str(
            "    }
",
        );
        Ok(())
    } else {
        Err(diagnostics)
    }
}

fn elementwise_expression(
    ir: &CompilerIr,
    kernel: &CudaKernel,
    kernel_nodes: &BTreeSet<NodeId>,
    node: &Node,
) -> Result<String, Vec<Diagnostic>> {
    let operand = |operand: NodeId| operand_expression(ir, kernel, kernel_nodes, node, operand);

    match &node.op {
        Op::Unary { op, input } => {
            let input = operand(*input)?;
            Ok(match op {
                UnaryOp::Neg => format!("-({input})"),
                UnaryOp::Exp => format!("expf({input})"),
                UnaryOp::Log => format!("logf({input})"),
                UnaryOp::Sqrt => format!("sqrtf({input})"),
                UnaryOp::Tanh => format!("tanhf({input})"),
                UnaryOp::Sigmoid => {
                    format!("__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-({input}))))")
                }
                UnaryOp::Relu => {
                    format!("mlc_relu_f32({input})")
                }
            })
        }
        Op::Binary { op, lhs, rhs } => {
            let lhs = operand(*lhs)?;
            let rhs = operand(*rhs)?;
            let function = match op {
                BinaryOp::Add => "__fadd_rn",
                BinaryOp::Sub => "__fsub_rn",
                BinaryOp::Mul => "__fmul_rn",
                BinaryOp::Div => "__fdiv_rn",
            };
            Ok(format!("{function}({lhs}, {rhs})"))
        }
        Op::Cast { input, dtype } => {
            let input_node = node_at(ir, *input);
            let input = operand(*input)?;
            Ok(cast_expression(input_node.ty.dtype, *dtype, &input))
        }
        Op::BroadcastTo { input, .. } | Op::Reshape { input, .. } | Op::Transpose { input, .. } => {
            Ok(operand(*input)?)
        }
        _ => Err(vec![Diagnostic::error(
            "unsupported_cuda_lowering",
            format!(
                "operation {} cannot appear in an elementwise CUDA kernel",
                node.op.kind()
            ),
            Some(node.id),
        )]),
    }
}

fn operand_expression(
    ir: &CompilerIr,
    kernel: &CudaKernel,
    kernel_nodes: &BTreeSet<NodeId>,
    parent: &Node,
    operand: NodeId,
) -> Result<String, Vec<Diagnostic>> {
    if kernel_nodes.contains(&operand) {
        return Ok(format!("mlc_value_{}", operand.index()));
    }

    let operand_node = node_at(ir, operand);
    let input_shape = static_shape(&operand_node.ty.shape).ok_or_else(|| {
        vec![Diagnostic::error(
            "unsupported_cuda_dynamic_shape",
            "CUDA source emission requires static operand shapes",
            Some(operand),
        )]
    })?;
    let output_shape = kernel.output_shape();
    let index = match &parent.op {
        Op::Reshape { input, .. } if *input == operand => "mlc_linear".to_string(),
        Op::Transpose {
            input, permutation, ..
        } if *input == operand => transpose_index_expr(&input_shape, permutation),
        _ => broadcast_index_expr(&input_shape, output_shape).map_err(|message| {
            vec![Diagnostic::error(
                "unsupported_cuda_lowering",
                message,
                Some(parent.id),
            )]
        })?,
    };
    Ok(format!("mlc_tensor_{}[{index}]", operand.index()))
}
