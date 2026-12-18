use super::util::node_at;
use crate::backend::cuda::CudaKernelKind;
use crate::ir::{CompilerIr, DType, Diagnostic, Node, NodeId, Op, ReduceOp};

pub(super) fn classify_kernel(
    ir: &CompilerIr,
    nodes: &[NodeId],
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<CudaKernelKind> {
    if nodes.len() == 1 {
        let node = node_at(ir, nodes[0]);
        return match &node.op {
            Op::Matmul { .. } => Some(CudaKernelKind::Matmul),
            Op::Reduce { op, .. } => {
                validate_reduce_lowering(node, *op, diagnostics);
                Some(CudaKernelKind::Reduce)
            }
            Op::Unary { .. } | Op::Binary { .. } => {
                validate_elementwise_arithmetic(node, diagnostics);
                Some(CudaKernelKind::Elementwise)
            }
            Op::Cast { .. }
            | Op::BroadcastTo { .. }
            | Op::Reshape { .. }
            | Op::Transpose { .. } => Some(CudaKernelKind::Elementwise),
            Op::Input { .. } => {
                diagnostics.push(Diagnostic::error(
                    "unsupported_cuda_lowering",
                    "input nodes do not require CUDA kernel lowering",
                    Some(node.id),
                ));
                None
            }
        };
    }

    if nodes
        .iter()
        .all(|node| matches!(node_at(ir, *node).op, Op::Unary { .. } | Op::Binary { .. }))
    {
        for node in nodes {
            validate_elementwise_arithmetic(node_at(ir, *node), diagnostics);
        }
        return Some(CudaKernelKind::Elementwise);
    }

    if nodes.len() > 1
        && matches!(node_at(ir, nodes[0]).op, Op::Matmul { .. })
        && nodes[1..]
            .iter()
            .all(|node| matches!(node_at(ir, *node).op, Op::Unary { .. } | Op::Binary { .. }))
    {
        return Some(CudaKernelKind::Matmul);
    }

    diagnostics.push(Diagnostic::error(
        "unsupported_cuda_lowering",
        "only linear elementwise and matmul-epilogue fusion regions are supported by CUDA lowering",
        nodes.first().copied(),
    ));
    None
}

pub(super) fn validate_elementwise_arithmetic(node: &Node, diagnostics: &mut Vec<Diagnostic>) {
    if node.ty.dtype != DType::F32 {
        diagnostics.push(Diagnostic::error(
            "unsupported_cuda_lowering",
            format!(
                "{} arithmetic over {} is not lowered because CPU reference semantics include checked integer errors",
                node.op.kind(),
                node.ty.dtype
            ),
            Some(node.id),
        ));
    }
}

pub(super) fn validate_reduce_lowering(
    node: &Node,
    op: ReduceOp,
    diagnostics: &mut Vec<Diagnostic>,
) {
    match (node.ty.dtype, op) {
        (DType::F32, _) | (DType::I32, ReduceOp::Max | ReduceOp::Min) => {}
        (DType::I32, ReduceOp::Sum) => diagnostics.push(Diagnostic::error(
            "unsupported_cuda_lowering",
            "i32 sum reduction is not lowered because the CPU reference uses checked-overflow semantics",
            Some(node.id),
        )),
        (_, _) => diagnostics.push(Diagnostic::error(
            "unsupported_cuda_lowering",
            format!(
                "reduction {} over dtype {} does not have a correctness-preserving CUDA lowering",
                op, node.ty.dtype
            ),
            Some(node.id),
        )),
    }
}
