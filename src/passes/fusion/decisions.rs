use super::chain::Consumers;
use super::legality::{
    fusion_edge_rejection, is_elementwise, matmul_epilogue_edge_rejection, node_at,
};
use crate::ir::{CompilerIr, Op};
use crate::passes::{PassReport, TransformationDecision};

pub(super) fn report_rejected_elementwise_edges(
    ir: &CompilerIr,
    consumers: &Consumers,
    report: &mut PassReport,
) {
    for node in &ir.nodes {
        if matches!(node.op, Op::Matmul { .. }) {
            for consumer in consumers.get(&node.id).into_iter().flatten() {
                if !is_elementwise(node_at(ir, *consumer)) {
                    continue;
                }
                if let Some((outcome, reason)) = matmul_epilogue_edge_rejection(
                    ir,
                    consumers,
                    node.id,
                    *consumer,
                    &node.ty.shape,
                ) {
                    report.push_decision(TransformationDecision::new(
                        outcome,
                        format!("edge:{}->{}", node.id, consumer),
                        reason,
                        vec![node.id, *consumer],
                    ));
                }
            }
        }
        if !is_elementwise(node) {
            continue;
        }
        for consumer in consumers.get(&node.id).into_iter().flatten() {
            if !is_elementwise(node_at(ir, *consumer)) {
                continue;
            }
            if let Some((outcome, reason)) =
                fusion_edge_rejection(ir, consumers, node.id, *consumer)
            {
                report.push_decision(TransformationDecision::new(
                    outcome,
                    format!("edge:{}->{}", node.id, consumer),
                    reason,
                    vec![node.id, *consumer],
                ));
            }
        }
    }
}
