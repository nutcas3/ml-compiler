use super::chain::Consumers;
use crate::ir::{CompilerIr, Dim, Directive, MemorySpace, Node, NodeId, Op, broadcast_shapes};
use crate::passes::DecisionOutcome;
use std::collections::BTreeMap;

pub(super) fn has_fusible_incoming_edge(
    ir: &CompilerIr,
    consumers: &Consumers,
    node: NodeId,
    assigned: &BTreeMap<NodeId, String>,
) -> bool {
    node_at(ir, node).op.operands().iter().any(|producer| {
        is_elementwise(node_at(ir, *producer))
            && !assigned.contains_key(producer)
            && fusion_edge_rejection(ir, consumers, *producer, node).is_none()
    })
}

pub(super) fn matmul_epilogue_edge_rejection(
    ir: &CompilerIr,
    consumers: &Consumers,
    producer: NodeId,
    consumer: NodeId,
    root_shape: &[Dim],
) -> Option<(DecisionOutcome, &'static str)> {
    let producer_node = node_at(ir, producer);
    let consumer_node = node_at(ir, consumer);
    if !is_elementwise(consumer_node) {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "matmul epilogue fusion supports only unary and binary pointwise operations",
        ));
    }
    if !matches!(producer_node.op, Op::Matmul { .. }) && !is_elementwise(producer_node) {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "matmul epilogue chains must start at a matmul and continue pointwise",
        ));
    }
    if has_no_fuse(ir, producer) || has_no_fuse(ir, consumer) {
        return Some((
            DecisionOutcome::RejectedUserForbidden,
            "an operation carries a no_fuse constraint",
        ));
    }
    if let Some(rejection) = intermediate_memory_rejection(ir, producer) {
        return Some(rejection);
    }
    if is_graph_output(ir, producer) {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "producer is a graph output and must remain materialized",
        ));
    }
    if consumer_node.ty.shape != root_shape {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "epilogue operations must preserve the matmul output shape",
        ));
    }
    if consumers.get(&producer).is_none_or(|next| next.len() != 1) {
        return Some((
            DecisionOutcome::RejectedUnprofitable,
            "epilogue producer has multiple consumers and duplicating arithmetic is not conservative",
        ));
    }

    match &consumer_node.op {
        Op::Unary { input, .. } if *input == producer => None,
        Op::Binary { lhs, rhs, .. } => {
            let uses_producer = *lhs == producer || *rhs == producer;
            if !uses_producer {
                return Some((
                    DecisionOutcome::RejectedIllegal,
                    "binary epilogue operations must consume the linear chain value",
                ));
            }
            for operand in [*lhs, *rhs] {
                if operand == producer {
                    continue;
                }
                let operand_shape = &node_at(ir, operand).ty.shape;
                let compatible = broadcast_shapes(operand_shape, root_shape)
                    .is_ok_and(|shape| shape == root_shape);
                if !compatible {
                    return Some((
                        DecisionOutcome::RejectedIllegal,
                        "binary epilogue operands must broadcast exactly to the matmul output shape",
                    ));
                }
            }
            None
        }
        _ => Some((
            DecisionOutcome::RejectedIllegal,
            "epilogue operations must consume the linear chain value",
        )),
    }
}

pub(super) fn fusion_edge_rejection(
    ir: &CompilerIr,
    consumers: &Consumers,
    producer: NodeId,
    consumer: NodeId,
) -> Option<(DecisionOutcome, &'static str)> {
    let producer_node = node_at(ir, producer);
    let consumer_node = node_at(ir, consumer);
    if !is_elementwise(producer_node) || !is_elementwise(consumer_node) {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "only unary and binary elementwise operations are supported",
        ));
    }
    if has_no_fuse(ir, producer) || has_no_fuse(ir, consumer) {
        return Some((
            DecisionOutcome::RejectedUserForbidden,
            "an operation carries a no_fuse constraint",
        ));
    }
    if let Some(rejection) = intermediate_memory_rejection(ir, producer) {
        return Some(rejection);
    }
    if is_graph_output(ir, producer) {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "producer is a graph output and must remain materialized",
        ));
    }
    if producer_node.ty.shape != consumer_node.ty.shape {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "initial fusion requires producer and consumer output shapes to match exactly",
        ));
    }
    if consumers.get(&producer).is_none_or(|next| next.len() != 1) {
        return Some((
            DecisionOutcome::RejectedUnprofitable,
            "producer has multiple consumers and duplicating arithmetic is not conservative",
        ));
    }
    if elementwise_producer_count(ir, consumer_node) != 1 {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "consumer has multiple elementwise producers and tree fusion is not supported yet",
        ));
    }
    None
}

fn intermediate_memory_rejection(
    ir: &CompilerIr,
    producer: NodeId,
) -> Option<(DecisionOutcome, &'static str)> {
    let requires_materialization = ir.directives.get(&producer).is_some_and(|directives| {
        directives.iter().any(|directive| {
            matches!(directive, Directive::MemorySpace(space) if *space != MemorySpace::Register)
        })
    });
    requires_materialization.then_some((
        DecisionOutcome::RejectedUserForbidden,
        "producer memory placement requires materialization outside fused registers",
    ))
}

pub(super) fn elementwise_producer_count(ir: &CompilerIr, node: &Node) -> usize {
    let mut producers = node
        .op
        .operands()
        .into_iter()
        .filter(|operand| is_elementwise(node_at(ir, *operand)))
        .collect::<Vec<_>>();
    producers.sort();
    producers.dedup();
    producers.len()
}

pub(super) fn node_at(ir: &CompilerIr, id: NodeId) -> &Node {
    ir.node(id).expect("node IDs in compiler IR are valid")
}

pub(super) fn is_elementwise(node: &Node) -> bool {
    matches!(node.op, Op::Unary { .. } | Op::Binary { .. })
}

pub(super) fn is_graph_output(ir: &CompilerIr, node: NodeId) -> bool {
    ir.outputs.iter().any(|(_, output)| *output == node)
}

pub(super) fn has_no_fuse(ir: &CompilerIr, node: NodeId) -> bool {
    ir.directives
        .get(&node)
        .is_some_and(|directives| directives.contains(&Directive::NoFuse))
}
