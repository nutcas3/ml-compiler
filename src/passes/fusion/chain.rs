use super::legality::{is_elementwise, node_at};
use crate::ir::{CompilerIr, NodeId};
use std::collections::BTreeMap;

pub(super) type Consumers = BTreeMap<NodeId, Vec<NodeId>>;

pub(super) fn build_consumers(ir: &CompilerIr) -> Consumers {
    let mut consumers = Consumers::new();
    for node in &ir.nodes {
        for operand in node.op.operands() {
            let node_consumers = consumers.entry(operand).or_default();
            if !node_consumers.contains(&node.id) {
                node_consumers.push(node.id);
            }
        }
    }
    consumers
}

pub(super) fn linear_path(
    ir: &CompilerIr,
    consumers: &Consumers,
    start: NodeId,
    end: NodeId,
) -> Option<Vec<NodeId>> {
    let mut path = vec![start];
    let mut current = start;
    for _ in 0..ir.nodes.len() {
        if current == end {
            return Some(path);
        }
        let next = single_consumer(consumers, current)?;
        if !is_elementwise(node_at(ir, next)) {
            return None;
        }
        path.push(next);
        current = next;
    }
    None
}

pub(super) fn is_contiguous_chain(consumers: &Consumers, nodes: &[NodeId]) -> bool {
    nodes.windows(2).all(|pair| {
        consumers
            .get(&pair[0])
            .is_some_and(|next| next.len() == 1 && next[0] == pair[1])
    })
}

pub(super) fn single_consumer(consumers: &Consumers, node: NodeId) -> Option<NodeId> {
    let next = consumers.get(&node)?;
    (next.len() == 1).then_some(next[0])
}
