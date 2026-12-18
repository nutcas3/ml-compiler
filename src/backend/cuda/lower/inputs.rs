use super::util::node_at;
use crate::ir::{CompilerIr, NodeId};
use std::collections::BTreeSet;

pub(super) fn kernel_inputs(ir: &CompilerIr, nodes: &[NodeId]) -> Vec<NodeId> {
    let kernel_nodes = nodes.iter().copied().collect::<BTreeSet<_>>();
    let mut inputs = BTreeSet::new();
    for node in nodes {
        for operand in node_at(ir, *node).op.operands() {
            if !kernel_nodes.contains(&operand) {
                inputs.insert(operand);
            }
        }
    }
    inputs.into_iter().collect()
}
