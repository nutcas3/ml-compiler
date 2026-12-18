use crate::ir::{CompilerIr, Node, NodeId};

pub(super) fn node_at(ir: &CompilerIr, id: NodeId) -> &Node {
    &ir.nodes[id.index()]
}
