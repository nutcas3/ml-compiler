use crate::ir::{CompilerIr, Node, NodeId, Op};
use std::collections::BTreeMap;

/// Nodes removed by a bypass rewrite, expressed in the IR numbering used as input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RewriteResult {
    pub(crate) removed_nodes: Vec<NodeId>,
    pub(crate) directive_preserved_nodes: Vec<NodeId>,
}

/// Rebuilds the IR while bypassing removable nodes and preserving surviving IDs.
///
/// The callback receives the node, an operation whose operands have already been
/// remapped around bypassed producers, and all nodes emitted so far. Nodes
/// carrying user directives are never considered for bypassing.
pub(crate) fn rewrite_bypassing_nodes(
    ir: &mut CompilerIr,
    mut bypass: impl FnMut(&Node, &Op, &[Node]) -> Option<NodeId>,
) -> RewriteResult {
    let old_nodes = std::mem::take(&mut ir.nodes);
    let old_outputs = std::mem::take(&mut ir.outputs);
    let old_directives = std::mem::take(&mut ir.directives);

    let mut nodes = Vec::new();
    let mut id_map = BTreeMap::new();
    let mut removed_nodes = Vec::new();
    let mut directive_preserved_nodes = Vec::new();

    for node in old_nodes {
        let mut op = node.op.clone();
        op.map_operands(|operand| *id_map.get(&operand).unwrap_or(&operand));

        let mut bypass_target = bypass(&node, &op, &nodes);
        if old_directives.contains_key(&node.id) && bypass_target.is_some() {
            directive_preserved_nodes.push(node.id);
            bypass_target = None;
        }

        if let Some(target) = bypass_target {
            id_map.insert(node.id, target);
            removed_nodes.push(node.id);
            continue;
        }

        nodes.push(Node {
            id: node.id,
            op,
            ty: node.ty,
            provenance: node.provenance,
        });
        id_map.insert(node.id, node.id);
    }

    let outputs = old_outputs
        .into_iter()
        .map(|(name, output)| (name, *id_map.get(&output).unwrap_or(&output)))
        .collect();
    let directives = old_directives
        .into_iter()
        .map(|(node, directives)| (*id_map.get(&node).unwrap_or(&node), directives))
        .collect();

    ir.nodes = nodes;
    ir.outputs = outputs;
    ir.directives = directives;
    ir.fusion_regions.clear();
    ir.schedules.clear();

    RewriteResult {
        removed_nodes,
        directive_preserved_nodes,
    }
}

/// Rebuilds the IR while keeping only the supplied node set and preserving IDs.
///
/// Callers must include every dependency of every kept node and every output in
/// the keep set. Malformed references outside the set are left unchanged so
/// validation can report the original structural error.
pub(crate) fn compact_nodes(
    ir: &mut CompilerIr,
    keep: &std::collections::BTreeSet<NodeId>,
) -> RewriteResult {
    let old_nodes = std::mem::take(&mut ir.nodes);
    let old_outputs = std::mem::take(&mut ir.outputs);
    let old_directives = std::mem::take(&mut ir.directives);

    let mut nodes = Vec::new();
    let mut id_map = BTreeMap::new();
    let mut removed_nodes = Vec::new();

    for node in old_nodes {
        if !keep.contains(&node.id) {
            removed_nodes.push(node.id);
            continue;
        }

        let mut op = node.op.clone();
        op.map_operands(|operand| *id_map.get(&operand).unwrap_or(&operand));
        nodes.push(Node {
            id: node.id,
            op,
            ty: node.ty,
            provenance: node.provenance,
        });
        id_map.insert(node.id, node.id);
    }

    ir.outputs = old_outputs
        .into_iter()
        .map(|(name, output)| (name, *id_map.get(&output).unwrap_or(&output)))
        .collect();
    ir.directives = old_directives
        .into_iter()
        .filter_map(|(node, directives)| id_map.get(&node).copied().map(|node| (node, directives)))
        .collect();
    ir.nodes = nodes;
    ir.fusion_regions.clear();
    ir.schedules.clear();

    RewriteResult {
        removed_nodes,
        directive_preserved_nodes: Vec::new(),
    }
}
