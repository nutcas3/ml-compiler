use crate::ir::{BoundaryHandling, CompilerIr, Dim, Node, NodeId};

pub(super) fn default_tile_sizes(shape: &[Dim]) -> Vec<usize> {
    let default_extent = if shape.len() >= 2 { 16 } else { 128 };
    shape
        .iter()
        .map(|dim| {
            dim.as_const()
                .map_or(default_extent, |extent| extent.clamp(1, default_extent))
        })
        .collect()
}

pub(super) fn boundary_handling(shape: &[Dim], tile_sizes: &[usize]) -> BoundaryHandling {
    let exact = shape.iter().zip(tile_sizes).all(|(dim, tile)| {
        dim.as_const()
            .is_some_and(|extent| *tile != 0 && extent % *tile == 0)
    });
    if exact {
        BoundaryHandling::Exact
    } else {
        BoundaryHandling::Predicated
    }
}

pub(super) fn is_graph_output(ir: &CompilerIr, node: NodeId) -> bool {
    ir.outputs.iter().any(|(_, output)| *output == node)
}

pub(super) fn node_at(ir: &CompilerIr, id: NodeId) -> &Node {
    ir.node(id).expect("node IDs in compiler IR are valid")
}
