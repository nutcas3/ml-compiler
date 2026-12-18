use super::heuristics::{boundary_handling, default_tile_sizes, is_graph_output, node_at};
use crate::ir::{
    CompilerIr, Diagnostic, Directive, MemorySpace, NodeId, Schedule, ScheduleId, ScheduleTarget,
    Synchronization,
};
use crate::passes::{DecisionOutcome, PassReport, TransformationDecision};
use std::collections::{BTreeMap, BTreeSet};

pub(super) type TileRequests = Vec<(NodeId, Vec<usize>)>;
pub(super) type MemoryRequests = BTreeMap<NodeId, MemorySpace>;

pub(super) fn build_schedule(
    ir: &CompilerIr,
    id: ScheduleId,
    target: ScheduleTarget,
    nodes: Vec<NodeId>,
    elementwise: bool,
) -> Result<(Schedule, bool), Vec<Diagnostic>> {
    let output_node = node_at(ir, nodes[nodes.len() - 1]);
    let shape = &output_node.ty.shape;
    let rank = shape.len();
    let (tile_requests, memory_requests) = schedule_directives(ir, &nodes);
    let tile_sizes = validate_tiles(&tile_requests, rank)?
        .map_or_else(|| default_tile_sizes(shape), Clone::clone);
    let memory_placements = memory_placements(ir, &nodes, &memory_requests)?;

    let loop_order = (0..rank).collect::<Vec<_>>();
    let parallel_axes = if elementwise && rank > 0 {
        vec![rank - 1]
    } else {
        Vec::new()
    };
    let synchronization = if memory_placements
        .values()
        .any(|space| *space == MemorySpace::Shared)
    {
        Synchronization::BlockWide
    } else {
        Synchronization::None
    };
    let tile_elements = tile_sizes
        .iter()
        .fold(1usize, |acc, size| acc.saturating_mul(*size));
    let dtype_bytes = output_node.ty.dtype.size_in_bytes();
    let register_estimate_bytes = dtype_bytes.saturating_mul(nodes.len().max(1));
    let shared_memory_estimate_bytes = if synchronization == Synchronization::BlockWide {
        tile_elements.saturating_mul(dtype_bytes)
    } else {
        0
    };
    let boundary_handling = boundary_handling(shape, &tile_sizes);
    let deterministic = nodes.iter().any(|node| {
        ir.directives
            .get(node)
            .is_some_and(|directives| directives.contains(&Directive::Deterministic))
    });
    let user_controlled = !tile_requests.is_empty() || !memory_requests.is_empty();

    Ok((
        Schedule::new(
            id,
            target,
            nodes,
            tile_sizes,
            loop_order,
            parallel_axes,
            memory_placements,
            synchronization,
            register_estimate_bytes,
            shared_memory_estimate_bytes,
            boundary_handling,
            deterministic,
        ),
        user_controlled,
    ))
}

pub(super) fn schedule_directives(
    ir: &CompilerIr,
    nodes: &[NodeId],
) -> (TileRequests, MemoryRequests) {
    let mut tile_requests = Vec::new();
    let mut memory_requests = BTreeMap::new();
    for node in nodes {
        if let Some(directives) = ir.directives.get(node) {
            for directive in directives {
                match directive {
                    Directive::Tile(sizes) => tile_requests.push((*node, sizes.clone())),
                    Directive::MemorySpace(space) => {
                        memory_requests.insert(*node, *space);
                    }
                    _ => {}
                }
            }
        }
    }
    (tile_requests, memory_requests)
}

pub(super) fn validate_tiles(
    tile_requests: &[(NodeId, Vec<usize>)],
    rank: usize,
) -> Result<Option<&Vec<usize>>, Vec<Diagnostic>> {
    let mut diagnostics = Vec::new();
    let mut distinct_tiles = BTreeSet::new();
    for (node, sizes) in tile_requests {
        if sizes.len() != rank {
            diagnostics.push(Diagnostic::error(
                "invalid_tile_shape",
                format!(
                    "tile directive has {} dimensions but the scheduled output has rank {rank}",
                    sizes.len()
                ),
                Some(*node),
            ));
        }
        if sizes.contains(&0) {
            diagnostics.push(Diagnostic::error(
                "invalid_tile_shape",
                "tile dimensions must be greater than zero",
                Some(*node),
            ));
        }
        distinct_tiles.insert(sizes);
    }
    if distinct_tiles.len() > 1 {
        diagnostics.push(Diagnostic::error(
            "conflicting_schedule_tiles",
            format!(
                "operations sharing one schedule request incompatible tiles: {}",
                distinct_tiles
                    .iter()
                    .map(|sizes| format!("{sizes:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            tile_requests.first().map(|(node, _)| *node),
        ));
    }

    if diagnostics.is_empty() {
        Ok(tile_requests.first().map(|(_, sizes)| sizes))
    } else {
        Err(diagnostics)
    }
}

pub(super) fn memory_placements(
    ir: &CompilerIr,
    nodes: &[NodeId],
    memory_requests: &MemoryRequests,
) -> Result<BTreeMap<NodeId, MemorySpace>, Vec<Diagnostic>> {
    let mut diagnostics = Vec::new();
    let mut memory_placements = BTreeMap::new();
    for (index, node) in nodes.iter().enumerate() {
        let intermediate = index + 1 < nodes.len() && !is_graph_output(ir, *node);
        let default_space = if intermediate {
            MemorySpace::Register
        } else {
            MemorySpace::Global
        };
        let space = memory_requests.get(node).copied().unwrap_or(default_space);
        if space == MemorySpace::Constant {
            diagnostics.push(Diagnostic::error(
                "illegal_memory_placement",
                "computed tensors cannot be written to read-only constant memory",
                Some(*node),
            ));
        }
        memory_placements.insert(*node, space);
    }

    if diagnostics.is_empty() {
        Ok(memory_placements)
    } else {
        Err(diagnostics)
    }
}

pub(super) fn report_schedule(report: &mut PassReport, schedule: &Schedule, user_controlled: bool) {
    let outcome = if user_controlled {
        DecisionOutcome::AppliedUserRequired
    } else {
        DecisionOutcome::AppliedLegalProfitable
    };
    let reason = if user_controlled {
        "recorded user-controlled tile and memory-placement metadata"
    } else {
        "recorded conservative default tile and memory-placement metadata"
    };
    report.push_decision(TransformationDecision::new(
        outcome,
        schedule.target().to_string(),
        reason,
        schedule.nodes().to_vec(),
    ));
}
