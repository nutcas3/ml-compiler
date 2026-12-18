use crate::ir::{
    BoundaryHandling, CompilerIr, Diagnostic, Dim, Directive, FusionKind, MemorySpace, Node,
    NodeId, Op, Schedule, ScheduleId, ScheduleTarget, Synchronization,
};
use crate::passes::{
    DecisionOutcome, IrLayer, Pass, PassContract, PassReport, TransformationDecision,
};
use std::collections::{BTreeMap, BTreeSet};

/// Derives initial loop, tiling, and memory-placement metadata for executable operations.
pub(crate) struct ScheduleAnalysis;

type TileRequests = Vec<(NodeId, Vec<usize>)>;
type MemoryRequests = BTreeMap<NodeId, MemorySpace>;

impl Pass for ScheduleAnalysis {
    fn contract(&self) -> PassContract {
        PassContract {
            name: "schedule-analysis",
            input_layer: IrLayer::HighLevelTensor,
            output_layer: IrLayer::Schedule,
            required_invariants: &[
                "valid high-level tensor IR",
                "fusion regions are explicit and disjoint",
                "user directives have been resolved",
            ],
            guaranteed_invariants: &[
                "every non-input computation has exactly one schedule",
                "fused region members share one schedule",
                "user tile and memory directives are preserved or diagnosed",
            ],
            modifies_semantics: false,
            modifies_numerics: false,
            observes_user_directives: true,
            required: true,
        }
    }

    fn run(&self, ir: &mut CompilerIr, report: &mut PassReport) -> Result<(), Vec<Diagnostic>> {
        ir.schedules.clear();
        let mut diagnostics = Vec::new();
        let mut schedules = Vec::new();
        let mut scheduled_nodes = BTreeSet::new();
        let mut emitted_regions = BTreeSet::new();
        let region_by_node = ir
            .fusion_regions()
            .iter()
            .flat_map(|region| {
                region
                    .nodes()
                    .iter()
                    .map(move |node| (*node, region.clone()))
            })
            .collect::<BTreeMap<_, _>>();

        for node in ir.nodes.clone() {
            if matches!(node.op, Op::Input { .. }) {
                continue;
            }

            let (target, nodes, elementwise) = if let Some(region) = region_by_node.get(&node.id) {
                if !emitted_regions.insert(region.id()) {
                    continue;
                }
                (
                    ScheduleTarget::Region(region.id()),
                    region.nodes().to_vec(),
                    matches!(region.kind(), FusionKind::ElementwiseChain),
                )
            } else {
                (
                    ScheduleTarget::Node(node.id),
                    vec![node.id],
                    matches!(node.op, Op::Unary { .. } | Op::Binary { .. }),
                )
            };

            for node in &nodes {
                scheduled_nodes.insert(*node);
            }
            match build_schedule(
                ir,
                ScheduleId::new(schedules.len()),
                target,
                nodes,
                elementwise,
            ) {
                Ok((schedule, user_controlled)) => {
                    report_schedule(report, &schedule, user_controlled);
                    schedules.push(schedule);
                }
                Err(mut errors) => diagnostics.append(&mut errors),
            }
        }

        debug_assert_eq!(
            scheduled_nodes.len(),
            ir.nodes
                .iter()
                .filter(|node| !matches!(node.op, Op::Input { .. }))
                .count()
        );
        if diagnostics.is_empty() {
            match order_schedules_topologically(ir, schedules) {
                Ok(schedules) => {
                    ir.schedules = schedules;
                    Ok(())
                }
                Err(mut errors) => {
                    diagnostics.append(&mut errors);
                    Err(diagnostics)
                }
            }
        } else {
            Err(diagnostics)
        }
    }
}

fn order_schedules_topologically(
    ir: &CompilerIr,
    schedules: Vec<Schedule>,
) -> Result<Vec<Schedule>, Vec<Diagnostic>> {
    let mut schedule_by_node = BTreeMap::new();
    for (index, schedule) in schedules.iter().enumerate() {
        for node in schedule.nodes() {
            schedule_by_node.insert(*node, index);
        }
    }

    let mut dependents = vec![BTreeSet::new(); schedules.len()];
    let mut indegrees = vec![0usize; schedules.len()];
    for (consumer, schedule) in schedules.iter().enumerate() {
        for node in schedule.nodes() {
            for operand in node_at(ir, *node).op.operands() {
                let Some(producer) = schedule_by_node.get(&operand).copied() else {
                    continue;
                };
                if producer != consumer && dependents[producer].insert(consumer) {
                    indegrees[consumer] += 1;
                }
            }
        }
    }

    let mut ready = indegrees
        .iter()
        .enumerate()
        .filter_map(|(index, degree)| (*degree == 0).then_some(index))
        .collect::<BTreeSet<_>>();
    let mut order = Vec::with_capacity(schedules.len());
    while let Some(index) = ready.iter().next().copied() {
        ready.remove(&index);
        order.push(index);
        for dependent in &dependents[index] {
            indegrees[*dependent] -= 1;
            if indegrees[*dependent] == 0 {
                ready.insert(*dependent);
            }
        }
    }

    if order.len() != schedules.len() {
        return Err(vec![Diagnostic::error(
            "invalid_schedule_dependency",
            "schedule dependencies form a cycle and cannot be ordered for kernel launch",
            None,
        )]);
    }

    let mut slots = schedules.into_iter().map(Some).collect::<Vec<_>>();
    let mut ordered = order
        .into_iter()
        .map(|index| {
            slots[index]
                .take()
                .expect("topological schedule indices are unique")
        })
        .collect::<Vec<_>>();
    for (index, schedule) in ordered.iter_mut().enumerate() {
        schedule.renumber(ScheduleId::new(index));
    }
    Ok(ordered)
}

fn build_schedule(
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

fn schedule_directives(ir: &CompilerIr, nodes: &[NodeId]) -> (TileRequests, MemoryRequests) {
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

fn validate_tiles(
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

fn memory_placements(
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

fn report_schedule(report: &mut PassReport, schedule: &Schedule, user_controlled: bool) {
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

fn default_tile_sizes(shape: &[Dim]) -> Vec<usize> {
    let default_extent = if shape.len() >= 2 { 16 } else { 128 };
    shape
        .iter()
        .map(|dim| {
            dim.as_const()
                .map_or(default_extent, |extent| extent.clamp(1, default_extent))
        })
        .collect()
}

fn boundary_handling(shape: &[Dim], tile_sizes: &[usize]) -> BoundaryHandling {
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

fn is_graph_output(ir: &CompilerIr, node: NodeId) -> bool {
    ir.outputs.iter().any(|(_, output)| *output == node)
}

fn node_at(ir: &CompilerIr, id: NodeId) -> &Node {
    &ir.nodes[id.index()]
}
