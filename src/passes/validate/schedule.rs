use crate::ir::{CompilerIr, Diagnostic, MemorySpace, NodeId, Op, ScheduleTarget, TensorType};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn validate_schedules(
    ir: &CompilerIr,
    require_schedules: bool,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut owners = BTreeMap::<NodeId, usize>::new();
    let region_by_node = ir
        .fusion_regions()
        .iter()
        .flat_map(|region| region.nodes().iter().map(move |node| (*node, region.id())))
        .collect::<BTreeMap<_, _>>();

    for (position, schedule) in ir.schedules().iter().enumerate() {
        if schedule.id().index() != position {
            diagnostics.push(Diagnostic::error(
                "invalid_schedule_id",
                "schedule IDs must be dense in deterministic launch order",
                schedule.nodes().first().copied(),
            ));
        }
        validate_schedule_target(ir, schedule.target(), schedule.nodes(), diagnostics);
        validate_schedule_shape_metadata(schedule, ir, diagnostics);

        let mut members = BTreeSet::new();
        for node in schedule.nodes() {
            if !members.insert(*node) {
                diagnostics.push(Diagnostic::error(
                    "invalid_schedule",
                    format!("schedule contains node {node} more than once"),
                    Some(*node),
                ));
            }
            let Some(ir_node) = ir.node(*node) else {
                diagnostics.push(Diagnostic::error(
                    "invalid_schedule",
                    format!("schedule references missing node {node}"),
                    Some(*node),
                ));
                continue;
            };
            if matches!(ir_node.op, Op::Input { .. }) {
                diagnostics.push(Diagnostic::error(
                    "invalid_schedule",
                    "input nodes cannot have computation schedules",
                    Some(*node),
                ));
            }
            if owners.insert(*node, position).is_some() {
                diagnostics.push(Diagnostic::error(
                    "overlapping_schedules",
                    format!("node {node} belongs to multiple schedules"),
                    Some(*node),
                ));
            }
            match (region_by_node.get(node), schedule.target()) {
                (Some(region), ScheduleTarget::Region(scheduled)) if *region == scheduled => {}
                (Some(_), _) => diagnostics.push(Diagnostic::error(
                    "invalid_schedule_target",
                    "fusion-region members must be scheduled through their complete region",
                    Some(*node),
                )),
                (None, ScheduleTarget::Region(_)) => diagnostics.push(Diagnostic::error(
                    "invalid_schedule_target",
                    "region schedule contains a node outside that fusion region",
                    Some(*node),
                )),
                (None, ScheduleTarget::Node(_)) => {}
            }
        }

        for node in &members {
            if !schedule.memory_placements().contains_key(node) {
                diagnostics.push(Diagnostic::error(
                    "invalid_schedule_memory",
                    format!("scheduled node {node} has no memory-placement metadata"),
                    Some(*node),
                ));
            }
        }
        for memory_node in schedule.memory_placements().keys() {
            if !members.contains(memory_node) {
                diagnostics.push(Diagnostic::error(
                    "invalid_schedule_memory",
                    format!("memory placement references unscheduled node {memory_node}"),
                    Some(*memory_node),
                ));
            }
        }
    }

    validate_schedule_dependency_order(ir, &owners, diagnostics);
    if require_schedules {
        validate_schedule_coverage(ir, &owners, diagnostics);
    }
}

pub(super) fn validate_schedule_target(
    ir: &CompilerIr,
    target: ScheduleTarget,
    nodes: &[NodeId],
    diagnostics: &mut Vec<Diagnostic>,
) {
    match target {
        ScheduleTarget::Node(target_node) => {
            if nodes != [target_node] {
                diagnostics.push(Diagnostic::error(
                    "invalid_schedule_target",
                    "a node schedule target must match its single scheduled node",
                    Some(target_node),
                ));
            }
        }
        ScheduleTarget::Region(region_id) => {
            let region = ir
                .fusion_regions()
                .iter()
                .find(|region| region.id() == region_id);
            if region.is_none_or(|region| region.nodes() != nodes) {
                diagnostics.push(Diagnostic::error(
                    "invalid_schedule_target",
                    "a region schedule must contain exactly the fusion region's nodes",
                    nodes.first().copied(),
                ));
            }
        }
    }
}

pub(super) fn validate_schedule_shape_metadata(
    schedule: &crate::ir::Schedule,
    ir: &CompilerIr,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let Some(output) = schedule.nodes().last().and_then(|node| ir.node(*node)) else {
        return;
    };
    let TensorType { shape, .. } = &output.ty;
    let rank = shape.len();
    if schedule.tile_sizes().len() != rank || schedule.tile_sizes().contains(&0) {
        diagnostics.push(Diagnostic::error(
            "invalid_schedule_tiles",
            "schedule tiles must be positive and match the scheduled output rank",
            Some(output.id),
        ));
    }
    let mut loop_order = schedule.loop_order().to_vec();
    loop_order.sort_unstable();
    if loop_order != (0..rank).collect::<Vec<_>>() {
        diagnostics.push(Diagnostic::error(
            "invalid_schedule_loop_order",
            "schedule loop order must be a permutation of the output dimensions",
            Some(output.id),
        ));
    }
    let mut parallel = BTreeSet::new();
    for axis in schedule.parallel_axes() {
        if *axis >= rank || !parallel.insert(*axis) {
            diagnostics.push(Diagnostic::error(
                "invalid_schedule_parallel_axes",
                "parallel axes must be unique output dimensions",
                Some(output.id),
            ));
        }
    }
    for (node, space) in schedule.memory_placements() {
        if *space == MemorySpace::Constant {
            diagnostics.push(Diagnostic::error(
                "illegal_memory_placement",
                "computed tensors cannot be written to read-only constant memory",
                Some(*node),
            ));
        }
    }
}

pub(super) fn validate_schedule_dependency_order(
    ir: &CompilerIr,
    owners: &BTreeMap<NodeId, usize>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for node in ir.nodes() {
        let Some(consumer) = owners.get(&node.id).copied() else {
            continue;
        };
        for operand in node.op.operands() {
            if let Some(producer) = owners.get(&operand).copied()
                && producer > consumer
            {
                diagnostics.push(Diagnostic::error(
                    "invalid_schedule_order",
                    format!(
                        "schedule {consumer} depends on later schedule {producer} through operand {operand}"
                    ),
                    Some(node.id),
                ));
            }
        }
    }
}

pub(super) fn validate_schedule_coverage(
    ir: &CompilerIr,
    owners: &BTreeMap<NodeId, usize>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for node in ir.nodes() {
        if !matches!(node.op, Op::Input { .. }) && !owners.contains_key(&node.id) {
            diagnostics.push(Diagnostic::error(
                "missing_schedule",
                format!("computation node {} has no schedule", node.id),
                Some(node.id),
            ));
        }
    }
}
