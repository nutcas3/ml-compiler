use crate::ir::{CompilerIr, NodeId, RegionId, ScheduleId};
use std::collections::BTreeMap;

/// One deterministic structural difference between two compiler IR snapshots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IrChange {
    /// A node exists after the pass but not before it.
    NodeAdded(NodeId),
    /// A node existed before the pass but not after it.
    NodeRemoved(NodeId),
    /// A surviving node's operation, type, or provenance changed.
    NodeModified(NodeId),
    /// An output name exists after the pass but not before it.
    OutputAdded(String),
    /// An output name existed before the pass but not after it.
    OutputRemoved(String),
    /// An output name changed which node it references.
    OutputModified(String),
    /// A node gained a directive entry.
    DirectivesAdded(NodeId),
    /// A node lost its complete directive entry.
    DirectivesRemoved(NodeId),
    /// A node's directive list changed.
    DirectivesModified(NodeId),
    /// A fusion region exists after the pass but not before it.
    FusionRegionAdded(RegionId),
    /// A fusion region existed before the pass but not after it.
    FusionRegionRemoved(RegionId),
    /// A fusion region's kind, membership, or required-group metadata changed.
    FusionRegionModified(RegionId),
    /// A schedule exists after the pass but not before it.
    ScheduleAdded(ScheduleId),
    /// A schedule existed before the pass but not after it.
    ScheduleRemoved(ScheduleId),
    /// A schedule's target or execution metadata changed.
    ScheduleModified(ScheduleId),
}

/// A deterministic diff between IR snapshots captured around one pass.
///
/// Changes are grouped by IR entity kind and sorted by stable identifier or
/// output name within each group. Node identity stability makes removed and
/// surviving nodes meaningful across pass boundaries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IrDiff {
    changes: Vec<IrChange>,
}

impl IrDiff {
    /// Returns all structural changes in deterministic order.
    #[must_use]
    pub fn changes(&self) -> &[IrChange] {
        &self.changes
    }

    /// Returns whether the pass made no observable structural IR change.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.changes.is_empty()
    }
}

pub(crate) fn diff_ir(before: &CompilerIr, after: &CompilerIr) -> IrDiff {
    let mut changes = Vec::new();
    diff_nodes(before, after, &mut changes);
    diff_outputs(before, after, &mut changes);
    diff_directives(before, after, &mut changes);
    diff_fusion_regions(before, after, &mut changes);
    diff_schedules(before, after, &mut changes);
    IrDiff { changes }
}

fn diff_nodes(before: &CompilerIr, after: &CompilerIr, changes: &mut Vec<IrChange>) {
    let before_nodes = before
        .nodes()
        .iter()
        .map(|node| (node.id, node))
        .collect::<BTreeMap<_, _>>();
    let after_nodes = after
        .nodes()
        .iter()
        .map(|node| (node.id, node))
        .collect::<BTreeMap<_, _>>();

    for (id, node) in &after_nodes {
        match before_nodes.get(id) {
            None => changes.push(IrChange::NodeAdded(*id)),
            Some(before_node) if *before_node != *node => {
                changes.push(IrChange::NodeModified(*id));
            }
            Some(_) => {}
        }
    }
    for id in before_nodes.keys() {
        if !after_nodes.contains_key(id) {
            changes.push(IrChange::NodeRemoved(*id));
        }
    }
}

fn diff_outputs(before: &CompilerIr, after: &CompilerIr, changes: &mut Vec<IrChange>) {
    let before_outputs = before.outputs().iter().cloned().collect::<BTreeMap<_, _>>();
    let after_outputs = after.outputs().iter().cloned().collect::<BTreeMap<_, _>>();

    for (name, node) in &after_outputs {
        match before_outputs.get(name) {
            None => changes.push(IrChange::OutputAdded(name.clone())),
            Some(before_node) if before_node != node => {
                changes.push(IrChange::OutputModified(name.clone()));
            }
            Some(_) => {}
        }
    }
    for name in before_outputs.keys() {
        if !after_outputs.contains_key(name) {
            changes.push(IrChange::OutputRemoved(name.clone()));
        }
    }
}

fn diff_directives(before: &CompilerIr, after: &CompilerIr, changes: &mut Vec<IrChange>) {
    for (node, directives) in after.directives() {
        match before.directives().get(node) {
            None => changes.push(IrChange::DirectivesAdded(*node)),
            Some(before_directives) if before_directives != directives => {
                changes.push(IrChange::DirectivesModified(*node));
            }
            Some(_) => {}
        }
    }
    for node in before.directives().keys() {
        if !after.directives().contains_key(node) {
            changes.push(IrChange::DirectivesRemoved(*node));
        }
    }
}

fn diff_fusion_regions(before: &CompilerIr, after: &CompilerIr, changes: &mut Vec<IrChange>) {
    let before_regions = before
        .fusion_regions()
        .iter()
        .map(|region| (region.id(), region))
        .collect::<BTreeMap<_, _>>();
    let after_regions = after
        .fusion_regions()
        .iter()
        .map(|region| (region.id(), region))
        .collect::<BTreeMap<_, _>>();

    for (id, region) in &after_regions {
        match before_regions.get(id) {
            None => changes.push(IrChange::FusionRegionAdded(*id)),
            Some(before_region) if *before_region != *region => {
                changes.push(IrChange::FusionRegionModified(*id));
            }
            Some(_) => {}
        }
    }
    for id in before_regions.keys() {
        if !after_regions.contains_key(id) {
            changes.push(IrChange::FusionRegionRemoved(*id));
        }
    }
}

fn diff_schedules(before: &CompilerIr, after: &CompilerIr, changes: &mut Vec<IrChange>) {
    let before_schedules = before
        .schedules()
        .iter()
        .map(|schedule| (schedule.id(), schedule))
        .collect::<BTreeMap<_, _>>();
    let after_schedules = after
        .schedules()
        .iter()
        .map(|schedule| (schedule.id(), schedule))
        .collect::<BTreeMap<_, _>>();

    for (id, schedule) in &after_schedules {
        match before_schedules.get(id) {
            None => changes.push(IrChange::ScheduleAdded(*id)),
            Some(before_schedule) if *before_schedule != *schedule => {
                changes.push(IrChange::ScheduleModified(*id));
            }
            Some(_) => {}
        }
    }
    for id in before_schedules.keys() {
        if !after_schedules.contains_key(id) {
            changes.push(IrChange::ScheduleRemoved(*id));
        }
    }
}
