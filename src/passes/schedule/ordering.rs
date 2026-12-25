use super::heuristics::node_at;
use crate::ir::{CompilerIr, Diagnostic, Schedule, ScheduleId};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn order_schedules_topologically(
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
