mod builder;
mod heuristics;
mod ordering;

use builder::{build_schedule, report_schedule};
use ordering::order_schedules_topologically;

use crate::ir::{CompilerIr, Diagnostic, FusionKind, Op, ScheduleId, ScheduleTarget};
use crate::passes::{IrLayer, Pass, PassContract, PassReport};
use std::collections::{BTreeMap, BTreeSet};

/// Derives initial loop, tiling, and memory-placement metadata for executable operations.
pub(crate) struct ScheduleAnalysis;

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
