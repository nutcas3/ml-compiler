use super::chain::{Consumers, is_contiguous_chain, linear_path};
use super::legality::{
    fusion_edge_rejection, is_elementwise, matmul_epilogue_edge_rejection, node_at,
};
use crate::ir::{
    CompilerIr, Diagnostic, Directive, FusionKind, FusionRegion, NodeId, Op, RegionId,
};
use crate::passes::{DecisionOutcome, PassReport, TransformationDecision};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn create_required_regions(
    ir: &CompilerIr,
    consumers: &Consumers,
    assigned: &mut BTreeMap<NodeId, String>,
    regions: &mut Vec<FusionRegion>,
    diagnostics: &mut Vec<Diagnostic>,
    report: &mut PassReport,
) {
    for (group, nodes) in required_groups(ir) {
        if nodes.len() == 1 {
            continue;
        }

        let sorted_nodes = arena_sorted_nodes(ir, &nodes);
        let analyzed = validate_group_operations(ir, &sorted_nodes).and_then(|epilogue_group| {
            expand_required_group(ir, consumers, &sorted_nodes, epilogue_group).and_then(
                |region_nodes| {
                    validate_required_chain(ir, consumers, &region_nodes, assigned)?;
                    Ok((region_nodes, epilogue_group))
                },
            )
        });

        let (ordered, epilogue_group) = match analyzed {
            Ok((region_nodes, epilogue_group)) => {
                (arena_sorted_nodes(ir, &region_nodes), epilogue_group)
            }
            Err(reason) => {
                diagnostics.push(Diagnostic::error(
                    "illegal_fusion_group",
                    format!("fusion group '{group}' cannot be satisfied: {reason}"),
                    sorted_nodes.first().copied(),
                ));
                continue;
            }
        };

        for node in &ordered {
            assigned.insert(*node, group.clone());
        }
        let region_id = RegionId::new(regions.len());
        regions.push(FusionRegion::new(
            region_id,
            if epilogue_group {
                FusionKind::MatmulEpilogue
            } else {
                FusionKind::ElementwiseChain
            },
            ordered.clone(),
            Some(group.clone()),
        ));
        report.push_decision(TransformationDecision::new(
            DecisionOutcome::AppliedUserRequired,
            format!("fusion-group:{group}"),
            "formed an explicit region required by a user fusion group",
            ordered,
        ));
    }
}

pub(super) fn validate_group_operations(
    ir: &CompilerIr,
    sorted_nodes: &[NodeId],
) -> Result<bool, String> {
    let matmul_count = sorted_nodes
        .iter()
        .filter(|node| matches!(node_at(ir, **node).op, Op::Matmul { .. }))
        .count();
    if matmul_count > 1 {
        return Err("a fusion group can contain at most one matmul root operation".to_string());
    }
    let epilogue_group = matmul_count == 1;
    if epilogue_group && !matches!(node_at(ir, sorted_nodes[0]).op, Op::Matmul { .. }) {
        return Err(
            "a matmul epilogue fusion group must be ordered after its matmul root".to_string(),
        );
    }

    for node in sorted_nodes {
        let operation = node_at(ir, *node);
        let supported = is_elementwise(operation)
            || (epilogue_group && matches!(operation.op, Op::Matmul { .. }));
        if !supported {
            return Err(format!(
                "operation {node} is not supported in elementwise or matmul-epilogue fusion groups"
            ));
        }
    }
    Ok(epilogue_group)
}

pub(super) fn expand_required_group(
    ir: &CompilerIr,
    consumers: &Consumers,
    sorted_nodes: &[NodeId],
    epilogue_group: bool,
) -> Result<BTreeSet<NodeId>, String> {
    let root_shape = node_at(ir, sorted_nodes[0]).ty.shape.clone();
    let mut region_nodes = BTreeSet::new();
    for pair in sorted_nodes.windows(2) {
        let Some(path) = linear_path(ir, consumers, pair[0], pair[1]) else {
            return Err(format!(
                "operations {} and {} are not connected by a single linear elementwise chain",
                pair[0], pair[1]
            ));
        };
        for edge in path.windows(2) {
            let rejection = if epilogue_group {
                matmul_epilogue_edge_rejection(ir, consumers, edge[0], edge[1], &root_shape)
            } else {
                fusion_edge_rejection(ir, consumers, edge[0], edge[1])
            };
            if let Some((_, reason)) = rejection {
                return Err(format!(
                    "fusion across edge {} -> {} is illegal: {reason}",
                    edge[0], edge[1]
                ));
            }
        }
        region_nodes.extend(path);
    }
    Ok(region_nodes)
}

pub(super) fn validate_required_chain(
    ir: &CompilerIr,
    consumers: &Consumers,
    region_nodes: &BTreeSet<NodeId>,
    assigned: &BTreeMap<NodeId, String>,
) -> Result<(), String> {
    let ordered = arena_sorted_nodes(ir, region_nodes);
    if !is_contiguous_chain(consumers, &ordered) {
        return Err("fusion group members do not form one contiguous linear chain".to_string());
    }
    for node in &ordered {
        if let Some(other_group) = assigned.get(node) {
            return Err(format!(
                "fusion chain overlaps with required group '{other_group}' at {node}"
            ));
        }
    }
    Ok(())
}

fn arena_sorted_nodes(ir: &CompilerIr, nodes: &BTreeSet<NodeId>) -> Vec<NodeId> {
    let positions = ir
        .nodes
        .iter()
        .enumerate()
        .map(|(position, node)| (node.id, position))
        .collect::<BTreeMap<_, _>>();
    let mut ordered = nodes.iter().copied().collect::<Vec<_>>();
    ordered.sort_by_key(|node| (positions.get(node).copied().unwrap_or(usize::MAX), *node));
    ordered
}

pub(super) fn required_groups(ir: &CompilerIr) -> BTreeMap<String, BTreeSet<NodeId>> {
    let mut groups = BTreeMap::<String, BTreeSet<NodeId>>::new();
    for (node, directives) in &ir.directives {
        for directive in directives {
            if let Directive::FuseGroup(name) = directive {
                groups.entry(name.clone()).or_default().insert(*node);
            }
        }
    }
    groups
}
