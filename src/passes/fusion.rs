use crate::ir::{
    CompilerIr, Diagnostic, Dim, Directive, FusionKind, FusionRegion, Node, NodeId, Op, RegionId,
    broadcast_shapes,
};
use crate::passes::{
    DecisionOutcome, IrLayer, Pass, PassContract, PassReport, TransformationDecision,
};
use std::collections::{BTreeMap, BTreeSet};

/// Analyzes simple elementwise producer-consumer chains and records fusion regions.
pub(crate) struct FusionAnalysis;

type Consumers = BTreeMap<NodeId, Vec<NodeId>>;

impl Pass for FusionAnalysis {
    fn contract(&self) -> PassContract {
        PassContract {
            name: "fusion-analysis",
            input_layer: IrLayer::HighLevelTensor,
            output_layer: IrLayer::HighLevelTensor,
            required_invariants: &[
                "valid canonical high-level tensor IR",
                "directives have been resolved",
            ],
            guaranteed_invariants: &[
                "fusion regions are disjoint",
                "required multi-node fusion groups are represented or diagnosed",
                "automatic regions are conservative linear elementwise or matmul-epilogue chains",
            ],
            modifies_semantics: false,
            modifies_numerics: false,
            observes_user_directives: true,
            required: true,
        }
    }

    fn run(&self, ir: &mut CompilerIr, report: &mut PassReport) -> Result<(), Vec<Diagnostic>> {
        ir.fusion_regions.clear();
        ir.schedules.clear();
        let consumers = build_consumers(ir);
        report_rejected_elementwise_edges(ir, &consumers, report);

        let mut diagnostics = Vec::new();
        let mut assigned = BTreeMap::new();
        let mut regions = Vec::new();
        create_required_regions(
            ir,
            &consumers,
            &mut assigned,
            &mut regions,
            &mut diagnostics,
            report,
        );
        if !diagnostics.is_empty() {
            return Err(diagnostics);
        }

        create_automatic_matmul_epilogue_regions(
            ir,
            &consumers,
            &mut assigned,
            &mut regions,
            report,
        );
        create_automatic_regions(ir, &consumers, &mut assigned, &mut regions, report);
        ir.fusion_regions = regions;
        Ok(())
    }
}

fn build_consumers(ir: &CompilerIr) -> Consumers {
    let mut consumers = Consumers::new();
    for node in &ir.nodes {
        for operand in node.op.operands() {
            let node_consumers = consumers.entry(operand).or_default();
            if !node_consumers.contains(&node.id) {
                node_consumers.push(node.id);
            }
        }
    }
    consumers
}

fn create_required_regions(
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

        let sorted_nodes = nodes.iter().copied().collect::<Vec<_>>();
        let analyzed = validate_group_operations(ir, &sorted_nodes).and_then(|epilogue_group| {
            expand_required_group(ir, consumers, &sorted_nodes, epilogue_group).and_then(
                |region_nodes| {
                    validate_required_chain(consumers, &region_nodes, assigned)?;
                    Ok((region_nodes, epilogue_group))
                },
            )
        });

        let (ordered, epilogue_group) = match analyzed {
            Ok((region_nodes, epilogue_group)) => (
                region_nodes.iter().copied().collect::<Vec<_>>(),
                epilogue_group,
            ),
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

fn validate_group_operations(ir: &CompilerIr, sorted_nodes: &[NodeId]) -> Result<bool, String> {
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

fn expand_required_group(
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

fn validate_required_chain(
    consumers: &Consumers,
    region_nodes: &BTreeSet<NodeId>,
    assigned: &BTreeMap<NodeId, String>,
) -> Result<(), String> {
    let ordered = region_nodes.iter().copied().collect::<Vec<_>>();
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

fn create_automatic_matmul_epilogue_regions(
    ir: &CompilerIr,
    consumers: &Consumers,
    assigned: &mut BTreeMap<NodeId, String>,
    regions: &mut Vec<FusionRegion>,
    report: &mut PassReport,
) {
    for node in &ir.nodes {
        if !matches!(node.op, Op::Matmul { .. }) || assigned.contains_key(&node.id) {
            continue;
        }

        let root_shape = node.ty.shape.clone();
        let mut chain = vec![node.id];
        let mut current = node.id;
        while let Some(next) = single_consumer(consumers, current) {
            if assigned.contains_key(&next)
                || matmul_epilogue_edge_rejection(ir, consumers, current, next, &root_shape)
                    .is_some()
            {
                break;
            }
            chain.push(next);
            current = next;
        }

        if chain.len() > 1 {
            for node in &chain {
                assigned.insert(*node, "automatic".to_string());
            }
            let region_id = RegionId::new(regions.len());
            regions.push(FusionRegion::new(
                region_id,
                FusionKind::MatmulEpilogue,
                chain.clone(),
                None,
            ));
            report.push_decision(TransformationDecision::new(
                DecisionOutcome::AppliedLegalProfitable,
                region_id.to_string(),
                "fusing this matmul epilogue avoids materializing the matmul result before pointwise operations",
                chain,
            ));
        }
    }
}

fn create_automatic_regions(
    ir: &CompilerIr,
    consumers: &Consumers,
    assigned: &mut BTreeMap<NodeId, String>,
    regions: &mut Vec<FusionRegion>,
    report: &mut PassReport,
) {
    for node in &ir.nodes {
        if !is_elementwise(node) || assigned.contains_key(&node.id) {
            continue;
        }
        if has_fusible_incoming_edge(ir, consumers, node.id, assigned) {
            continue;
        }

        let mut chain = vec![node.id];
        let mut current = node.id;
        while let Some(next) = single_consumer(consumers, current) {
            if assigned.contains_key(&next)
                || fusion_edge_rejection(ir, consumers, current, next).is_some()
            {
                break;
            }
            chain.push(next);
            current = next;
        }

        if chain.len() > 1 {
            for node in &chain {
                assigned.insert(*node, "automatic".to_string());
            }
            let region_id = RegionId::new(regions.len());
            regions.push(FusionRegion::new(
                region_id,
                FusionKind::ElementwiseChain,
                chain.clone(),
                None,
            ));
            report.push_decision(TransformationDecision::new(
                DecisionOutcome::AppliedLegalProfitable,
                region_id.to_string(),
                "fusing this linear elementwise chain avoids intermediate memory traffic",
                chain,
            ));
        }
    }
}

fn report_rejected_elementwise_edges(
    ir: &CompilerIr,
    consumers: &Consumers,
    report: &mut PassReport,
) {
    for node in &ir.nodes {
        if matches!(node.op, Op::Matmul { .. }) {
            for consumer in consumers.get(&node.id).into_iter().flatten() {
                if !is_elementwise(node_at(ir, *consumer)) {
                    continue;
                }
                if let Some((outcome, reason)) = matmul_epilogue_edge_rejection(
                    ir,
                    consumers,
                    node.id,
                    *consumer,
                    &node.ty.shape,
                ) {
                    report.push_decision(TransformationDecision::new(
                        outcome,
                        format!("edge:{}->{}", node.id, consumer),
                        reason,
                        vec![node.id, *consumer],
                    ));
                }
            }
        }
        if !is_elementwise(node) {
            continue;
        }
        for consumer in consumers.get(&node.id).into_iter().flatten() {
            if !is_elementwise(node_at(ir, *consumer)) {
                continue;
            }
            if let Some((outcome, reason)) =
                fusion_edge_rejection(ir, consumers, node.id, *consumer)
            {
                report.push_decision(TransformationDecision::new(
                    outcome,
                    format!("edge:{}->{}", node.id, consumer),
                    reason,
                    vec![node.id, *consumer],
                ));
            }
        }
    }
}

fn required_groups(ir: &CompilerIr) -> BTreeMap<String, BTreeSet<NodeId>> {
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

fn linear_path(
    ir: &CompilerIr,
    consumers: &Consumers,
    start: NodeId,
    end: NodeId,
) -> Option<Vec<NodeId>> {
    let mut path = vec![start];
    let mut current = start;
    for _ in 0..ir.nodes.len() {
        if current == end {
            return Some(path);
        }
        let next = single_consumer(consumers, current)?;
        if !is_elementwise(node_at(ir, next)) {
            return None;
        }
        path.push(next);
        current = next;
    }
    None
}

fn is_contiguous_chain(consumers: &Consumers, nodes: &[NodeId]) -> bool {
    nodes.windows(2).all(|pair| {
        consumers
            .get(&pair[0])
            .is_some_and(|next| next.len() == 1 && next[0] == pair[1])
    })
}

fn has_fusible_incoming_edge(
    ir: &CompilerIr,
    consumers: &Consumers,
    node: NodeId,
    assigned: &BTreeMap<NodeId, String>,
) -> bool {
    node_at(ir, node).op.operands().iter().any(|producer| {
        is_elementwise(node_at(ir, *producer))
            && !assigned.contains_key(producer)
            && fusion_edge_rejection(ir, consumers, *producer, node).is_none()
    })
}

fn matmul_epilogue_edge_rejection(
    ir: &CompilerIr,
    consumers: &Consumers,
    producer: NodeId,
    consumer: NodeId,
    root_shape: &[Dim],
) -> Option<(DecisionOutcome, &'static str)> {
    let producer_node = node_at(ir, producer);
    let consumer_node = node_at(ir, consumer);
    if !is_elementwise(consumer_node) {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "matmul epilogue fusion supports only unary and binary pointwise operations",
        ));
    }
    if !matches!(producer_node.op, Op::Matmul { .. }) && !is_elementwise(producer_node) {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "matmul epilogue chains must start at a matmul and continue pointwise",
        ));
    }
    if has_no_fuse(ir, producer) || has_no_fuse(ir, consumer) {
        return Some((
            DecisionOutcome::RejectedUserForbidden,
            "an operation carries a no_fuse constraint",
        ));
    }
    if is_graph_output(ir, producer) {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "producer is a graph output and must remain materialized",
        ));
    }
    if consumer_node.ty.shape != root_shape {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "epilogue operations must preserve the matmul output shape",
        ));
    }
    if consumers.get(&producer).is_none_or(|next| next.len() != 1) {
        return Some((
            DecisionOutcome::RejectedUnprofitable,
            "epilogue producer has multiple consumers and duplicating arithmetic is not conservative",
        ));
    }

    match &consumer_node.op {
        Op::Unary { input, .. } if *input == producer => None,
        Op::Binary { lhs, rhs, .. } => {
            let uses_producer = *lhs == producer || *rhs == producer;
            if !uses_producer {
                return Some((
                    DecisionOutcome::RejectedIllegal,
                    "binary epilogue operations must consume the linear chain value",
                ));
            }
            for operand in [*lhs, *rhs] {
                if operand == producer {
                    continue;
                }
                let operand_shape = &node_at(ir, operand).ty.shape;
                let compatible = broadcast_shapes(operand_shape, root_shape)
                    .is_ok_and(|shape| shape == root_shape);
                if !compatible {
                    return Some((
                        DecisionOutcome::RejectedIllegal,
                        "binary epilogue operands must broadcast exactly to the matmul output shape",
                    ));
                }
            }
            None
        }
        _ => Some((
            DecisionOutcome::RejectedIllegal,
            "epilogue operations must consume the linear chain value",
        )),
    }
}

fn fusion_edge_rejection(
    ir: &CompilerIr,
    consumers: &Consumers,
    producer: NodeId,
    consumer: NodeId,
) -> Option<(DecisionOutcome, &'static str)> {
    let producer_node = node_at(ir, producer);
    let consumer_node = node_at(ir, consumer);
    if !is_elementwise(producer_node) || !is_elementwise(consumer_node) {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "only unary and binary elementwise operations are supported",
        ));
    }
    if has_no_fuse(ir, producer) || has_no_fuse(ir, consumer) {
        return Some((
            DecisionOutcome::RejectedUserForbidden,
            "an operation carries a no_fuse constraint",
        ));
    }
    if is_graph_output(ir, producer) {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "producer is a graph output and must remain materialized",
        ));
    }
    if producer_node.ty.shape != consumer_node.ty.shape {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "initial fusion requires producer and consumer output shapes to match exactly",
        ));
    }
    if consumers.get(&producer).is_none_or(|next| next.len() != 1) {
        return Some((
            DecisionOutcome::RejectedUnprofitable,
            "producer has multiple consumers and duplicating arithmetic is not conservative",
        ));
    }
    if elementwise_producer_count(ir, consumer_node) != 1 {
        return Some((
            DecisionOutcome::RejectedIllegal,
            "consumer has multiple elementwise producers and tree fusion is not supported yet",
        ));
    }
    None
}

fn elementwise_producer_count(ir: &CompilerIr, node: &Node) -> usize {
    let mut producers = node
        .op
        .operands()
        .into_iter()
        .filter(|operand| is_elementwise(node_at(ir, *operand)))
        .collect::<Vec<_>>();
    producers.sort();
    producers.dedup();
    producers.len()
}

fn single_consumer(consumers: &Consumers, node: NodeId) -> Option<NodeId> {
    let next = consumers.get(&node)?;
    (next.len() == 1).then_some(next[0])
}

fn node_at(ir: &CompilerIr, id: NodeId) -> &Node {
    &ir.nodes[id.index()]
}

fn is_elementwise(node: &Node) -> bool {
    matches!(node.op, Op::Unary { .. } | Op::Binary { .. })
}

fn is_graph_output(ir: &CompilerIr, node: NodeId) -> bool {
    ir.outputs.iter().any(|(_, output)| *output == node)
}

fn has_no_fuse(ir: &CompilerIr, node: NodeId) -> bool {
    ir.directives
        .get(&node)
        .is_some_and(|directives| directives.contains(&Directive::NoFuse))
}
