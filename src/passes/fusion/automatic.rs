use super::chain::{Consumers, single_consumer};
use super::legality::{
    fusion_edge_rejection, has_fusible_incoming_edge, is_elementwise,
    matmul_epilogue_edge_rejection,
};
use crate::ir::{CompilerIr, FusionKind, FusionRegion, NodeId, Op, RegionId};
use crate::passes::{DecisionOutcome, PassReport, TransformationDecision};
use std::collections::BTreeMap;

pub(super) fn create_automatic_matmul_epilogue_regions(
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

pub(super) fn create_automatic_regions(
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
