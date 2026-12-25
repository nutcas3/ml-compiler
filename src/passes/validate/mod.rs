mod schedule;

use schedule::validate_schedules;

use crate::dsl::validation::validate_graph_parts;
use crate::ir::{CompilerIr, Diagnostic, FusionKind, NodeId, Op, attach_provenance};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn validate_compiler_ir(ir: &CompilerIr, require_schedules: bool) -> Vec<Diagnostic> {
    let mut diagnostics = validate_graph_parts(ir.nodes(), ir.outputs());
    validate_directive_references(ir, &mut diagnostics);
    validate_fusion_regions(ir, &mut diagnostics);
    validate_schedules(ir, require_schedules, &mut diagnostics);
    attach_provenance(ir.nodes(), diagnostics)
}

fn validate_directive_references(ir: &CompilerIr, diagnostics: &mut Vec<Diagnostic>) {
    for node in ir.directives().keys() {
        if ir.node(*node).is_none() {
            diagnostics.push(Diagnostic::error(
                "invalid_directive_target",
                format!("directives reference missing node {node}"),
                Some(*node),
            ));
        }
    }
}

fn validate_fusion_regions(ir: &CompilerIr, diagnostics: &mut Vec<Diagnostic>) {
    let mut owners = BTreeMap::<NodeId, crate::ir::RegionId>::new();
    for (position, region) in ir.fusion_regions().iter().enumerate() {
        if region.id().index() != position {
            diagnostics.push(Diagnostic::error(
                "invalid_fusion_region_id",
                "fusion region IDs must be dense in deterministic region order",
                region.nodes().first().copied(),
            ));
        }
        if region.nodes().len() < 2 {
            diagnostics.push(Diagnostic::error(
                "invalid_fusion_region",
                "fusion regions must contain at least two operations",
                region.nodes().first().copied(),
            ));
        }
        validate_region_kind(ir, region.kind(), region.nodes(), diagnostics);
        validate_region_shape_types(ir, region.nodes(), diagnostics);

        let mut members = BTreeSet::new();
        for node in region.nodes() {
            if !members.insert(*node) {
                diagnostics.push(Diagnostic::error(
                    "invalid_fusion_region",
                    format!("fusion region contains node {node} more than once"),
                    Some(*node),
                ));
            }
            let Some(ir_node) = ir.node(*node) else {
                diagnostics.push(Diagnostic::error(
                    "invalid_fusion_region",
                    format!("fusion region references missing node {node}"),
                    Some(*node),
                ));
                continue;
            };
            if matches!(ir_node.op, Op::Input { .. }) {
                diagnostics.push(Diagnostic::error(
                    "invalid_fusion_region",
                    "input nodes cannot be fusion-region computation members",
                    Some(*node),
                ));
            }
            if owners.insert(*node, region.id()).is_some() {
                diagnostics.push(Diagnostic::error(
                    "overlapping_fusion_regions",
                    format!("node {node} belongs to multiple fusion regions"),
                    Some(*node),
                ));
            }
        }
        for pair in region.nodes().windows(2) {
            let consumer = ir.node(pair[1]);
            if consumer.is_none_or(|node| !node.op.operands().contains(&pair[0])) {
                diagnostics.push(Diagnostic::error(
                    "invalid_fusion_region_order",
                    format!(
                        "fusion region members {} and {} are not adjacent producer-consumer operations",
                        pair[0], pair[1]
                    ),
                    Some(pair[1]),
                ));
            }
        }
    }
}

fn validate_region_kind(
    ir: &CompilerIr,
    kind: FusionKind,
    nodes: &[NodeId],
    diagnostics: &mut Vec<Diagnostic>,
) {
    let elementwise =
        |node: &crate::ir::Node| matches!(node.op, Op::Unary { .. } | Op::Binary { .. });
    match kind {
        FusionKind::ElementwiseChain => {
            for node in nodes {
                if ir.node(*node).is_some_and(|node| !elementwise(node)) {
                    diagnostics.push(Diagnostic::error(
                        "invalid_fusion_region_kind",
                        "elementwise fusion regions may contain only unary and binary operations",
                        Some(*node),
                    ));
                }
            }
        }
        FusionKind::MatmulEpilogue => {
            if nodes
                .first()
                .and_then(|node| ir.node(*node))
                .is_none_or(|node| !matches!(node.op, Op::Matmul { .. }))
            {
                diagnostics.push(Diagnostic::error(
                    "invalid_fusion_region_kind",
                    "matmul epilogue regions must start with a matmul operation",
                    nodes.first().copied(),
                ));
            }
            for node in nodes.iter().skip(1) {
                if ir.node(*node).is_some_and(|node| !elementwise(node)) {
                    diagnostics.push(Diagnostic::error(
                        "invalid_fusion_region_kind",
                        "matmul epilogues may contain only pointwise operations after the root",
                        Some(*node),
                    ));
                }
            }
        }
    }
}

fn validate_region_shape_types(
    ir: &CompilerIr,
    nodes: &[NodeId],
    diagnostics: &mut Vec<Diagnostic>,
) {
    let Some(first) = nodes.first().and_then(|node| ir.node(*node)) else {
        return;
    };
    for node in nodes.iter().skip(1) {
        if let Some(other) = ir.node(*node)
            && other.ty.shape != first.ty.shape
        {
            diagnostics.push(Diagnostic::error(
                "invalid_fusion_region_shape",
                "fusion-region members must preserve one output shape in the current implementation",
                Some(*node),
            ));
        }
    }
}

#[cfg(test)]
mod tests;
