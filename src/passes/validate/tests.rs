use super::validate_compiler_ir;
use crate::ir::{
    CompilerIr, DType, Directive, FusionKind, FusionRegion, Node, NodeId, Op, RegionId, TensorType,
    UnaryOp,
};
use std::collections::BTreeMap;

fn node(id: usize, op: Op, shape: &[usize]) -> Node {
    Node {
        id: NodeId::new(id),
        op,
        ty: TensorType {
            dtype: DType::F32,
            shape: shape
                .iter()
                .map(|extent| crate::ir::Dim::Const(*extent))
                .collect(),
        },
        provenance: None,
    }
}

fn valid_ir() -> CompilerIr {
    let input = node(
        0,
        Op::Input {
            name: "x".to_string(),
        },
        &[2],
    );
    let first = node(
        1,
        Op::Unary {
            op: UnaryOp::Relu,
            input: NodeId::new(0),
        },
        &[2],
    );
    let second = node(
        2,
        Op::Unary {
            op: UnaryOp::Exp,
            input: NodeId::new(1),
        },
        &[2],
    );
    CompilerIr::new(
        vec![input, first, second],
        vec![("y".to_string(), NodeId::new(2))],
        BTreeMap::new(),
    )
}

#[test]
fn structurally_valid_ir_has_no_metadata_diagnostics() {
    let ir = valid_ir();
    assert!(validate_compiler_ir(&ir, false).is_empty());
}

#[test]
fn missing_directive_targets_are_structural_diagnostics() {
    let mut ir = valid_ir();
    ir.directives
        .insert(NodeId::new(99), vec![Directive::Deterministic]);
    assert!(
        validate_compiler_ir(&ir, false)
            .iter()
            .any(|diagnostic| diagnostic.code == "invalid_directive_target")
    );
}

#[test]
fn overlapping_fusion_regions_are_structural_diagnostics() {
    let mut ir = valid_ir();
    let nodes = vec![NodeId::new(1), NodeId::new(2)];
    ir.fusion_regions = vec![
        FusionRegion::new(
            RegionId::new(0),
            FusionKind::ElementwiseChain,
            nodes.clone(),
            None,
        ),
        FusionRegion::new(RegionId::new(1), FusionKind::ElementwiseChain, nodes, None),
    ];
    assert!(
        validate_compiler_ir(&ir, false)
            .iter()
            .any(|diagnostic| diagnostic.code == "overlapping_fusion_regions")
    );
}

#[test]
fn final_schedule_validation_requires_computation_coverage() {
    let ir = valid_ir();
    let diagnostics = validate_compiler_ir(&ir, true);
    assert_eq!(
        diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.code == "missing_schedule")
            .count(),
        2
    );
}
