use crate::ir::{CompilerIr, Diagnostic, Op};
use crate::passes::{
    DecisionOutcome, IrLayer, Pass, PassContract, PassReport, TransformationDecision,
    rewrite::rewrite_bypassing_nodes,
};

/// Canonicalizes benign structural variation in high-level tensor IR.
pub(crate) struct Canonicalization;

impl Pass for Canonicalization {
    fn contract(&self) -> PassContract {
        PassContract {
            name: "canonicalization",
            input_layer: IrLayer::HighLevelTensor,
            output_layer: IrLayer::HighLevelTensor,
            dependencies: &[],
            required_invariants: &["valid high-level tensor IR"],
            guaranteed_invariants: &[
                "valid high-level tensor IR",
                "reduction axes are ascending",
                "eligible no-op layout operations are removed",
            ],
            modifies_semantics: false,
            modifies_numerics: false,
            observes_user_directives: true,
            required: true,
            report_outcomes: &[
                DecisionOutcome::AppliedCanonicalization,
                DecisionOutcome::RejectedUserForbidden,
            ],
        }
    }

    fn run(&self, ir: &mut CompilerIr, report: &mut PassReport) -> Result<(), Vec<Diagnostic>> {
        canonicalize_reduce_axes(ir, report);
        let result = rewrite_bypassing_nodes(ir, |node, op, emitted| {
            if is_noop_layout_op(node, op, emitted) {
                Some(op_input(op))
            } else {
                None
            }
        });

        for node in result.directive_preserved_nodes {
            report.push_decision(TransformationDecision::new(
                DecisionOutcome::RejectedUserForbidden,
                format!("node:{node}"),
                "preserved a removable no-op layout operation because it carries user directives",
                vec![node],
            ));
        }
        for node in result.removed_nodes {
            report.push_decision(TransformationDecision::new(
                DecisionOutcome::AppliedCanonicalization,
                format!("node:{node}"),
                "removed a semantics-preserving no-op layout operation",
                vec![node],
            ));
        }
        Ok(())
    }
}

fn canonicalize_reduce_axes(ir: &mut CompilerIr, report: &mut PassReport) {
    for node in &mut ir.nodes {
        if let Op::Reduce { axes, .. } = &mut node.op {
            let mut sorted_axes = axes.clone();
            sorted_axes.sort_unstable();
            if sorted_axes != *axes {
                let node_id = node.id;
                *axes = sorted_axes;
                report.push_decision(TransformationDecision::new(
                    DecisionOutcome::AppliedCanonicalization,
                    format!("node:{node_id}"),
                    "sorted reduction axes into ascending order",
                    vec![node_id],
                ));
            }
        }
    }
}

fn is_noop_layout_op(_node: &crate::ir::Node, op: &Op, emitted: &[crate::ir::Node]) -> bool {
    match op {
        Op::BroadcastTo {
            input,
            target_shape,
        }
        | Op::Reshape {
            input,
            target_shape,
        } => emitted_node(emitted, *input).ty.shape == *target_shape,
        Op::Transpose { input, permutation } => {
            let rank = emitted_node(emitted, *input).ty.shape.len();
            permutation.len() == rank
                && permutation
                    .iter()
                    .enumerate()
                    .all(|(index, axis)| *axis == index)
        }
        _ => false,
    }
}

fn emitted_node(emitted: &[crate::ir::Node], id: crate::ir::NodeId) -> &crate::ir::Node {
    emitted
        .iter()
        .find(|node| node.id == id)
        .expect("canonical operands are emitted before their consumers")
}

fn op_input(op: &Op) -> crate::ir::NodeId {
    match op {
        Op::BroadcastTo { input, .. } | Op::Reshape { input, .. } | Op::Transpose { input, .. } => {
            *input
        }
        _ => unreachable!("layout operation input requested for non-layout operation"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{DType, Dim, Node, NodeId, TensorType};
    use crate::passes::Pass;
    use std::collections::BTreeMap;

    fn ty() -> TensorType {
        TensorType {
            dtype: DType::F32,
            shape: vec![Dim::Const(2)],
        }
    }

    #[test]
    fn canonicalization_is_idempotent_for_supported_rewrites() {
        let input = Node {
            id: NodeId::new(0),
            op: Op::Input {
                name: "x".to_string(),
            },
            ty: ty(),
            provenance: None,
        };
        let reshape = Node {
            id: NodeId::new(1),
            op: Op::Reshape {
                input: input.id,
                target_shape: ty().shape,
            },
            ty: ty(),
            provenance: None,
        };
        let transpose = Node {
            id: NodeId::new(2),
            op: Op::Transpose {
                input: reshape.id,
                permutation: vec![0],
            },
            ty: ty(),
            provenance: None,
        };
        let broadcast = Node {
            id: NodeId::new(3),
            op: Op::BroadcastTo {
                input: transpose.id,
                target_shape: ty().shape,
            },
            ty: ty(),
            provenance: None,
        };
        let mut ir = CompilerIr::new(
            vec![input, reshape, transpose, broadcast],
            vec![("y".to_string(), NodeId::new(3))],
            BTreeMap::new(),
        );
        let pass = Canonicalization;
        let mut first_report = PassReport::new(pass.contract(), ir.nodes().len());
        pass.run(&mut ir, &mut first_report).unwrap();
        assert_eq!(ir.nodes().len(), 1);

        let after_first = ir.clone();
        let mut second_report = PassReport::new(pass.contract(), ir.nodes().len());
        pass.run(&mut ir, &mut second_report).unwrap();

        assert_eq!(ir, after_first);
        assert!(second_report.decisions().is_empty());
    }
}
