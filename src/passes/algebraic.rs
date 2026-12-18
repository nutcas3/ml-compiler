use crate::ir::{CompilerIr, Diagnostic, Op};
use crate::passes::{
    DecisionOutcome, IrLayer, Pass, PassContract, PassReport, TransformationDecision,
    rewrite::rewrite_bypassing_nodes,
};

/// Applies conservative, numerics-preserving algebraic simplifications.
pub(crate) struct AlgebraicSimplification;

impl Pass for AlgebraicSimplification {
    fn contract(&self) -> PassContract {
        PassContract {
            name: "algebraic-simplification",
            input_layer: IrLayer::HighLevelTensor,
            output_layer: IrLayer::HighLevelTensor,
            dependencies: &["canonicalization"],
            required_invariants: &["valid canonical high-level tensor IR"],
            guaranteed_invariants: &[
                "valid high-level tensor IR",
                "redundant dtype casts are removed",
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
        let result = rewrite_bypassing_nodes(ir, |_node, op, emitted| match op {
            Op::Cast { input, dtype } if emitted_node(emitted, *input).ty.dtype == *dtype => {
                Some(*input)
            }
            _ => None,
        });

        for node in result.directive_preserved_nodes {
            report.push_decision(TransformationDecision::new(
                DecisionOutcome::RejectedUserForbidden,
                format!("node:{node}"),
                "preserved a redundant cast because it carries user directives",
                vec![node],
            ));
        }
        for node in result.removed_nodes {
            report.push_decision(TransformationDecision::new(
                DecisionOutcome::AppliedCanonicalization,
                format!("node:{node}"),
                "removed a cast whose input already had the target dtype",
                vec![node],
            ));
        }
        Ok(())
    }
}

fn emitted_node(emitted: &[crate::ir::Node], id: crate::ir::NodeId) -> &crate::ir::Node {
    emitted
        .iter()
        .find(|node| node.id == id)
        .expect("canonical operands are emitted before their consumers")
}
