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
            required_invariants: &["valid canonical high-level tensor IR"],
            guaranteed_invariants: &[
                "valid high-level tensor IR",
                "redundant dtype casts are removed",
            ],
            modifies_semantics: false,
            modifies_numerics: false,
            observes_user_directives: true,
            required: true,
        }
    }

    fn run(&self, ir: &mut CompilerIr, report: &mut PassReport) -> Result<(), Vec<Diagnostic>> {
        let result = rewrite_bypassing_nodes(ir, |_node, op, emitted| match op {
            Op::Cast { input, dtype } if emitted[input.index()].ty.dtype == *dtype => Some(*input),
            _ => None,
        });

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
