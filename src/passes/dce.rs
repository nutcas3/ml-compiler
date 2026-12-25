use crate::ir::{CompilerIr, Diagnostic, NodeId, Op};
use crate::passes::{
    DecisionOutcome, IrLayer, Pass, PassContract, PassReport, TransformationDecision,
    rewrite::compact_nodes,
};
use std::collections::BTreeSet;

/// Removes operations that cannot affect any declared graph output.
///
/// Input nodes are interface roots and are never discarded. Nodes carrying
/// explicit user directives are also treated as roots so user intent is never
/// silently discarded by dead-code elimination.
pub(crate) struct DeadCodeElimination;

impl Pass for DeadCodeElimination {
    fn contract(&self) -> PassContract {
        PassContract {
            name: "dead-code-elimination",
            input_layer: IrLayer::HighLevelTensor,
            output_layer: IrLayer::HighLevelTensor,
            dependencies: &["directive-resolution"],
            required_invariants: &["valid high-level tensor IR"],
            guaranteed_invariants: &[
                "valid high-level tensor IR",
                "all retained operations can affect an output, input, or user-directed node",
            ],
            modifies_semantics: false,
            modifies_numerics: false,
            observes_user_directives: true,
            required: true,
            report_outcomes: &[DecisionOutcome::AppliedLegalProfitable],
        }
    }

    fn run(&self, ir: &mut CompilerIr, report: &mut PassReport) -> Result<(), Vec<Diagnostic>> {
        let keep = live_nodes(ir);
        let result = compact_nodes(ir, &keep);

        for node in result.removed_nodes {
            report.push_decision(TransformationDecision::new(
                DecisionOutcome::AppliedLegalProfitable,
                format!("node:{node}"),
                "removed an operation unreachable from outputs, inputs, and user-directed roots",
                vec![node],
            ));
        }
        Ok(())
    }
}

fn live_nodes(ir: &CompilerIr) -> BTreeSet<NodeId> {
    let mut worklist = ir
        .outputs
        .iter()
        .map(|(_, node)| *node)
        .chain(ir.directives.keys().copied())
        .chain(
            ir.nodes
                .iter()
                .filter(|node| matches!(node.op, Op::Input { .. }))
                .map(|node| node.id),
        )
        .collect::<Vec<_>>();
    let mut keep = BTreeSet::new();

    while let Some(node_id) = worklist.pop() {
        if !keep.insert(node_id) {
            continue;
        }
        if let Some(node) = ir.node(node_id) {
            node.op.for_each_operand(|operand| worklist.push(operand));
        }
    }

    keep
}
