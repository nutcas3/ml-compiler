use super::automatic::{create_automatic_matmul_epilogue_regions, create_automatic_regions};
use super::chain::build_consumers;
use super::decisions::report_rejected_elementwise_edges;
use super::required::create_required_regions;

use crate::ir::{CompilerIr, Diagnostic, FusionRegion, NodeId};
use crate::passes::{DecisionOutcome, IrLayer, Pass, PassContract, PassReport};
use std::collections::BTreeMap;

/// Analyzes simple elementwise producer-consumer chains and records fusion regions.
pub(crate) struct FusionAnalysis;

impl Pass for FusionAnalysis {
    fn contract(&self) -> PassContract {
        PassContract {
            name: "fusion-analysis",
            input_layer: IrLayer::HighLevelTensor,
            output_layer: IrLayer::HighLevelTensor,
            dependencies: &["dead-code-elimination", "directive-resolution"],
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
            report_outcomes: &[
                DecisionOutcome::AppliedUserRequired,
                DecisionOutcome::AppliedLegalProfitable,
                DecisionOutcome::RejectedUserForbidden,
                DecisionOutcome::RejectedIllegal,
                DecisionOutcome::RejectedUnprofitable,
            ],
        }
    }

    fn run(&self, ir: &mut CompilerIr, report: &mut PassReport) -> Result<(), Vec<Diagnostic>> {
        ir.fusion_regions.clear();
        ir.schedules.clear();
        let consumers = build_consumers(ir);
        report_rejected_elementwise_edges(ir, &consumers, report);

        let mut diagnostics = Vec::new();
        let mut assigned = BTreeMap::<NodeId, String>::new();
        let mut regions = Vec::<FusionRegion>::new();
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
