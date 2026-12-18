use crate::ir::{CompilerIr, Diagnostic, ValidationError, attach_provenance};
use crate::passes::{
    PassContract, PassReport, algebraic::AlgebraicSimplification,
    canonicalization::Canonicalization, dce::DeadCodeElimination, directives::DirectiveResolution,
    fusion::FusionAnalysis, schedule::ScheduleAnalysis, validate_compiler_ir,
};

fn validate_pass_dependencies(passes: &[Box<dyn Pass>]) {
    let mut earlier = std::collections::BTreeSet::new();
    for pass in passes {
        let contract = pass.contract();
        for dependency in contract.dependencies {
            assert!(
                earlier.contains(dependency),
                "pass '{}' depends on missing or later pass '{}'",
                contract.name,
                dependency
            );
        }
        assert!(
            earlier.insert(contract.name),
            "duplicate pass name '{}'",
            contract.name
        );
    }
}

fn validate_report_outcomes(
    contract: PassContract,
    report: &PassReport,
) -> Result<(), ValidationError> {
    let diagnostics = report
        .decisions()
        .iter()
        .filter(|decision| !contract.report_outcomes.contains(&decision.outcome()))
        .map(|decision| {
            Diagnostic::error(
                "invalid_pass_report",
                format!(
                    "pass '{}' reported undeclared decision outcome {}",
                    contract.name,
                    decision.outcome()
                ),
                decision.nodes().first().copied(),
            )
        })
        .collect::<Vec<_>>();
    if diagnostics.is_empty() {
        Ok(())
    } else {
        Err(ValidationError::new(diagnostics))
    }
}

pub(crate) trait Pass {
    fn contract(&self) -> PassContract;
    fn run(&self, ir: &mut CompilerIr, report: &mut PassReport) -> Result<(), Vec<Diagnostic>>;
}

pub(crate) struct PassManager {
    passes: Vec<Box<dyn Pass>>,
    validate_after_passes: bool,
    capture_ir_snapshots: bool,
}

impl PassManager {
    pub(crate) fn new(
        passes: Vec<Box<dyn Pass>>,
        validate_after_passes: bool,
        capture_ir_snapshots: bool,
    ) -> Self {
        validate_pass_dependencies(&passes);
        Self {
            passes,
            validate_after_passes,
            capture_ir_snapshots,
        }
    }

    pub(crate) fn phase2(validate_after_passes: bool, capture_ir_snapshots: bool) -> Self {
        Self::new(
            vec![
                Box::new(Canonicalization),
                Box::new(AlgebraicSimplification),
                Box::new(DirectiveResolution),
                Box::new(DeadCodeElimination),
                Box::new(FusionAnalysis),
                Box::new(ScheduleAnalysis),
            ],
            validate_after_passes,
            capture_ir_snapshots,
        )
    }

    pub(crate) fn run(&self, ir: &mut CompilerIr) -> Result<Vec<PassReport>, ValidationError> {
        let mut reports = Vec::with_capacity(self.passes.len());
        for pass in &self.passes {
            let contract = pass.contract();
            let mut report = PassReport::new(contract, ir.nodes.len());
            let snapshot_before = self.capture_ir_snapshots.then(|| ir.clone());
            pass.run(ir, &mut report).map_err(|diagnostics| {
                ValidationError::new(attach_provenance(ir.nodes(), diagnostics))
            })?;
            validate_report_outcomes(contract, &report)?;

            if self.validate_after_passes {
                let diagnostics = validate_compiler_ir(
                    ir,
                    matches!(contract.output_layer, crate::passes::IrLayer::Schedule),
                );
                if !diagnostics.is_empty() {
                    return Err(ValidationError::new(diagnostics));
                }
            }

            let snapshot_after = self.capture_ir_snapshots.then(|| ir.clone());
            report.finish(
                ir.nodes.len(),
                self.validate_after_passes,
                snapshot_before,
                snapshot_after,
            );
            reports.push(report);
        }
        Ok(reports)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{DType, Node, NodeId, Op, TensorType};
    use crate::passes::{DecisionOutcome, IrLayer, TransformationDecision};
    use std::collections::BTreeMap;

    struct ExamplePass {
        name: &'static str,
    }

    impl Pass for ExamplePass {
        fn contract(&self) -> PassContract {
            PassContract {
                name: self.name,
                input_layer: IrLayer::HighLevelTensor,
                output_layer: IrLayer::HighLevelTensor,
                dependencies: match self.name {
                    "second" => &["first"],
                    "dependent" => &["missing"],
                    _ => &[],
                },
                required_invariants: &[],
                guaranteed_invariants: &[],
                modifies_semantics: false,
                modifies_numerics: false,
                observes_user_directives: false,
                required: false,
                report_outcomes: &[DecisionOutcome::Deferred],
            }
        }

        fn run(
            &self,
            _ir: &mut CompilerIr,
            report: &mut PassReport,
        ) -> Result<(), Vec<Diagnostic>> {
            report.push_decision(TransformationDecision::new(
                DecisionOutcome::Deferred,
                self.name,
                "test pass execution",
                Vec::new(),
            ));
            Ok(())
        }
    }

    struct UndeclaredOutcomePass;

    impl Pass for UndeclaredOutcomePass {
        fn contract(&self) -> PassContract {
            PassContract {
                name: "undeclared-outcome",
                input_layer: IrLayer::HighLevelTensor,
                output_layer: IrLayer::HighLevelTensor,
                dependencies: &[],
                required_invariants: &[],
                guaranteed_invariants: &[],
                modifies_semantics: false,
                modifies_numerics: false,
                observes_user_directives: false,
                required: false,
                report_outcomes: &[],
            }
        }

        fn run(
            &self,
            _ir: &mut CompilerIr,
            report: &mut PassReport,
        ) -> Result<(), Vec<Diagnostic>> {
            report.push_decision(TransformationDecision::new(
                DecisionOutcome::Deferred,
                "undeclared-outcome",
                "exercise contract validation",
                Vec::new(),
            ));
            Ok(())
        }
    }

    fn valid_ir() -> CompilerIr {
        let id = NodeId::new(0);
        let node = Node {
            id,
            op: Op::Input {
                name: "x".to_string(),
            },
            ty: TensorType {
                dtype: DType::F32,
                shape: Vec::new(),
            },
            provenance: None,
        };
        CompilerIr::new(vec![node], vec![("x".to_string(), id)], BTreeMap::new())
    }

    #[test]
    fn passes_run_in_explicit_order_and_validate() {
        let manager = PassManager::new(
            vec![
                Box::new(ExamplePass { name: "first" }),
                Box::new(ExamplePass { name: "second" }),
            ],
            true,
            false,
        );
        let mut ir = valid_ir();
        let reports = manager.run(&mut ir).unwrap();

        assert_eq!(reports.len(), 2);
        assert_eq!(reports[0].contract().name, "first");
        assert_eq!(reports[1].contract().name, "second");
        assert!(reports.iter().all(|report| report.validated()));
    }

    #[test]
    #[should_panic(expected = "depends on missing or later pass")]
    fn missing_pass_dependencies_are_rejected() {
        let _ = PassManager::new(
            vec![Box::new(ExamplePass { name: "dependent" })],
            true,
            false,
        );
    }

    #[test]
    fn undeclared_report_outcomes_are_compiler_diagnostics() {
        let manager = PassManager::new(vec![Box::new(UndeclaredOutcomePass)], true, false);
        let mut ir = valid_ir();
        let error = manager.run(&mut ir).unwrap_err();
        assert!(
            error
                .diagnostics()
                .iter()
                .any(|diagnostic| diagnostic.code == "invalid_pass_report")
        );
    }
}
