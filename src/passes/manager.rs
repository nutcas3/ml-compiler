use crate::ir::{CompilerIr, Diagnostic, ValidationError};
use crate::passes::{
    PassContract, PassReport, algebraic::AlgebraicSimplification,
    canonicalization::Canonicalization, dce::DeadCodeElimination, directives::DirectiveResolution,
    fusion::FusionAnalysis, schedule::ScheduleAnalysis, validate_compiler_ir,
};

pub(crate) trait Pass {
    fn contract(&self) -> PassContract;
    fn run(&self, ir: &mut CompilerIr, report: &mut PassReport) -> Result<(), Vec<Diagnostic>>;
}

pub(crate) struct PassManager {
    passes: Vec<Box<dyn Pass>>,
    validate_after_passes: bool,
}

impl PassManager {
    pub(crate) fn new(passes: Vec<Box<dyn Pass>>, validate_after_passes: bool) -> Self {
        Self {
            passes,
            validate_after_passes,
        }
    }

    pub(crate) fn phase2(validate_after_passes: bool) -> Self {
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
        )
    }

    pub(crate) fn run(&self, ir: &mut CompilerIr) -> Result<Vec<PassReport>, ValidationError> {
        let mut reports = Vec::with_capacity(self.passes.len());
        for pass in &self.passes {
            let contract = pass.contract();
            let mut report = PassReport::new(contract, ir.nodes.len());
            pass.run(ir, &mut report).map_err(ValidationError::new)?;

            if self.validate_after_passes {
                let diagnostics = validate_compiler_ir(
                    ir,
                    matches!(contract.output_layer, crate::passes::IrLayer::Schedule),
                );
                if !diagnostics.is_empty() {
                    return Err(ValidationError::new(diagnostics));
                }
            }

            report.finish(ir.nodes.len(), self.validate_after_passes);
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
                required_invariants: &[],
                guaranteed_invariants: &[],
                modifies_semantics: false,
                modifies_numerics: false,
                observes_user_directives: false,
                required: false,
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
        );
        let mut ir = valid_ir();
        let reports = manager.run(&mut ir).unwrap();

        assert_eq!(reports.len(), 2);
        assert_eq!(reports[0].contract().name, "first");
        assert_eq!(reports[1].contract().name, "second");
        assert!(reports.iter().all(|report| report.validated()));
    }
}
