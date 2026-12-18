use crate::passes::DecisionOutcome;

/// IR layer consumed or produced by a compiler pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IrLayer {
    /// High-level tensor dataflow IR.
    HighLevelTensor,
    /// Schedule metadata and execution strategy IR.
    Schedule,
}

/// Declared behavior and invariant contract for a compiler pass.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassContract {
    /// Stable pass name used in reports.
    pub name: &'static str,
    /// IR layer required as input.
    pub input_layer: IrLayer,
    /// IR layer produced as output.
    pub output_layer: IrLayer,
    /// Stable names of passes that must execute before this pass.
    pub dependencies: &'static [&'static str],
    /// Invariants required before execution.
    pub required_invariants: &'static [&'static str],
    /// Invariants guaranteed after successful execution.
    pub guaranteed_invariants: &'static [&'static str],
    /// Whether the pass may change program semantics.
    pub modifies_semantics: bool,
    /// Whether the pass may change floating-point numerics.
    pub modifies_numerics: bool,
    /// Whether the pass observes user directives.
    pub observes_user_directives: bool,
    /// Whether the pass is required for correctness of the pipeline.
    pub required: bool,
    /// Decision outcomes this pass is permitted to report.
    pub report_outcomes: &'static [DecisionOutcome],
}
