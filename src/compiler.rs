use crate::dsl::Graph;
use crate::interp::interpret_parts;
use crate::ir::{CompilerIr, ValidationError};
use crate::passes::{PassManager, PassReport, validate_compiler_ir};
use crate::{InterpretError, Value};
use std::collections::BTreeMap;
use std::fmt;

/// Configuration for deterministic compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileConfig {
    validate_after_passes: bool,
    capture_ir_snapshots: bool,
}

impl CompileConfig {
    /// Creates the default deterministic compilation configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns whether validation runs after every pass.
    #[must_use]
    pub fn validate_after_passes(&self) -> bool {
        self.validate_after_passes
    }

    /// Returns a configuration with post-pass validation enabled or disabled.
    #[must_use]
    pub fn with_validation_after_passes(mut self, enabled: bool) -> Self {
        self.validate_after_passes = enabled;
        self
    }

    /// Returns whether pass reports capture before/after IR snapshots and diffs.
    #[must_use]
    pub fn capture_ir_snapshots(&self) -> bool {
        self.capture_ir_snapshots
    }

    /// Returns a configuration with IR snapshot and diff capture enabled or disabled.
    #[must_use]
    pub fn with_ir_snapshots(mut self, enabled: bool) -> Self {
        self.capture_ir_snapshots = enabled;
        self
    }
}

impl Default for CompileConfig {
    fn default() -> Self {
        Self {
            validate_after_passes: true,
            capture_ir_snapshots: false,
        }
    }
}

/// The result of deterministic compilation, including transformed IR and pass reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compilation {
    ir: CompilerIr,
    reports: Vec<PassReport>,
}

impl Compilation {
    /// Returns the transformed compiler IR.
    #[must_use]
    pub fn ir(&self) -> &CompilerIr {
        &self.ir
    }

    /// Returns pass reports in deterministic pass execution order.
    #[must_use]
    pub fn reports(&self) -> &[PassReport] {
        &self.reports
    }

    /// Executes the compiled IR using deterministic CPU reference semantics.
    ///
    /// # Errors
    ///
    /// Returns [`InterpretError::Validation`] if the compiled IR is invalid and
    /// [`InterpretError::Runtime`] when input data or execution is invalid.
    pub fn interpret(
        &self,
        inputs: &BTreeMap<String, Value>,
    ) -> Result<Vec<(String, Value)>, InterpretError> {
        let diagnostics = validate_compiler_ir(self.ir(), true);
        if !diagnostics.is_empty() {
            return Err(ValidationError::new(diagnostics).into());
        }
        interpret_parts(self.ir.nodes(), self.ir.outputs(), inputs)
    }
}

/// An error returned by deterministic compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    /// Input or transformed IR failed validation.
    Validation(ValidationError),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompileError::Validation(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for CompileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CompileError::Validation(error) => Some(error),
        }
    }
}

impl From<ValidationError> for CompileError {
    fn from(error: ValidationError) -> Self {
        Self::Validation(error)
    }
}

/// Compiles a DSL graph through the deterministic pass pipeline.
///
/// The input builder graph is not mutated. Passes transform an owned IR
/// snapshot and produce structured reports in explicit pipeline order.
///
/// # Errors
///
/// Returns [`CompileError::Validation`] when input or transformed IR validation fails.
pub fn compile(graph: &Graph, config: &CompileConfig) -> Result<Compilation, CompileError> {
    graph.validate()?;
    let mut ir = CompilerIr::new(graph.nodes(), graph.outputs(), graph.directives());
    let manager = PassManager::phase2(
        config.validate_after_passes(),
        config.capture_ir_snapshots(),
    );
    let reports = manager.run(&mut ir)?;
    Ok(Compilation { ir, reports })
}
