use crate::ir::{CompilerIr, Diagnostic, attach_provenance};
use std::fmt;

/// Structured CUDA backend failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaError {
    diagnostics: Vec<Diagnostic>,
}

impl CudaError {
    pub(crate) fn new(diagnostics: Vec<Diagnostic>) -> Self {
        Self { diagnostics }
    }

    pub(crate) fn with_provenance(mut self, ir: &CompilerIr) -> Self {
        self.diagnostics = attach_provenance(ir.nodes(), self.diagnostics);
        self
    }

    /// Returns backend diagnostics in deterministic emission order.
    #[must_use]
    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.diagnostics
    }
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "CUDA backend lowering failed:")?;
        for diagnostic in &self.diagnostics {
            writeln!(f, "  {diagnostic}")?;
        }
        Ok(())
    }
}

impl std::error::Error for CudaError {}
