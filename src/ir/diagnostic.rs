use crate::ir::{Node, NodeId, Provenance};
use std::fmt;

/// Severity level for a compiler diagnostic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    /// A diagnostic that makes the graph invalid.
    Error,
    /// A non-fatal diagnostic.
    Warning,
}

/// A structured compiler diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    /// Diagnostic severity.
    pub severity: Severity,
    /// Stable machine-readable diagnostic code.
    pub code: &'static str,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Node associated with the diagnostic, when applicable.
    pub node: Option<NodeId>,
    /// DSL source provenance associated with the node, when available.
    pub provenance: Option<Provenance>,
}

impl Diagnostic {
    /// Creates an error diagnostic.
    pub fn error(code: &'static str, message: impl Into<String>, node: Option<NodeId>) -> Self {
        Self {
            severity: Severity::Error,
            code,
            message: message.into(),
            node,
            provenance: None,
        }
    }
}

pub(crate) fn attach_provenance(nodes: &[Node], diagnostics: Vec<Diagnostic>) -> Vec<Diagnostic> {
    diagnostics
        .into_iter()
        .map(|mut diagnostic| {
            if diagnostic.provenance.is_none() {
                diagnostic.provenance = diagnostic
                    .node
                    .and_then(|id| nodes.iter().find(|node| node.id == id))
                    .and_then(|node| node.provenance.clone());
            }
            diagnostic
        })
        .collect()
}

impl fmt::Display for Severity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Severity::Error => write!(f, "error"),
            Severity::Warning => write!(f, "warning"),
        }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.node {
            Some(node) => match &self.provenance {
                Some(provenance) => write!(
                    f,
                    "{} {} at {} ({provenance}): {}",
                    self.severity, self.code, node, self.message
                ),
                None => write!(
                    f,
                    "{} {} at {}: {}",
                    self.severity, self.code, node, self.message
                ),
            },
            None => write!(f, "{} {}: {}", self.severity, self.code, self.message),
        }
    }
}

/// A collection of validation diagnostics returned when a graph is invalid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidationError {
    diagnostics: Vec<Diagnostic>,
}

impl ValidationError {
    pub(crate) fn new(diagnostics: Vec<Diagnostic>) -> Self {
        Self { diagnostics }
    }

    /// Returns all diagnostics in deterministic compiler order.
    #[must_use]
    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.diagnostics
    }

    /// Iterates over all diagnostics in deterministic compiler order.
    pub fn iter(&self) -> impl Iterator<Item = &Diagnostic> {
        self.diagnostics.iter()
    }

    /// Returns the number of diagnostics.
    #[must_use]
    pub fn len(&self) -> usize {
        self.diagnostics.len()
    }

    /// Returns whether there are no diagnostics.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.diagnostics.is_empty()
    }
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "graph validation failed:")?;
        for diagnostic in &self.diagnostics {
            writeln!(f, "  {diagnostic}")?;
        }
        Ok(())
    }
}

impl std::error::Error for ValidationError {}
