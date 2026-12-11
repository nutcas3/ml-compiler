use crate::ir::{NodeId, Op, TensorType};
use std::fmt;

/// Source location associated with an IR node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provenance {
    /// Source file captured at graph-construction time.
    pub file: &'static str,
    /// One-based source line.
    pub line: u32,
    /// One-based source column.
    pub column: u32,
}

impl fmt::Display for Provenance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}:{}", self.file, self.line, self.column)
    }
}

/// A node in the deterministic high-level tensor IR arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    /// Stable arena identifier for this node.
    pub id: NodeId,
    /// Operation performed by this node.
    pub op: Op,
    /// Inferred output type of this node.
    pub ty: TensorType,
    /// Optional DSL source location.
    pub provenance: Option<Provenance>,
}
