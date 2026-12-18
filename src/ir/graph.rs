use crate::ir::{Directive, FusionRegion, Node, NodeId, Schedule};
use std::collections::BTreeMap;

/// Owned high-level compiler IR transformed by optimization passes.
///
/// This is separate from the DSL graph builder: the builder is append-only and
/// ergonomic for users, while `CompilerIr` is an owned snapshot that passes may
/// rewrite deterministically.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompilerIr {
    pub(crate) nodes: Vec<Node>,
    pub(crate) outputs: Vec<(String, NodeId)>,
    pub(crate) directives: BTreeMap<NodeId, Vec<Directive>>,
    pub(crate) fusion_regions: Vec<FusionRegion>,
    pub(crate) schedules: Vec<Schedule>,
}

impl CompilerIr {
    pub(crate) fn new(
        nodes: Vec<Node>,
        outputs: Vec<(String, NodeId)>,
        directives: BTreeMap<NodeId, Vec<Directive>>,
    ) -> Self {
        Self {
            nodes,
            outputs,
            directives,
            fusion_regions: Vec::new(),
            schedules: Vec::new(),
        }
    }

    /// Returns IR nodes in deterministic arena order.
    #[must_use]
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub(crate) fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.iter().find(|node| node.id == id)
    }

    /// Returns graph outputs in registration order.
    #[must_use]
    pub fn outputs(&self) -> &[(String, NodeId)] {
        &self.outputs
    }

    /// Returns user directives keyed by node in deterministic node order.
    #[must_use]
    pub fn directives(&self) -> &BTreeMap<NodeId, Vec<Directive>> {
        &self.directives
    }

    /// Returns explicit fusion regions in deterministic region order.
    #[must_use]
    pub fn fusion_regions(&self) -> &[FusionRegion] {
        &self.fusion_regions
    }

    /// Returns schedule metadata in deterministic schedule order.
    #[must_use]
    pub fn schedules(&self) -> &[Schedule] {
        &self.schedules
    }
}
