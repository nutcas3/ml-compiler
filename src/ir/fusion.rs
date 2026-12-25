use crate::ir::NodeId;
use std::fmt;

/// A stable identifier for an explicit fusion region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegionId(usize);

impl RegionId {
    pub(crate) fn new(index: usize) -> Self {
        Self(index)
    }

    /// Returns the region's position in the deterministic region list.
    #[must_use]
    pub fn index(self) -> usize {
        self.0
    }
}

impl fmt::Display for RegionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "region:{}", self.0)
    }
}

/// The structural category of a fusion region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FusionKind {
    /// A linear chain of elementwise operations with identical output shapes.
    ElementwiseChain,
    /// A matmul followed by a linear pointwise epilogue chain.
    MatmulEpilogue,
}

impl fmt::Display for FusionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FusionKind::ElementwiseChain => f.write_str("elementwise_chain"),
            FusionKind::MatmulEpilogue => f.write_str("matmul_epilogue"),
        }
    }
}

/// An explicit group of operations intended to execute as one fused kernel.
///
/// Fusion regions are analysis metadata: they do not change the meaning of the
/// underlying high-level tensor IR. Ordering of `nodes` is deterministic arena
/// order from producers toward consumers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusionRegion {
    id: RegionId,
    kind: FusionKind,
    nodes: Vec<NodeId>,
    required_group: Option<String>,
}

impl FusionRegion {
    pub(crate) fn new(
        id: RegionId,
        kind: FusionKind,
        nodes: Vec<NodeId>,
        required_group: Option<String>,
    ) -> Self {
        Self {
            id,
            kind,
            nodes,
            required_group,
        }
    }

    /// Returns the stable region identifier.
    #[must_use]
    pub fn id(&self) -> RegionId {
        self.id
    }

    /// Returns the structural fusion category.
    #[must_use]
    pub fn kind(&self) -> FusionKind {
        self.kind
    }

    /// Returns member operation nodes in deterministic dependency order.
    #[must_use]
    pub fn nodes(&self) -> &[NodeId] {
        &self.nodes
    }

    /// Returns the user-required fusion group name, when this region is required.
    #[must_use]
    pub fn required_group(&self) -> Option<&str> {
        self.required_group.as_deref()
    }
}
