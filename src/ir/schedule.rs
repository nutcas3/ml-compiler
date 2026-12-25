use crate::ir::{MemorySpace, NodeId, RegionId};
use std::collections::BTreeMap;
use std::fmt;

/// A stable identifier for a schedule entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScheduleId(usize);

impl ScheduleId {
    pub(crate) fn new(index: usize) -> Self {
        Self(index)
    }

    /// Returns the schedule's position in the deterministic schedule list.
    #[must_use]
    pub fn index(self) -> usize {
        self.0
    }
}

impl fmt::Display for ScheduleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "schedule:{}", self.0)
    }
}

/// Computation covered by one schedule entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScheduleTarget {
    /// A complete explicit fusion region.
    Region(RegionId),
    /// One unfused computation node.
    Node(NodeId),
}

impl fmt::Display for ScheduleTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ScheduleTarget::Region(region) => write!(f, "{region}"),
            ScheduleTarget::Node(node) => write!(f, "node:{node}"),
        }
    }
}

/// Strategy used for iteration domains not evenly divided by tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BoundaryHandling {
    /// Static shapes are exactly covered by the selected tiles.
    Exact,
    /// Bounds predicates protect remainder iterations.
    Predicated,
}

/// Synchronization required within a scheduled execution region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Synchronization {
    /// No cross-thread synchronization is required.
    None,
    /// Block-wide synchronization is required around shared-memory access.
    BlockWide,
}

/// Initial schedule metadata for one fusion region or unfused operation.
///
/// This metadata is descriptive execution strategy, not a change to tensor IR
/// semantics. Estimates are conservative static approximations intended for
/// validation and diagnostics rather than precise performance prediction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    id: ScheduleId,
    target: ScheduleTarget,
    nodes: Vec<NodeId>,
    tile_sizes: Vec<usize>,
    loop_order: Vec<usize>,
    parallel_axes: Vec<usize>,
    memory_placements: BTreeMap<NodeId, MemorySpace>,
    synchronization: Synchronization,
    register_estimate_bytes: usize,
    shared_memory_estimate_bytes: usize,
    boundary_handling: BoundaryHandling,
    deterministic: bool,
}

impl Schedule {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        id: ScheduleId,
        target: ScheduleTarget,
        nodes: Vec<NodeId>,
        tile_sizes: Vec<usize>,
        loop_order: Vec<usize>,
        parallel_axes: Vec<usize>,
        memory_placements: BTreeMap<NodeId, MemorySpace>,
        synchronization: Synchronization,
        register_estimate_bytes: usize,
        shared_memory_estimate_bytes: usize,
        boundary_handling: BoundaryHandling,
        deterministic: bool,
    ) -> Self {
        Self {
            id,
            target,
            nodes,
            tile_sizes,
            loop_order,
            parallel_axes,
            memory_placements,
            synchronization,
            register_estimate_bytes,
            shared_memory_estimate_bytes,
            boundary_handling,
            deterministic,
        }
    }

    pub(crate) fn renumber(&mut self, id: ScheduleId) {
        self.id = id;
    }

    /// Returns the stable schedule identifier.
    #[must_use]
    pub fn id(&self) -> ScheduleId {
        self.id
    }

    /// Returns the computation covered by this schedule.
    #[must_use]
    pub fn target(&self) -> ScheduleTarget {
        self.target
    }

    /// Returns member computation nodes in deterministic dependency order.
    #[must_use]
    pub fn nodes(&self) -> &[NodeId] {
        &self.nodes
    }

    /// Returns tile sizes for logical output dimensions.
    #[must_use]
    pub fn tile_sizes(&self) -> &[usize] {
        &self.tile_sizes
    }

    /// Returns logical loop dimensions in outermost-to-innermost order.
    #[must_use]
    pub fn loop_order(&self) -> &[usize] {
        &self.loop_order
    }

    /// Returns logical loop dimensions selected for parallel execution.
    #[must_use]
    pub fn parallel_axes(&self) -> &[usize] {
        &self.parallel_axes
    }

    /// Returns memory-placement decisions keyed by computation node.
    #[must_use]
    pub fn memory_placements(&self) -> &BTreeMap<NodeId, MemorySpace> {
        &self.memory_placements
    }

    /// Returns required synchronization behavior.
    #[must_use]
    pub fn synchronization(&self) -> Synchronization {
        self.synchronization
    }

    /// Returns a conservative per-element register estimate in bytes.
    #[must_use]
    pub fn register_estimate_bytes(&self) -> usize {
        self.register_estimate_bytes
    }

    /// Returns a conservative shared-memory estimate per tile in bytes.
    #[must_use]
    pub fn shared_memory_estimate_bytes(&self) -> usize {
        self.shared_memory_estimate_bytes
    }

    /// Returns the tile boundary strategy.
    #[must_use]
    pub fn boundary_handling(&self) -> BoundaryHandling {
        self.boundary_handling
    }

    /// Returns whether any member operation requires deterministic execution.
    #[must_use]
    pub fn deterministic(&self) -> bool {
        self.deterministic
    }
}
