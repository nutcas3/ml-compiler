use crate::dsl::Graph;
use crate::ir::{Directive, MemorySpace, NodeId, TensorType};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

mod ops;

/// A typed handle to a tensor value in a computation graph.
///
/// The handle does not own tensor data. It identifies a node in the graph
/// arena and carries the scalar dtype as a Rust type parameter. Combining
/// handles from different graphs is a programmer error and will panic.
#[must_use]
pub struct Tensor<T> {
    graph: Graph,
    id: NodeId,
    marker: PhantomData<fn() -> T>,
}

impl<T> Clone for Tensor<T> {
    fn clone(&self) -> Self {
        Self {
            graph: self.graph.clone(),
            id: self.id,
            marker: PhantomData,
        }
    }
}

impl<T> fmt::Debug for Tensor<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl<T> PartialEq for Tensor<T> {
    fn eq(&self, rhs: &Self) -> bool {
        self.id == rhs.id && self.graph.shares_arena(&rhs.graph)
    }
}

impl<T> Eq for Tensor<T> {}

impl<T> Hash for Tensor<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
        self.graph.arena_key().hash(state);
    }
}

impl<T> Tensor<T> {
    pub(crate) fn new(graph: Graph, id: NodeId) -> Self {
        Self {
            graph,
            id,
            marker: PhantomData,
        }
    }

    /// Returns the stable IR node identifier for this tensor.
    #[must_use]
    pub fn id(&self) -> NodeId {
        self.id
    }

    /// Returns the inferred tensor type currently stored in the IR.
    #[must_use]
    pub fn ty(&self) -> TensorType {
        self.graph.type_of(self.id)
    }

    /// Attaches a constraint preventing fusion across this operation boundary.
    ///
    /// The constraint applies to this tensor's producing node. The returned
    /// handle refers to the same node so directive methods can be chained.
    pub fn no_fuse(&self) -> Self {
        self.graph.add_directive(self.id, Directive::NoFuse);
        self.clone()
    }

    /// Attaches this operation to a required fusion group.
    ///
    /// Operations in the same group are fused when legal. If they cannot be
    /// fused, compilation reports a structured diagnostic.
    ///
    /// The returned handle refers to the same node so directive methods can be chained.
    pub fn fuse_group(&self, name: impl Into<String>) -> Self {
        self.graph
            .add_directive(self.id, Directive::FuseGroup(name.into()));
        self.clone()
    }

    /// Requests exact tile sizes for supported loop dimensions.
    ///
    /// The returned handle refers to the same node so directive methods can be chained.
    pub fn tile(&self, sizes: &[usize]) -> Self {
        self.graph
            .add_directive(self.id, Directive::Tile(sizes.to_vec()));
        self.clone()
    }

    /// Requests placement in a specific memory space.
    ///
    /// The returned handle refers to the same node so directive methods can be chained.
    pub fn memory_space(&self, space: MemorySpace) -> Self {
        self.graph
            .add_directive(self.id, Directive::MemorySpace(space));
        self.clone()
    }

    /// Requires deterministic scheduling and transformation behavior for this operation.
    ///
    /// The returned handle refers to the same node so directive methods can be chained.
    pub fn deterministic(&self) -> Self {
        self.graph.add_directive(self.id, Directive::Deterministic);
        self.clone()
    }

    pub(crate) fn assert_same_graph(&self, graph: &Graph) {
        assert!(
            self.graph.shares_arena(graph),
            "tensors from different graphs cannot be combined"
        );
    }

    fn assert_same_graph_as<U>(&self, rhs: &Tensor<U>) {
        assert!(
            self.graph.shares_arena(&rhs.graph),
            "tensors from different graphs cannot be combined"
        );
    }
}
