use crate::dsl::Graph;
use crate::ir::{NodeId, TensorType};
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
