use crate::dsl::{DtypeOf, Tensor, provenance::provenance, validation::validate_nodes};
use crate::ir::{
    Diagnostic, Dim, Directive, IntoShape, Node, NodeId, Op, Provenance, TensorType,
    ValidationError,
};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

#[derive(Debug)]
struct GraphData {
    nodes: Vec<Node>,
    outputs: Vec<(String, NodeId)>,
    directives: BTreeMap<NodeId, Vec<Directive>>,
}

/// A builder and arena owner for a tensor computation graph.
///
/// Graph construction uses interior mutability so tensor handles can provide
/// an ergonomic embedded DSL while remaining cheap to clone. Cloning a `Graph`
/// creates another handle to the same underlying arena, not a deep copy.
#[derive(Clone, Debug)]
pub struct Graph {
    inner: Rc<RefCell<GraphData>>,
}

impl Graph {
    /// Creates an empty computation graph.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Rc::new(RefCell::new(GraphData {
                nodes: Vec::new(),
                outputs: Vec::new(),
                directives: BTreeMap::new(),
            })),
        }
    }

    /// Creates a named symbolic dimension.
    #[must_use]
    pub fn dim(name: impl Into<String>) -> Dim {
        Dim::symbol(name)
    }

    /// Creates a named tensor input with the supplied shape.
    ///
    /// The returned handle is typed by the Rust scalar type `T`. Shape and
    /// dtype relationships are checked when the graph is validated.
    #[track_caller]
    pub fn input<T: DtypeOf, S: IntoShape>(&self, name: impl Into<String>, shape: S) -> Tensor<T> {
        let shape = shape.into_shape();
        let id = self.add_node(
            Op::Input { name: name.into() },
            TensorType {
                dtype: T::DTYPE,
                shape,
            },
            provenance(),
        );
        Tensor::new(self.clone(), id)
    }

    /// Registers a tensor as a named graph output.
    ///
    /// Outputs retain registration order. Duplicate names and invalid output
    /// references are diagnosed by [`Graph::validate`].
    ///
    /// # Panics
    ///
    /// Panics if `tensor` belongs to a different graph.
    pub fn output<T>(&self, name: impl Into<String>, tensor: &Tensor<T>) {
        tensor.assert_same_graph(self);
        self.inner
            .borrow_mut()
            .outputs
            .push((name.into(), tensor.id()));
    }

    /// Returns a deterministic snapshot of all IR nodes in insertion order.
    #[must_use]
    pub fn nodes(&self) -> Vec<Node> {
        self.inner.borrow().nodes.clone()
    }

    /// Returns the declared outputs in registration order.
    #[must_use]
    pub fn outputs(&self) -> Vec<(String, NodeId)> {
        self.inner.borrow().outputs.clone()
    }

    /// Returns user directives attached to graph nodes in deterministic node order.
    #[must_use]
    pub fn directives(&self) -> BTreeMap<NodeId, Vec<Directive>> {
        self.inner.borrow().directives.clone()
    }

    pub(crate) fn shares_arena(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.inner, &other.inner)
    }

    pub(crate) fn arena_key(&self) -> usize {
        Rc::as_ptr(&self.inner).cast::<()>() as usize
    }

    pub(crate) fn type_of(&self, id: NodeId) -> TensorType {
        self.inner.borrow().nodes[id.index()].ty.clone()
    }

    pub(crate) fn add_directive(&self, id: NodeId, directive: Directive) {
        self.inner
            .borrow_mut()
            .directives
            .entry(id)
            .or_default()
            .push(directive);
    }

    pub(crate) fn add_node(&self, op: Op, ty: TensorType, prov: Provenance) -> NodeId {
        let mut inner = self.inner.borrow_mut();
        let id = NodeId::new(inner.nodes.len());
        inner.nodes.push(Node {
            id,
            op,
            ty,
            provenance: Some(prov),
        });
        id
    }

    /// Validates the graph and returns deterministic diagnostics on failure.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] when shape, dtype, operand, output, or
    /// operation-specific invariants are violated.
    pub fn validate(&self) -> Result<(), ValidationError> {
        let nodes = self.nodes();
        let outputs = self.outputs();
        let mut diagnostics = Vec::new();

        if outputs.is_empty() {
            diagnostics.push(Diagnostic::error(
                "no_outputs",
                "graph has no declared outputs",
                None,
            ));
        }

        validate_nodes(&nodes, &mut diagnostics);
        let mut output_names = BTreeSet::new();

        for (name, output) in &outputs {
            if name.is_empty() {
                diagnostics.push(Diagnostic::error(
                    "empty_output_name",
                    "output name must not be empty",
                    Some(*output),
                ));
            }
            if !output_names.insert(name.clone()) {
                diagnostics.push(Diagnostic::error(
                    "duplicate_output",
                    format!("duplicate output name '{name}'"),
                    Some(*output),
                ));
            }
            if output.index() >= nodes.len() {
                diagnostics.push(Diagnostic::error(
                    "missing_output",
                    format!("output '{name}' references missing node {output}"),
                    None,
                ));
            }
        }

        if diagnostics.is_empty() {
            Ok(())
        } else {
            Err(ValidationError::new(diagnostics))
        }
    }
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}
