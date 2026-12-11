use crate::ir::{
    BinaryOp, DType, Diagnostic, Dim, IntoShape, Node, NodeId, Op, Provenance, ReduceOp,
    TensorType, UnaryOp, broadcast_shapes, format_shape, static_num_elements,
};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::marker::PhantomData;
use std::panic::Location;
use std::rc::Rc;

pub trait DtypeOf {
    const DTYPE: DType;
}

impl DtypeOf for f32 {
    const DTYPE: DType = DType::F32;
}

impl DtypeOf for i32 {
    const DTYPE: DType = DType::I32;
}

impl DtypeOf for bool {
    const DTYPE: DType = DType::Bool;
}

#[derive(Debug)]
struct GraphData {
    nodes: Vec<Node>,
    outputs: Vec<(String, NodeId)>,
}

#[derive(Clone)]
pub struct Graph {
    inner: Rc<RefCell<GraphData>>,
}

impl Graph {
    pub fn new() -> Self {
        Self {
            inner: Rc::new(RefCell::new(GraphData {
                nodes: Vec::new(),
                outputs: Vec::new(),
            })),
        }
    }

    pub fn dim(name: impl Into<String>) -> Dim {
        Dim::Symbol(name.into())
    }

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

    pub fn output<T>(&self, name: impl Into<String>, tensor: &Tensor<T>) {
        tensor.assert_same_graph(self);
        self.inner
            .borrow_mut()
            .outputs
            .push((name.into(), tensor.id));
    }

    pub fn nodes(&self) -> Vec<Node> {
        self.inner.borrow().nodes.clone()
    }

    pub fn outputs(&self) -> Vec<(String, NodeId)> {
        self.inner.borrow().outputs.clone()
    }

    pub(crate) fn type_of(&self, id: NodeId) -> TensorType {
        self.inner.borrow().nodes[id.0].ty.clone()
    }

    pub(crate) fn add_node(&self, op: Op, ty: TensorType, prov: Provenance) -> NodeId {
        let mut inner = self.inner.borrow_mut();
        let id = NodeId(inner.nodes.len());
        inner.nodes.push(Node {
            id,
            op,
            ty,
            provenance: Some(prov),
        });
        id
    }

    pub fn validate(&self) -> Result<(), Vec<Diagnostic>> {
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

        let mut input_names = BTreeSet::new();
        let mut output_names = BTreeSet::new();

        for node in &nodes {
            for operand in node.op.operands() {
                if operand.0 >= nodes.len() {
                    diagnostics.push(Diagnostic::error(
                        "missing_operand",
                        format!("{} references missing operand {}", node.id, operand),
                        Some(node.id),
                    ));
                }
            }

            match &node.op {
                Op::Input { name } => {
                    if name.is_empty() {
                        diagnostics.push(Diagnostic::error(
                            "empty_input_name",
                            "input name must not be empty",
                            Some(node.id),
                        ));
                    }
                    if !input_names.insert(name.clone()) {
                        diagnostics.push(Diagnostic::error(
                            "duplicate_input",
                            format!("duplicate input name '{name}'"),
                            Some(node.id),
                        ));
                    }
                }
                Op::Unary { op, input } => {
                    if let Some(input_ty) = type_of(&nodes, *input) {
                        validate_unary(*op, input_ty, node, &mut diagnostics);
                        if node.ty != *input_ty {
                            diagnostics.push(type_mismatch(node, input_ty, "unary output"));
                        }
                    }
                }
                Op::Binary { op, lhs, rhs } => {
                    if let (Some(lhs_ty), Some(rhs_ty)) =
                        (type_of(&nodes, *lhs), type_of(&nodes, *rhs))
                    {
                        validate_binary(*op, lhs_ty, rhs_ty, node, &mut diagnostics);
                    }
                }
                Op::Matmul { lhs, rhs } => {
                    if let (Some(lhs_ty), Some(rhs_ty)) =
                        (type_of(&nodes, *lhs), type_of(&nodes, *rhs))
                    {
                        validate_matmul(lhs_ty, rhs_ty, node, &mut diagnostics);
                    }
                }
                Op::Reduce {
                    op,
                    input,
                    axes,
                    keepdims,
                } => {
                    if let Some(input_ty) = type_of(&nodes, *input) {
                        validate_reduce(*op, input_ty, axes, *keepdims, node, &mut diagnostics);
                    }
                }
                Op::BroadcastTo {
                    input,
                    target_shape,
                } => {
                    if let Some(input_ty) = type_of(&nodes, *input) {
                        validate_broadcast(input_ty, target_shape, node, &mut diagnostics);
                    }
                }
                Op::Reshape {
                    input,
                    target_shape,
                } => {
                    if let Some(input_ty) = type_of(&nodes, *input) {
                        validate_reshape(input_ty, target_shape, node, &mut diagnostics);
                    }
                }
                Op::Transpose { input, permutation } => {
                    if let Some(input_ty) = type_of(&nodes, *input) {
                        validate_transpose(input_ty, permutation, node, &mut diagnostics);
                    }
                }
                Op::Cast { input, dtype } => {
                    if let Some(input_ty) = type_of(&nodes, *input)
                        && (node.ty.dtype != *dtype || node.ty.shape != input_ty.shape)
                    {
                        diagnostics.push(Diagnostic::error(
                            "invalid_cast_type",
                            format!(
                                "cast output should have dtype {} and input shape {}, found dtype {} and shape {}",
                                dtype,
                                format_shape(&input_ty.shape),
                                node.ty.dtype,
                                format_shape(&node.ty.shape)
                            ),
                            Some(node.id),
                        ));
                    }
                }
            }
        }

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
            if output.0 >= nodes.len() {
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
            Err(diagnostics)
        }
    }
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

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

impl<T> Tensor<T> {
    pub(crate) fn new(graph: Graph, id: NodeId) -> Self {
        Self {
            graph,
            id,
            marker: PhantomData,
        }
    }

    pub fn id(&self) -> NodeId {
        self.id
    }

    pub fn ty(&self) -> TensorType {
        self.graph.type_of(self.id)
    }

    pub(crate) fn assert_same_graph(&self, graph: &Graph) {
        assert!(
            Rc::ptr_eq(&self.graph.inner, &graph.inner),
            "tensors from different graphs cannot be combined"
        );
    }

    fn assert_same_graph_as<U>(&self, rhs: &Tensor<U>) {
        assert!(
            Rc::ptr_eq(&self.graph.inner, &rhs.graph.inner),
            "tensors from different graphs cannot be combined"
        );
    }
}

impl<T: DtypeOf> Tensor<T> {
    #[track_caller]
    pub fn add(&self, rhs: &Tensor<T>) -> Tensor<T> {
        self.binary(BinaryOp::Add, rhs, provenance())
    }

    #[track_caller]
    pub fn subtract(&self, rhs: &Tensor<T>) -> Tensor<T> {
        self.binary(BinaryOp::Sub, rhs, provenance())
    }

    #[track_caller]
    pub fn multiply(&self, rhs: &Tensor<T>) -> Tensor<T> {
        self.binary(BinaryOp::Mul, rhs, provenance())
    }

    #[track_caller]
    pub fn divide(&self, rhs: &Tensor<T>) -> Tensor<T> {
        self.binary(BinaryOp::Div, rhs, provenance())
    }

    #[track_caller]
    pub fn sum_axes(&self, axes: &[usize]) -> Tensor<T> {
        self.reduce(ReduceOp::Sum, axes, false, provenance())
    }

    #[track_caller]
    pub fn mean_axes(&self, axes: &[usize]) -> Tensor<T> {
        self.reduce(ReduceOp::Mean, axes, false, provenance())
    }

    #[track_caller]
    pub fn mean_all(&self) -> Tensor<T> {
        let rank = self.ty().rank();
        let axes = (0..rank).collect::<Vec<_>>();
        self.reduce(ReduceOp::Mean, &axes, false, provenance())
    }

    #[track_caller]
    pub fn broadcast_to<S: IntoShape>(&self, shape: S) -> Tensor<T> {
        let target_shape = shape.into_shape();
        let id = self.graph.add_node(
            Op::BroadcastTo {
                input: self.id,
                target_shape: target_shape.clone(),
            },
            TensorType {
                dtype: T::DTYPE,
                shape: target_shape,
            },
            provenance(),
        );
        Tensor::new(self.graph.clone(), id)
    }

    #[track_caller]
    pub fn reshape<S: IntoShape>(&self, shape: S) -> Tensor<T> {
        let target_shape = shape.into_shape();
        let id = self.graph.add_node(
            Op::Reshape {
                input: self.id,
                target_shape: target_shape.clone(),
            },
            TensorType {
                dtype: T::DTYPE,
                shape: target_shape,
            },
            provenance(),
        );
        Tensor::new(self.graph.clone(), id)
    }

    #[track_caller]
    pub fn transpose(&self, permutation: &[usize]) -> Tensor<T> {
        let input_ty = self.ty();
        let mut output_shape = input_ty.shape.clone();
        if permutation.len() == input_ty.rank()
            && permutation.iter().all(|axis| *axis < input_ty.rank())
        {
            output_shape = permutation
                .iter()
                .map(|axis| input_ty.shape[*axis].clone())
                .collect();
        }
        let id = self.graph.add_node(
            Op::Transpose {
                input: self.id,
                permutation: permutation.to_vec(),
            },
            TensorType {
                dtype: T::DTYPE,
                shape: output_shape,
            },
            provenance(),
        );
        Tensor::new(self.graph.clone(), id)
    }

    #[track_caller]
    pub fn cast<U: DtypeOf>(&self) -> Tensor<U> {
        let input_ty = self.ty();
        let id = self.graph.add_node(
            Op::Cast {
                input: self.id,
                dtype: U::DTYPE,
            },
            TensorType {
                dtype: U::DTYPE,
                shape: input_ty.shape,
            },
            provenance(),
        );
        Tensor::new(self.graph.clone(), id)
    }

    fn binary(&self, op: BinaryOp, rhs: &Tensor<T>, prov: Provenance) -> Tensor<T> {
        self.assert_same_graph_as(rhs);
        let lhs_ty = self.ty();
        let rhs_ty = rhs.ty();
        let shape =
            broadcast_shapes(&lhs_ty.shape, &rhs_ty.shape).unwrap_or_else(|_| lhs_ty.shape.clone());
        let id = self.graph.add_node(
            Op::Binary {
                op,
                lhs: self.id,
                rhs: rhs.id,
            },
            TensorType {
                dtype: T::DTYPE,
                shape,
            },
            prov,
        );
        Tensor::new(self.graph.clone(), id)
    }

    fn reduce(&self, op: ReduceOp, axes: &[usize], keepdims: bool, prov: Provenance) -> Tensor<T> {
        let input_ty = self.ty();
        let shape = reduce_shape(&input_ty.shape, axes, keepdims)
            .unwrap_or_else(|_| input_ty.shape.clone());
        let id = self.graph.add_node(
            Op::Reduce {
                op,
                input: self.id,
                axes: axes.to_vec(),
                keepdims,
            },
            TensorType {
                dtype: T::DTYPE,
                shape,
            },
            prov,
        );
        Tensor::new(self.graph.clone(), id)
    }
}

impl Tensor<f32> {
    #[track_caller]
    pub fn neg(&self) -> Tensor<f32> {
        self.unary(UnaryOp::Neg, provenance())
    }

    #[track_caller]
    pub fn exp(&self) -> Tensor<f32> {
        self.unary(UnaryOp::Exp, provenance())
    }

    #[track_caller]
    pub fn log(&self) -> Tensor<f32> {
        self.unary(UnaryOp::Log, provenance())
    }

    #[track_caller]
    pub fn sqrt(&self) -> Tensor<f32> {
        self.unary(UnaryOp::Sqrt, provenance())
    }

    #[track_caller]
    pub fn tanh(&self) -> Tensor<f32> {
        self.unary(UnaryOp::Tanh, provenance())
    }

    #[track_caller]
    pub fn sigmoid(&self) -> Tensor<f32> {
        self.unary(UnaryOp::Sigmoid, provenance())
    }

    #[track_caller]
    pub fn relu(&self) -> Tensor<f32> {
        self.unary(UnaryOp::Relu, provenance())
    }

    #[track_caller]
    pub fn matmul(&self, rhs: &Tensor<f32>) -> Tensor<f32> {
        self.assert_same_graph_as(rhs);
        let lhs_ty = self.ty();
        let rhs_ty = rhs.ty();
        let output_shape = if lhs_ty.rank() == 2 && rhs_ty.rank() == 2 {
            vec![lhs_ty.shape[0].clone(), rhs_ty.shape[1].clone()]
        } else {
            lhs_ty.shape.clone()
        };
        let id = self.graph.add_node(
            Op::Matmul {
                lhs: self.id,
                rhs: rhs.id,
            },
            TensorType {
                dtype: DType::F32,
                shape: output_shape,
            },
            provenance(),
        );
        Tensor::new(self.graph.clone(), id)
    }

    fn unary(&self, op: UnaryOp, prov: Provenance) -> Tensor<f32> {
        let input_ty = self.ty();
        let id = self
            .graph
            .add_node(Op::Unary { op, input: self.id }, input_ty, prov);
        Tensor::new(self.graph.clone(), id)
    }
}

#[track_caller]
fn provenance() -> Provenance {
    let location = Location::caller();
    Provenance {
        file: location.file(),
        line: location.line(),
        column: location.column(),
    }
}

fn type_of(nodes: &[Node], id: NodeId) -> Option<&TensorType> {
    nodes.get(id.0).map(|node| &node.ty)
}

fn type_mismatch(node: &Node, expected: &TensorType, subject: &str) -> Diagnostic {
    Diagnostic::error(
        "invalid_inferred_type",
        format!(
            "{} for {} should have dtype {} and shape {}, found dtype {} and shape {}",
            subject,
            node.op.kind(),
            expected.dtype,
            format_shape(&expected.shape),
            node.ty.dtype,
            format_shape(&node.ty.shape)
        ),
        Some(node.id),
    )
}

fn validate_unary(
    op: UnaryOp,
    input_ty: &TensorType,
    node: &Node,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let requires_float = matches!(
        op,
        UnaryOp::Exp
            | UnaryOp::Log
            | UnaryOp::Sqrt
            | UnaryOp::Tanh
            | UnaryOp::Sigmoid
            | UnaryOp::Relu
    );
    if requires_float && !input_ty.dtype.is_float() {
        diagnostics.push(Diagnostic::error(
            "invalid_unary_dtype",
            format!(
                "{op:?} requires a floating-point input, found {}",
                input_ty.dtype
            ),
            Some(node.id),
        ));
    }
    if matches!(op, UnaryOp::Neg) && !input_ty.dtype.is_numeric() {
        diagnostics.push(Diagnostic::error(
            "invalid_unary_dtype",
            format!("Neg requires a numeric input, found {}", input_ty.dtype),
            Some(node.id),
        ));
    }
}

fn validate_binary(
    op: BinaryOp,
    lhs_ty: &TensorType,
    rhs_ty: &TensorType,
    node: &Node,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if lhs_ty.dtype != rhs_ty.dtype {
        diagnostics.push(Diagnostic::error(
            "binary_dtype_mismatch",
            format!(
                "{op:?} requires equal operand dtypes, found {} and {}",
                lhs_ty.dtype, rhs_ty.dtype
            ),
            Some(node.id),
        ));
    }
    if !lhs_ty.dtype.is_numeric() {
        diagnostics.push(Diagnostic::error(
            "invalid_binary_dtype",
            format!("{op:?} requires numeric operands, found {}", lhs_ty.dtype),
            Some(node.id),
        ));
    }
    match broadcast_shapes(&lhs_ty.shape, &rhs_ty.shape) {
        Ok(shape) => {
            let expected = TensorType {
                dtype: lhs_ty.dtype,
                shape,
            };
            if node.ty != expected {
                diagnostics.push(type_mismatch(node, &expected, "binary output"));
            }
        }
        Err(reason) => diagnostics.push(Diagnostic::error(
            "broadcast_incompatible",
            format!(
                "{op:?} operands with shapes {} and {} cannot broadcast: {reason}",
                format_shape(&lhs_ty.shape),
                format_shape(&rhs_ty.shape)
            ),
            Some(node.id),
        )),
    }
}

fn validate_matmul(
    lhs_ty: &TensorType,
    rhs_ty: &TensorType,
    node: &Node,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if lhs_ty.dtype != DType::F32 || rhs_ty.dtype != DType::F32 {
        diagnostics.push(Diagnostic::error(
            "invalid_matmul_dtype",
            format!(
                "matmul currently requires f32 operands, found {} and {}",
                lhs_ty.dtype, rhs_ty.dtype
            ),
            Some(node.id),
        ));
    }
    if lhs_ty.rank() != 2 || rhs_ty.rank() != 2 {
        diagnostics.push(Diagnostic::error(
            "invalid_matmul_rank",
            format!(
                "matmul currently requires rank-2 operands, found ranks {} and {}",
                lhs_ty.rank(),
                rhs_ty.rank()
            ),
            Some(node.id),
        ));
        return;
    }
    if lhs_ty.shape[1] != rhs_ty.shape[0] {
        diagnostics.push(Diagnostic::error(
            "matmul_dimension_mismatch",
            format!(
                "matmul contraction dimensions differ: left shape {} right shape {}",
                format_shape(&lhs_ty.shape),
                format_shape(&rhs_ty.shape)
            ),
            Some(node.id),
        ));
        return;
    }
    let expected = TensorType {
        dtype: DType::F32,
        shape: vec![lhs_ty.shape[0].clone(), rhs_ty.shape[1].clone()],
    };
    if node.ty != expected {
        diagnostics.push(type_mismatch(node, &expected, "matmul output"));
    }
}

fn reduce_shape(input_shape: &[Dim], axes: &[usize], keepdims: bool) -> Result<Vec<Dim>, String> {
    if axes.is_empty() {
        return Err("at least one reduction axis is required".to_string());
    }
    let mut unique = BTreeSet::new();
    for axis in axes {
        if *axis >= input_shape.len() {
            return Err(format!(
                "reduction axis {axis} is out of range for rank {}",
                input_shape.len()
            ));
        }
        if !unique.insert(*axis) {
            return Err(format!("duplicate reduction axis {axis}"));
        }
    }
    let mut output = Vec::new();
    for (index, dim) in input_shape.iter().enumerate() {
        if unique.contains(&index) {
            if keepdims {
                output.push(Dim::Const(1));
            }
        } else {
            output.push(dim.clone());
        }
    }
    Ok(output)
}

fn validate_reduce(
    op: ReduceOp,
    input_ty: &TensorType,
    axes: &[usize],
    keepdims: bool,
    node: &Node,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if !input_ty.dtype.is_numeric() {
        diagnostics.push(Diagnostic::error(
            "invalid_reduce_dtype",
            format!("{op:?} requires a numeric input, found {}", input_ty.dtype),
            Some(node.id),
        ));
    }
    if matches!(op, ReduceOp::Mean) && !input_ty.dtype.is_float() {
        diagnostics.push(Diagnostic::error(
            "invalid_mean_dtype",
            format!(
                "Mean requires a floating-point input, found {}",
                input_ty.dtype
            ),
            Some(node.id),
        ));
    }
    match reduce_shape(&input_ty.shape, axes, keepdims) {
        Ok(shape) => {
            let expected = TensorType {
                dtype: input_ty.dtype,
                shape,
            };
            if node.ty != expected {
                diagnostics.push(type_mismatch(node, &expected, "reduction output"));
            }
        }
        Err(reason) => diagnostics.push(Diagnostic::error(
            "invalid_reduction_axes",
            reason,
            Some(node.id),
        )),
    }
}

fn validate_broadcast(
    input_ty: &TensorType,
    target_shape: &[Dim],
    node: &Node,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if target_shape.len() < input_ty.rank() {
        diagnostics.push(Diagnostic::error(
            "invalid_broadcast_rank",
            format!(
                "broadcast target rank {} is smaller than input rank {}",
                target_shape.len(),
                input_ty.rank()
            ),
            Some(node.id),
        ));
        return;
    }
    match broadcast_shapes(&input_ty.shape, target_shape) {
        Ok(shape) if shape == target_shape => {
            let expected = TensorType {
                dtype: input_ty.dtype,
                shape: target_shape.to_vec(),
            };
            if node.ty != expected {
                diagnostics.push(type_mismatch(node, &expected, "broadcast output"));
            }
        }
        Ok(shape) => diagnostics.push(Diagnostic::error(
            "invalid_broadcast_shape",
            format!(
                "input shape {} cannot broadcast exactly to {}; nearest compatible shape is {}",
                format_shape(&input_ty.shape),
                format_shape(target_shape),
                format_shape(&shape)
            ),
            Some(node.id),
        )),
        Err(reason) => diagnostics.push(Diagnostic::error(
            "invalid_broadcast_shape",
            format!(
                "input shape {} cannot broadcast to {}: {reason}",
                format_shape(&input_ty.shape),
                format_shape(target_shape)
            ),
            Some(node.id),
        )),
    }
}

fn validate_reshape(
    input_ty: &TensorType,
    target_shape: &[Dim],
    node: &Node,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if let (Some(input_elements), Some(target_elements)) = (
        static_num_elements(&input_ty.shape),
        static_num_elements(target_shape),
    ) && input_elements != target_elements
    {
        diagnostics.push(Diagnostic::error(
            "reshape_element_count_mismatch",
            format!(
                "reshape from {} to {} changes element count from {} to {}",
                format_shape(&input_ty.shape),
                format_shape(target_shape),
                input_elements,
                target_elements
            ),
            Some(node.id),
        ));
    }
    let expected = TensorType {
        dtype: input_ty.dtype,
        shape: target_shape.to_vec(),
    };
    if node.ty != expected {
        diagnostics.push(type_mismatch(node, &expected, "reshape output"));
    }
}

fn validate_transpose(
    input_ty: &TensorType,
    permutation: &[usize],
    node: &Node,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let rank = input_ty.rank();
    let mut sorted = permutation.to_vec();
    sorted.sort_unstable();
    let valid = permutation.len() == rank && sorted == (0..rank).collect::<Vec<_>>();
    if !valid {
        diagnostics.push(Diagnostic::error(
            "invalid_transpose_permutation",
            format!(
                "transpose permutation {permutation:?} is not a permutation of rank {rank} axes"
            ),
            Some(node.id),
        ));
        return;
    }
    let expected = TensorType {
        dtype: input_ty.dtype,
        shape: permutation
            .iter()
            .map(|axis| input_ty.shape[*axis].clone())
            .collect(),
    };
    if node.ty != expected {
        diagnostics.push(type_mismatch(node, &expected, "transpose output"));
    }
}
