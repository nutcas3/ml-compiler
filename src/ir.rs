use std::fmt;

/// A stable index identifying a node in the tensor IR arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(usize);

impl NodeId {
    /// Creates a node identifier from an arena index.
    pub(crate) const fn new(index: usize) -> Self {
        Self(index)
    }

    /// Returns the underlying arena index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}

/// Scalar element types supported by the compiler core.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DType {
    /// 32-bit floating-point values.
    F32,
    /// 32-bit signed integer values.
    I32,
    /// Boolean values.
    Bool,
}

impl DType {
    /// Returns whether values of this dtype support numeric arithmetic.
    #[must_use]
    pub fn is_numeric(self) -> bool {
        matches!(self, DType::F32 | DType::I32)
    }

    /// Returns whether this is a floating-point dtype.
    #[must_use]
    pub fn is_float(self) -> bool {
        matches!(self, DType::F32)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DType::F32 => write!(f, "f32"),
            DType::I32 => write!(f, "i32"),
            DType::Bool => write!(f, "bool"),
        }
    }
}

/// A tensor dimension, either statically known or symbolic.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Dim {
    /// A dimension whose extent is known at compile time.
    Const(usize),
    /// A dimension named by a symbolic variable.
    Symbol(String),
}

impl Dim {
    /// Creates a symbolic dimension with the supplied name.
    #[must_use]
    pub fn symbol(name: impl Into<String>) -> Self {
        Self::Symbol(name.into())
    }

    /// Returns the static extent, or `None` for a symbolic dimension.
    #[must_use]
    pub fn as_const(&self) -> Option<usize> {
        match self {
            Dim::Const(value) => Some(*value),
            Dim::Symbol(_) => None,
        }
    }

    /// Returns whether this dimension is statically known to be one.
    #[must_use]
    pub fn is_one(&self) -> bool {
        matches!(self, Dim::Const(1))
    }
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dim::Const(value) => write!(f, "{value}"),
            Dim::Symbol(name) => write!(f, "{name}"),
        }
    }
}

impl From<usize> for Dim {
    fn from(value: usize) -> Self {
        Dim::Const(value)
    }
}

impl From<String> for Dim {
    fn from(name: String) -> Self {
        Dim::Symbol(name)
    }
}

impl From<&str> for Dim {
    fn from(name: &str) -> Self {
        Dim::Symbol(name.to_string())
    }
}

/// Converts common Rust shape representations into compiler dimensions.
pub trait IntoShape {
    /// Converts this value into a vector of tensor dimensions.
    fn into_shape(self) -> Vec<Dim>;
}

impl<const N: usize> IntoShape for [usize; N] {
    fn into_shape(self) -> Vec<Dim> {
        self.into_iter().map(Dim::Const).collect()
    }
}

impl<const N: usize> IntoShape for [Dim; N] {
    fn into_shape(self) -> Vec<Dim> {
        self.into_iter().collect()
    }
}

impl<const N: usize> IntoShape for &[usize; N] {
    fn into_shape(self) -> Vec<Dim> {
        self.iter().copied().map(Dim::Const).collect()
    }
}

impl<const N: usize> IntoShape for &[Dim; N] {
    fn into_shape(self) -> Vec<Dim> {
        self.to_vec()
    }
}

impl IntoShape for &[usize] {
    fn into_shape(self) -> Vec<Dim> {
        self.iter().copied().map(Dim::Const).collect()
    }
}

impl IntoShape for &[Dim] {
    fn into_shape(self) -> Vec<Dim> {
        self.to_vec()
    }
}

impl IntoShape for Vec<usize> {
    fn into_shape(self) -> Vec<Dim> {
        self.into_iter().map(Dim::Const).collect()
    }
}

impl IntoShape for Vec<Dim> {
    fn into_shape(self) -> Vec<Dim> {
        self
    }
}

/// The dtype and shape of a tensor value in the IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorType {
    /// Scalar element type.
    pub dtype: DType,
    /// Dimensions in row-major axis order.
    pub shape: Vec<Dim>,
}

impl TensorType {
    /// Returns the number of tensor axes.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.shape.len()
    }
}

/// Unary elementwise operations supported by the IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    /// Arithmetic negation.
    Neg,
    /// Natural exponential.
    Exp,
    /// Natural logarithm.
    Log,
    /// Square root.
    Sqrt,
    /// Hyperbolic tangent.
    Tanh,
    /// Logistic sigmoid.
    Sigmoid,
    /// Rectified linear unit.
    Relu,
}

/// Binary elementwise operations supported by the IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    /// Elementwise addition.
    Add,
    /// Elementwise subtraction.
    Sub,
    /// Elementwise multiplication.
    Mul,
    /// Elementwise division.
    Div,
}

/// Reduction operations supported by the IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    /// Sum reduction.
    Sum,
    /// Mean reduction.
    Mean,
    /// Maximum reduction.
    Max,
    /// Minimum reduction.
    Min,
}

impl fmt::Display for UnaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            UnaryOp::Neg => "neg",
            UnaryOp::Exp => "exp",
            UnaryOp::Log => "log",
            UnaryOp::Sqrt => "sqrt",
            UnaryOp::Tanh => "tanh",
            UnaryOp::Sigmoid => "sigmoid",
            UnaryOp::Relu => "relu",
        };
        f.write_str(name)
    }
}

impl fmt::Display for BinaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            BinaryOp::Add => "add",
            BinaryOp::Sub => "sub",
            BinaryOp::Mul => "mul",
            BinaryOp::Div => "div",
        };
        f.write_str(name)
    }
}

impl fmt::Display for ReduceOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            ReduceOp::Sum => "sum",
            ReduceOp::Mean => "mean",
            ReduceOp::Max => "max",
            ReduceOp::Min => "min",
        };
        f.write_str(name)
    }
}

/// A high-level tensor IR operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    /// An external tensor input.
    Input {
        /// Input name used by callers to provide runtime data.
        name: String,
    },
    /// Unary elementwise operation.
    Unary {
        /// Unary operator.
        op: UnaryOp,
        /// Input tensor node.
        input: NodeId,
    },
    /// Binary elementwise operation with broadcasting.
    Binary {
        /// Binary operator.
        op: BinaryOp,
        /// Left-hand input tensor node.
        lhs: NodeId,
        /// Right-hand input tensor node.
        rhs: NodeId,
    },
    /// Matrix multiplication.
    Matmul {
        /// Left-hand matrix node.
        lhs: NodeId,
        /// Right-hand matrix node.
        rhs: NodeId,
    },
    /// Reduction over one or more axes.
    Reduce {
        /// Reduction operator.
        op: ReduceOp,
        /// Input tensor node.
        input: NodeId,
        /// Reduced axes in ascending order.
        axes: Vec<usize>,
        /// Whether reduced axes remain in the output with extent one.
        keepdims: bool,
    },
    /// Explicit broadcast to a target shape.
    BroadcastTo {
        /// Input tensor node.
        input: NodeId,
        /// Result shape after broadcasting.
        target_shape: Vec<Dim>,
    },
    /// Reshape while preserving element count and row-major ordering.
    Reshape {
        /// Input tensor node.
        input: NodeId,
        /// Result shape after reshaping.
        target_shape: Vec<Dim>,
    },
    /// Permute tensor axes.
    Transpose {
        /// Input tensor node.
        input: NodeId,
        /// Axis permutation in output-axis order.
        permutation: Vec<usize>,
    },
    /// Convert tensor elements to another dtype.
    Cast {
        /// Input tensor node.
        input: NodeId,
        /// Destination element type.
        dtype: DType,
    },
}

impl Op {
    /// Returns the operation input nodes in deterministic operand order.
    #[must_use]
    pub fn operands(&self) -> Vec<NodeId> {
        match self {
            Op::Input { .. } => Vec::new(),
            Op::Unary { input, .. }
            | Op::BroadcastTo { input, .. }
            | Op::Reshape { input, .. }
            | Op::Transpose { input, .. }
            | Op::Cast { input, .. }
            | Op::Reduce { input, .. } => vec![*input],
            Op::Binary { lhs, rhs, .. } | Op::Matmul { lhs, rhs } => vec![*lhs, *rhs],
        }
    }

    /// Returns a stable lowercase operation-kind name.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Op::Input { .. } => "input",
            Op::Unary { .. } => "unary",
            Op::Binary { .. } => "binary",
            Op::Matmul { .. } => "matmul",
            Op::Reduce { .. } => "reduce",
            Op::BroadcastTo { .. } => "broadcast_to",
            Op::Reshape { .. } => "reshape",
            Op::Transpose { .. } => "transpose",
            Op::Cast { .. } => "cast",
        }
    }
}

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
}

impl Diagnostic {
    /// Creates an error diagnostic.
    pub fn error(code: &'static str, message: impl Into<String>, node: Option<NodeId>) -> Self {
        Self {
            severity: Severity::Error,
            code,
            message: message.into(),
            node,
        }
    }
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
            Some(node) => write!(
                f,
                "{} {} at {}: {}",
                self.severity, self.code, node, self.message
            ),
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

pub(crate) fn broadcast_shapes(lhs: &[Dim], rhs: &[Dim]) -> Result<Vec<Dim>, String> {
    let rank = lhs.len().max(rhs.len());
    let mut result = Vec::with_capacity(rank);

    for index in 0..rank {
        let left = lhs
            .len()
            .checked_sub(rank - index)
            .and_then(|pos| lhs.get(pos))
            .cloned()
            .unwrap_or(Dim::Const(1));
        let right = rhs
            .len()
            .checked_sub(rank - index)
            .and_then(|pos| rhs.get(pos))
            .cloned()
            .unwrap_or(Dim::Const(1));

        let merged = if left == right {
            left
        } else if left.is_one() {
            right
        } else if right.is_one() {
            left
        } else {
            return Err(format!(
                "dimension mismatch at output axis {index}: {left} versus {right}"
            ));
        };
        result.push(merged);
    }

    Ok(result)
}

pub(crate) fn static_num_elements(shape: &[Dim]) -> Option<usize> {
    shape.iter().try_fold(1usize, |product, dim| {
        dim.as_const().and_then(|value| product.checked_mul(value))
    })
}

pub(crate) fn format_shape(shape: &[Dim]) -> String {
    let inner = shape
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{inner}]")
}
