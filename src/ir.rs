use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub usize);

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DType {
    F32,
    I32,
    Bool,
}

impl DType {
    pub fn is_numeric(self) -> bool {
        matches!(self, DType::F32 | DType::I32)
    }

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

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Dim {
    Const(usize),
    Symbol(String),
}

impl Dim {
    pub fn as_const(&self) -> Option<usize> {
        match self {
            Dim::Const(value) => Some(*value),
            Dim::Symbol(_) => None,
        }
    }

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

pub trait IntoShape {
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

#[derive(Clone, Debug, PartialEq)]
pub struct TensorType {
    pub dtype: DType,
    pub shape: Vec<Dim>,
}

impl TensorType {
    pub fn rank(&self) -> usize {
        self.shape.len()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Exp,
    Log,
    Sqrt,
    Tanh,
    Sigmoid,
    Relu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Input {
        name: String,
    },
    Unary {
        op: UnaryOp,
        input: NodeId,
    },
    Binary {
        op: BinaryOp,
        lhs: NodeId,
        rhs: NodeId,
    },
    Matmul {
        lhs: NodeId,
        rhs: NodeId,
    },
    Reduce {
        op: ReduceOp,
        input: NodeId,
        axes: Vec<usize>,
        keepdims: bool,
    },
    BroadcastTo {
        input: NodeId,
        target_shape: Vec<Dim>,
    },
    Reshape {
        input: NodeId,
        target_shape: Vec<Dim>,
    },
    Transpose {
        input: NodeId,
        permutation: Vec<usize>,
    },
    Cast {
        input: NodeId,
        dtype: DType,
    },
}

impl Op {
    pub fn operands(&self) -> Vec<NodeId> {
        match self {
            Op::Input { .. } => Vec::new(),
            Op::Unary { input, .. }
            | Op::BroadcastTo { input, .. }
            | Op::Reshape { input, .. }
            | Op::Transpose { input, .. }
            | Op::Cast { input, .. } => vec![*input],
            Op::Reduce { input, .. } => vec![*input],
            Op::Binary { lhs, rhs, .. } | Op::Matmul { lhs, rhs } => vec![*lhs, *rhs],
        }
    }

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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provenance {
    pub file: &'static str,
    pub line: u32,
    pub column: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub id: NodeId,
    pub op: Op,
    pub ty: TensorType,
    pub provenance: Option<Provenance>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Diagnostic {
    pub severity: Severity,
    pub code: &'static str,
    pub message: String,
    pub node: Option<NodeId>,
}

impl Diagnostic {
    pub fn error(code: &'static str, message: impl Into<String>, node: Option<NodeId>) -> Self {
        Self {
            severity: Severity::Error,
            code,
            message: message.into(),
            node,
        }
    }
}

pub fn broadcast_shapes(lhs: &[Dim], rhs: &[Dim]) -> Result<Vec<Dim>, String> {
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

pub fn static_num_elements(shape: &[Dim]) -> Option<usize> {
    shape.iter().try_fold(1usize, |product, dim| {
        dim.as_const().and_then(|value| product.checked_mul(value))
    })
}

pub fn shapes_equal(lhs: &[Dim], rhs: &[Dim]) -> bool {
    lhs == rhs
}

pub fn format_shape(shape: &[Dim]) -> String {
    let inner = shape
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{inner}]")
}
