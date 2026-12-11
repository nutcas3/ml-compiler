use crate::dsl::Graph;
use crate::ir::{BinaryOp, DType, Dim, Node, Op, ReduceOp, TensorType, UnaryOp, ValidationError};
use std::collections::BTreeMap;
use std::fmt;

/// An error returned when tensor data does not match its declared shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDataError {
    shape: Vec<usize>,
    expected: usize,
    actual: usize,
}

impl TensorDataError {
    /// Returns the shape that was declared for the tensor.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the number of elements required by the shape.
    #[must_use]
    pub fn expected(&self) -> usize {
        self.expected
    }

    /// Returns the number of elements actually supplied.
    #[must_use]
    pub fn actual(&self) -> usize {
        self.actual
    }
}

impl fmt::Display for TensorDataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "tensor shape {:?} requires {} elements, found {}",
            self.shape, self.expected, self.actual
        )
    }
}

impl std::error::Error for TensorDataError {}

/// Concrete dense tensor data used by the CPU reference interpreter.
///
/// The shape and data fields are encapsulated so callers cannot accidentally
/// violate the invariant that the data length equals the shape's element count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorData<T> {
    shape: Vec<usize>,
    data: Vec<T>,
}

impl<T> TensorData<T> {
    /// Creates dense row-major tensor data.
    ///
    /// # Errors
    ///
    /// Returns [`TensorDataError`] when `data.len()` does not equal the
    /// product of the dimensions in `shape`.
    pub fn new(shape: Vec<usize>, data: Vec<T>) -> Result<Self, TensorDataError> {
        let expected = num_elements(&shape);
        if data.len() != expected {
            return Err(TensorDataError {
                shape,
                expected,
                actual: data.len(),
            });
        }
        Ok(Self { shape, data })
    }

    /// Returns the concrete tensor shape.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the dense row-major tensor elements.
    #[must_use]
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// Consumes the tensor and returns its shape and data.
    #[must_use]
    pub fn into_parts(self) -> (Vec<usize>, Vec<T>) {
        (self.shape, self.data)
    }
}

/// A concrete tensor value accepted or produced by the CPU reference interpreter.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// A dense `f32` tensor.
    F32(TensorData<f32>),
    /// A dense `i32` tensor.
    I32(TensorData<i32>),
    /// A dense boolean tensor.
    Bool(TensorData<bool>),
}

impl Value {
    /// Creates an `f32` tensor value.
    ///
    /// # Errors
    ///
    /// Returns [`TensorDataError`] when the data length does not match `shape`.
    pub fn f32(shape: Vec<usize>, data: Vec<f32>) -> Result<Self, TensorDataError> {
        TensorData::new(shape, data).map(Value::F32)
    }

    /// Creates an `i32` tensor value.
    ///
    /// # Errors
    ///
    /// Returns [`TensorDataError`] when the data length does not match `shape`.
    pub fn i32(shape: Vec<usize>, data: Vec<i32>) -> Result<Self, TensorDataError> {
        TensorData::new(shape, data).map(Value::I32)
    }

    /// Creates a boolean tensor value.
    ///
    /// # Errors
    ///
    /// Returns [`TensorDataError`] when the data length does not match `shape`.
    pub fn bool(shape: Vec<usize>, data: Vec<bool>) -> Result<Self, TensorDataError> {
        TensorData::new(shape, data).map(Value::Bool)
    }

    /// Returns the scalar dtype of this value.
    #[must_use]
    pub fn dtype(&self) -> DType {
        match self {
            Value::F32(_) => DType::F32,
            Value::I32(_) => DType::I32,
            Value::Bool(_) => DType::Bool,
        }
    }

    /// Returns the concrete tensor shape.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        match self {
            Value::F32(tensor) => &tensor.shape,
            Value::I32(tensor) => &tensor.shape,
            Value::Bool(tensor) => &tensor.shape,
        }
    }
}

/// An error that occurs while executing a validated graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeError {
    message: String,
}

impl RuntimeError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Returns the human-readable runtime error message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RuntimeError {}

/// An error returned by graph validation or CPU reference interpretation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InterpretError {
    /// The graph failed validation before execution.
    Validation(ValidationError),
    /// The graph was valid, but execution failed.
    Runtime(RuntimeError),
}

impl fmt::Display for InterpretError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InterpretError::Validation(error) => write!(f, "{error}"),
            InterpretError::Runtime(error) => write!(f, "runtime error: {error}"),
        }
    }
}

impl std::error::Error for InterpretError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            InterpretError::Validation(error) => Some(error),
            InterpretError::Runtime(error) => Some(error),
        }
    }
}

impl From<ValidationError> for InterpretError {
    fn from(error: ValidationError) -> Self {
        Self::Validation(error)
    }
}

impl From<RuntimeError> for InterpretError {
    fn from(error: RuntimeError) -> Self {
        Self::Runtime(error)
    }
}

/// Executes a validated graph using deterministic CPU reference semantics.
///
/// Inputs are looked up by name. The returned outputs preserve the graph's
/// declared output order.
///
/// # Errors
///
/// Returns [`InterpretError::Validation`] when graph validation fails and
/// [`InterpretError::Runtime`] when input data or execution is invalid.
pub fn interpret(
    graph: &Graph,
    inputs: &BTreeMap<String, Value>,
) -> Result<Vec<(String, Value)>, InterpretError> {
    graph.validate()?;

    let nodes = graph.nodes();
    let outputs = graph.outputs();
    let mut values: Vec<Option<Value>> = vec![None; nodes.len()];
    let mut symbols = BTreeMap::<String, usize>::new();

    for node in &nodes {
        let value = execute_node(node, &mut values, inputs, &mut symbols)
            .map_err(|message| InterpretError::Runtime(RuntimeError::new(message)))?;
        values[node.id.index()] = Some(value);
    }

    let mut result = Vec::with_capacity(outputs.len());
    for (name, id) in outputs {
        let value = values
            .get(id.index())
            .and_then(Option::as_ref)
            .cloned()
            .ok_or_else(|| {
                InterpretError::Runtime(RuntimeError::new(format!(
                    "output '{name}' was not computed"
                )))
            })?;
        result.push((name, value));
    }
    Ok(result)
}

fn execute_node(
    node: &Node,
    values: &mut [Option<Value>],
    inputs: &BTreeMap<String, Value>,
    symbols: &mut BTreeMap<String, usize>,
) -> Result<Value, String> {
    match &node.op {
        Op::Input { name } => {
            let value = inputs
                .get(name)
                .cloned()
                .ok_or_else(|| format!("missing input '{name}'"))?;
            check_input_type(&node.ty, &value, symbols)
                .map_err(|reason| format!("invalid input '{name}': {reason}"))?;
            Ok(value)
        }
        Op::Unary { op, input } => {
            let input = take_operand(values, *input)?;
            unary_value(*op, &input)
        }
        Op::Binary { op, lhs, rhs } => {
            let lhs = take_operand(values, *lhs)?;
            let rhs = take_operand(values, *rhs)?;
            binary_value(*op, &lhs, &rhs)
        }
        Op::Matmul { lhs, rhs } => {
            let lhs = take_operand(values, *lhs)?;
            let rhs = take_operand(values, *rhs)?;
            match (lhs, rhs) {
                (Value::F32(lhs), Value::F32(rhs)) => matmul_f32(&lhs, &rhs).map(Value::F32),
                _ => Err("matmul currently supports only f32 tensors".to_string()),
            }
        }
        Op::Reduce {
            op,
            input,
            axes,
            keepdims,
        } => {
            let input = take_operand(values, *input)?;
            match input {
                Value::F32(tensor) => reduce_f32(&tensor, *op, axes, *keepdims).map(Value::F32),
                Value::I32(tensor) => reduce_i32(&tensor, *op, axes, *keepdims).map(Value::I32),
                Value::Bool(_) => Err("reductions over bool tensors are not supported".to_string()),
            }
        }
        Op::BroadcastTo {
            input,
            target_shape,
        } => {
            let input = take_operand(values, *input)?;
            let target_shape = concrete_shape(target_shape, symbols)?;
            match input {
                Value::F32(tensor) => broadcast_tensor(&tensor, &target_shape).map(Value::F32),
                Value::I32(tensor) => broadcast_tensor(&tensor, &target_shape).map(Value::I32),
                Value::Bool(tensor) => broadcast_tensor(&tensor, &target_shape).map(Value::Bool),
            }
        }
        Op::Reshape {
            input,
            target_shape,
        } => {
            let input = take_operand(values, *input)?;
            let target_shape = concrete_shape(target_shape, symbols)?;
            reshape_value(input, &target_shape)
        }
        Op::Transpose { input, permutation } => {
            let input = take_operand(values, *input)?;
            match input {
                Value::F32(tensor) => transpose_tensor(&tensor, permutation).map(Value::F32),
                Value::I32(tensor) => transpose_tensor(&tensor, permutation).map(Value::I32),
                Value::Bool(tensor) => transpose_tensor(&tensor, permutation).map(Value::Bool),
            }
        }
        Op::Cast { input, dtype } => {
            let input = take_operand(values, *input)?;
            cast_value(&input, *dtype)
        }
    }
}

fn take_operand(values: &mut [Option<Value>], id: crate::ir::NodeId) -> Result<Value, String> {
    values
        .get(id.index())
        .and_then(Option::as_ref)
        .cloned()
        .ok_or_else(|| format!("operand {id} was not computed"))
}

fn check_input_type(
    expected: &TensorType,
    value: &Value,
    symbols: &mut BTreeMap<String, usize>,
) -> Result<(), String> {
    if value.dtype() != expected.dtype {
        return Err(format!(
            "expected dtype {}, found {}",
            expected.dtype,
            value.dtype()
        ));
    }
    let actual = value.shape();
    if actual.len() != expected.shape.len() {
        return Err(format!(
            "expected rank {}, found rank {}",
            expected.shape.len(),
            actual.len()
        ));
    }
    for (axis, (expected_dim, actual_dim)) in expected.shape.iter().zip(actual.iter()).enumerate() {
        match expected_dim {
            Dim::Const(expected) if expected != actual_dim => {
                return Err(format!(
                    "axis {axis} expected extent {expected}, found {actual_dim}"
                ));
            }
            Dim::Symbol(name) => {
                if let Some(bound) = symbols.get(name) {
                    if bound != actual_dim {
                        return Err(format!(
                            "axis {axis} expected symbolic dimension {name}={bound}, found {actual_dim}"
                        ));
                    }
                } else {
                    symbols.insert(name.clone(), *actual_dim);
                }
            }
            Dim::Const(_) => {}
        }
    }
    Ok(())
}

fn unary_value(op: UnaryOp, input: &Value) -> Result<Value, String> {
    match input {
        Value::F32(tensor) => {
            let data = tensor
                .data
                .iter()
                .map(|value| match op {
                    UnaryOp::Neg => -*value,
                    UnaryOp::Exp => value.exp(),
                    UnaryOp::Log => value.ln(),
                    UnaryOp::Sqrt => value.sqrt(),
                    UnaryOp::Tanh => value.tanh(),
                    UnaryOp::Sigmoid => 1.0 / (1.0 + (-*value).exp()),
                    UnaryOp::Relu => {
                        if value.is_nan() {
                            *value
                        } else {
                            value.max(0.0)
                        }
                    }
                })
                .collect();
            Ok(Value::F32(TensorData {
                shape: tensor.shape.clone(),
                data,
            }))
        }
        Value::I32(tensor) if matches!(op, UnaryOp::Neg) => {
            let data = tensor
                .data
                .iter()
                .map(|value| {
                    value
                        .checked_neg()
                        .ok_or_else(|| "i32 negation overflow".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Value::I32(TensorData {
                shape: tensor.shape.clone(),
                data,
            }))
        }
        _ => Err(format!("{op} is unsupported for dtype {}", input.dtype())),
    }
}

fn binary_value(op: BinaryOp, lhs: &Value, rhs: &Value) -> Result<Value, String> {
    match (lhs, rhs) {
        (Value::F32(lhs), Value::F32(rhs)) => binary_elementwise(lhs, rhs, |a, b| match op {
            BinaryOp::Add => a + b,
            BinaryOp::Sub => a - b,
            BinaryOp::Mul => a * b,
            BinaryOp::Div => a / b,
        })
        .map(Value::F32),
        (Value::I32(lhs), Value::I32(rhs)) => binary_i32(lhs, rhs, op).map(Value::I32),
        _ => Err(format!(
            "{op} requires operands with equal supported dtypes, found {} and {}",
            lhs.dtype(),
            rhs.dtype()
        )),
    }
}

fn binary_i32(
    lhs: &TensorData<i32>,
    rhs: &TensorData<i32>,
    op: BinaryOp,
) -> Result<TensorData<i32>, String> {
    let shape = broadcast_runtime_shape(&lhs.shape, &rhs.shape)?;
    let output_len = num_elements(&shape);
    let mut data = Vec::with_capacity(output_len);
    for linear in 0..output_len {
        let coords = unravel(linear, &shape);
        let a = lhs.data[project_broadcast_index(&coords, &shape, &lhs.shape)];
        let b = rhs.data[project_broadcast_index(&coords, &shape, &rhs.shape)];
        let value = match op {
            BinaryOp::Add => a.checked_add(b),
            BinaryOp::Sub => a.checked_sub(b),
            BinaryOp::Mul => a.checked_mul(b),
            BinaryOp::Div => {
                if b == 0 {
                    return Err("integer division by zero".to_string());
                }
                a.checked_div(b)
            }
        }
        .ok_or_else(|| format!("integer overflow in {op}"))?;
        data.push(value);
    }
    Ok(TensorData { shape, data })
}

fn binary_elementwise<T: Copy>(
    lhs: &TensorData<T>,
    rhs: &TensorData<T>,
    op: impl Fn(T, T) -> T,
) -> Result<TensorData<T>, String> {
    let shape = broadcast_runtime_shape(&lhs.shape, &rhs.shape)?;
    let output_len = num_elements(&shape);
    let mut data = Vec::with_capacity(output_len);
    for linear in 0..output_len {
        let coords = unravel(linear, &shape);
        let lhs_index = project_broadcast_index(&coords, &shape, &lhs.shape);
        let rhs_index = project_broadcast_index(&coords, &shape, &rhs.shape);
        data.push(op(lhs.data[lhs_index], rhs.data[rhs_index]));
    }
    Ok(TensorData { shape, data })
}

fn matmul_f32(lhs: &TensorData<f32>, rhs: &TensorData<f32>) -> Result<TensorData<f32>, String> {
    if lhs.shape.len() != 2 || rhs.shape.len() != 2 {
        return Err("matmul currently supports only rank-2 tensors".to_string());
    }
    let rows = lhs.shape[0];
    let inner = lhs.shape[1];
    let rhs_inner = rhs.shape[0];
    let columns = rhs.shape[1];
    if inner != rhs_inner {
        return Err(format!(
            "matmul contraction dimensions differ: {inner} versus {rhs_inner}"
        ));
    }
    let mut data = vec![0.0; rows * columns];
    for row in 0..rows {
        for column in 0..columns {
            let mut sum = 0.0;
            for k in 0..inner {
                sum += lhs.data[row * inner + k] * rhs.data[k * columns + column];
            }
            data[row * columns + column] = sum;
        }
    }
    Ok(TensorData {
        shape: vec![rows, columns],
        data,
    })
}

#[allow(clippy::cast_precision_loss)]
fn reduce_f32(
    input: &TensorData<f32>,
    op: ReduceOp,
    axes: &[usize],
    keepdims: bool,
) -> Result<TensorData<f32>, String> {
    let (output_shape, reduced) = reduction_output_shape(&input.shape, axes, keepdims)?;
    let output_len = num_elements(&output_shape);
    let mut counts = vec![0usize; output_len];
    let mut data = match op {
        ReduceOp::Sum | ReduceOp::Mean => vec![0.0; output_len],
        ReduceOp::Max => vec![f32::NEG_INFINITY; output_len],
        ReduceOp::Min => vec![f32::INFINITY; output_len],
    };

    for linear in 0..num_elements(&input.shape) {
        let coords = unravel(linear, &input.shape);
        let output_coords = reduction_output_coords(&coords, &reduced, keepdims);
        let output_index = ravel(&output_coords, &output_shape);
        let value = input.data[linear];
        match op {
            ReduceOp::Sum | ReduceOp::Mean => data[output_index] += value,
            ReduceOp::Max => data[output_index] = data[output_index].max(value),
            ReduceOp::Min => data[output_index] = data[output_index].min(value),
        }
        counts[output_index] += 1;
    }

    if matches!(op, ReduceOp::Mean) {
        for (value, count) in data.iter_mut().zip(counts) {
            *value /= count as f32;
        }
    }
    Ok(TensorData {
        shape: output_shape,
        data,
    })
}

fn reduce_i32(
    input: &TensorData<i32>,
    op: ReduceOp,
    axes: &[usize],
    keepdims: bool,
) -> Result<TensorData<i32>, String> {
    if matches!(op, ReduceOp::Mean) {
        return Err("mean reduction supports only floating-point tensors".to_string());
    }
    let (output_shape, reduced) = reduction_output_shape(&input.shape, axes, keepdims)?;
    let output_len = num_elements(&output_shape);
    let mut data = match op {
        ReduceOp::Sum => vec![0i32; output_len],
        ReduceOp::Max => vec![i32::MIN; output_len],
        ReduceOp::Min => vec![i32::MAX; output_len],
        ReduceOp::Mean => unreachable!(),
    };

    for linear in 0..num_elements(&input.shape) {
        let coords = unravel(linear, &input.shape);
        let output_coords = reduction_output_coords(&coords, &reduced, keepdims);
        let output_index = ravel(&output_coords, &output_shape);
        let value = input.data[linear];
        match op {
            ReduceOp::Sum => {
                data[output_index] = data[output_index]
                    .checked_add(value)
                    .ok_or_else(|| "integer overflow in sum reduction".to_string())?;
            }
            ReduceOp::Max => data[output_index] = data[output_index].max(value),
            ReduceOp::Min => data[output_index] = data[output_index].min(value),
            ReduceOp::Mean => unreachable!(),
        }
    }
    Ok(TensorData {
        shape: output_shape,
        data,
    })
}

fn broadcast_tensor<T: Copy>(
    input: &TensorData<T>,
    target_shape: &[usize],
) -> Result<TensorData<T>, String> {
    let merged = broadcast_runtime_shape(&input.shape, target_shape)?;
    if merged != target_shape {
        return Err(format!(
            "cannot broadcast shape {:?} exactly to {:?}",
            input.shape, target_shape
        ));
    }
    let output_len = num_elements(target_shape);
    let mut data = Vec::with_capacity(output_len);
    for linear in 0..output_len {
        let coords = unravel(linear, target_shape);
        let input_index = project_broadcast_index(&coords, target_shape, &input.shape);
        data.push(input.data[input_index]);
    }
    Ok(TensorData {
        shape: target_shape.to_vec(),
        data,
    })
}

fn reshape_value(value: Value, target_shape: &[usize]) -> Result<Value, String> {
    let expected = num_elements(target_shape);
    let actual = num_elements(value.shape());
    if expected != actual {
        return Err(format!(
            "reshape changes element count from {actual} to {expected}"
        ));
    }
    match value {
        Value::F32(tensor) => Ok(Value::F32(TensorData {
            shape: target_shape.to_vec(),
            data: tensor.data,
        })),
        Value::I32(tensor) => Ok(Value::I32(TensorData {
            shape: target_shape.to_vec(),
            data: tensor.data,
        })),
        Value::Bool(tensor) => Ok(Value::Bool(TensorData {
            shape: target_shape.to_vec(),
            data: tensor.data,
        })),
    }
}

fn transpose_tensor<T: Copy>(
    input: &TensorData<T>,
    permutation: &[usize],
) -> Result<TensorData<T>, String> {
    if permutation.len() != input.shape.len()
        || permutation.iter().any(|axis| *axis >= input.shape.len())
    {
        return Err("invalid transpose permutation".to_string());
    }
    let output_shape = permutation
        .iter()
        .map(|axis| input.shape[*axis])
        .collect::<Vec<_>>();
    let mut data = Vec::with_capacity(input.data.len());
    for linear in 0..num_elements(&output_shape) {
        let output_coords = unravel(linear, &output_shape);
        let mut input_coords = vec![0usize; input.shape.len()];
        for (output_axis, input_axis) in permutation.iter().enumerate() {
            input_coords[*input_axis] = output_coords[output_axis];
        }
        data.push(input.data[ravel(&input_coords, &input.shape)]);
    }
    Ok(TensorData {
        shape: output_shape,
        data,
    })
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn cast_value(value: &Value, dtype: DType) -> Result<Value, String> {
    match (value, dtype) {
        (Value::F32(tensor), DType::I32) => Ok(Value::I32(TensorData {
            shape: tensor.shape.clone(),
            data: tensor.data.iter().map(|value| *value as i32).collect(),
        })),
        (Value::F32(tensor), DType::Bool) => Ok(Value::Bool(TensorData {
            shape: tensor.shape.clone(),
            data: tensor.data.iter().map(|value| *value != 0.0).collect(),
        })),
        (Value::I32(tensor), DType::F32) => Ok(Value::F32(TensorData {
            shape: tensor.shape.clone(),
            data: tensor.data.iter().map(|value| *value as f32).collect(),
        })),
        (Value::I32(tensor), DType::Bool) => Ok(Value::Bool(TensorData {
            shape: tensor.shape.clone(),
            data: tensor.data.iter().map(|value| *value != 0).collect(),
        })),
        (Value::Bool(tensor), DType::F32) => Ok(Value::F32(TensorData {
            shape: tensor.shape.clone(),
            data: tensor
                .data
                .iter()
                .map(|value| if *value { 1.0 } else { 0.0 })
                .collect(),
        })),
        (Value::Bool(tensor), DType::I32) => Ok(Value::I32(TensorData {
            shape: tensor.shape.clone(),
            data: tensor.data.iter().map(|value| i32::from(*value)).collect(),
        })),
        (value, dtype) if value.dtype() == dtype => Ok(value.clone()),
        _ => Err(format!("unsupported cast to {dtype}")),
    }
}

fn concrete_shape(shape: &[Dim], symbols: &BTreeMap<String, usize>) -> Result<Vec<usize>, String> {
    shape
        .iter()
        .map(|dim| match dim {
            Dim::Const(value) => Ok(*value),
            Dim::Symbol(name) => symbols
                .get(name)
                .copied()
                .ok_or_else(|| format!("symbolic dimension '{name}' is not bound by any input")),
        })
        .collect()
}

fn reduction_output_shape(
    input_shape: &[usize],
    axes: &[usize],
    keepdims: bool,
) -> Result<(Vec<usize>, Vec<bool>), String> {
    let mut reduced = vec![false; input_shape.len()];
    for axis in axes {
        if *axis >= input_shape.len() {
            return Err(format!(
                "reduction axis {axis} is out of range for rank {}",
                input_shape.len()
            ));
        }
        if reduced[*axis] {
            return Err(format!("duplicate reduction axis {axis}"));
        }
        reduced[*axis] = true;
    }
    let mut output_shape = Vec::new();
    for (axis, extent) in input_shape.iter().enumerate() {
        if reduced[axis] {
            if keepdims {
                output_shape.push(1);
            }
        } else {
            output_shape.push(*extent);
        }
    }
    Ok((output_shape, reduced))
}

fn reduction_output_coords(coords: &[usize], reduced: &[bool], keepdims: bool) -> Vec<usize> {
    let mut output = Vec::new();
    for (axis, coord) in coords.iter().enumerate() {
        if reduced[axis] {
            if keepdims {
                output.push(0);
            }
        } else {
            output.push(*coord);
        }
    }
    output
}

fn broadcast_runtime_shape(lhs: &[usize], rhs: &[usize]) -> Result<Vec<usize>, String> {
    let rank = lhs.len().max(rhs.len());
    let mut result = Vec::with_capacity(rank);
    for index in 0..rank {
        let left = if index + lhs.len() >= rank {
            lhs[index + lhs.len() - rank]
        } else {
            1
        };
        let right = if index + rhs.len() >= rank {
            rhs[index + rhs.len() - rank]
        } else {
            1
        };
        if left == right {
            result.push(left);
        } else if left == 1 {
            result.push(right);
        } else if right == 1 {
            result.push(left);
        } else {
            return Err(format!(
                "shapes {lhs:?} and {rhs:?} cannot broadcast at output axis {index}: {left} versus {right}"
            ));
        }
    }
    Ok(result)
}

fn project_broadcast_index(
    coords: &[usize],
    output_shape: &[usize],
    input_shape: &[usize],
) -> usize {
    if input_shape.is_empty() {
        return 0;
    }
    let offset = output_shape.len() - input_shape.len();
    let input_coords = input_shape
        .iter()
        .enumerate()
        .map(|(axis, extent)| {
            if *extent == 1 {
                0
            } else {
                coords[offset + axis]
            }
        })
        .collect::<Vec<_>>();
    ravel(&input_coords, input_shape)
}

fn num_elements(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut result = vec![1usize; shape.len()];
    for index in (0..shape.len().saturating_sub(1)).rev() {
        result[index] = result[index + 1] * shape[index + 1];
    }
    result
}

fn unravel(mut linear: usize, shape: &[usize]) -> Vec<usize> {
    let strides = strides(shape);
    shape
        .iter()
        .zip(strides)
        .map(|(extent, stride)| {
            if *extent == 0 {
                0
            } else {
                let coord = linear / stride;
                linear %= stride;
                coord
            }
        })
        .collect()
}

fn ravel(coords: &[usize], shape: &[usize]) -> usize {
    if coords.is_empty() {
        return 0;
    }
    strides(shape)
        .iter()
        .zip(coords)
        .map(|(stride, coord)| stride * coord)
        .sum()
}
