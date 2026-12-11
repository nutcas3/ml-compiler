use super::{
    cast::cast_value,
    elementwise::{binary_value, unary_value},
    error::{InterpretError, RuntimeError},
    matmul::matmul_f32,
    reduce::{reduce_f32, reduce_i32},
    shape::{broadcast_tensor, concrete_shape, reshape_value, transpose_tensor},
    value::Value,
};
use crate::dsl::Graph;
use crate::ir::{Dim, Node, NodeId, Op, TensorType};
use std::collections::BTreeMap;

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
    interpret_parts(&nodes, &outputs, inputs)
}

pub(crate) fn interpret_parts(
    nodes: &[Node],
    outputs: &[(String, NodeId)],
    inputs: &BTreeMap<String, Value>,
) -> Result<Vec<(String, Value)>, InterpretError> {
    let mut values: Vec<Option<Value>> = vec![None; nodes.len()];
    let mut symbols = BTreeMap::<String, usize>::new();

    for node in nodes {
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
        result.push((name.clone(), value));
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

fn take_operand(values: &mut [Option<Value>], id: NodeId) -> Result<Value, String> {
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
