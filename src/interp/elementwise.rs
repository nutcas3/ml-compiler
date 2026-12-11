use super::{
    layout::{num_elements, unravel},
    shape::{broadcast_runtime_shape, project_broadcast_index},
    value::{TensorData, Value},
};
use crate::ir::{BinaryOp, UnaryOp};

pub(crate) fn unary_value(op: UnaryOp, input: &Value) -> Result<Value, String> {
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

pub(crate) fn binary_value(op: BinaryOp, lhs: &Value, rhs: &Value) -> Result<Value, String> {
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
