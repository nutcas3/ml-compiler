use super::{
    layout::{num_elements, ravel, unravel},
    value::{TensorData, Value},
};
use crate::ir::Dim;
use std::collections::BTreeMap;

pub(crate) fn broadcast_tensor<T: Copy>(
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

pub(crate) fn reshape_value(value: Value, target_shape: &[usize]) -> Result<Value, String> {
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

pub(crate) fn transpose_tensor<T: Copy>(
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

pub(crate) fn concrete_shape(
    shape: &[Dim],
    symbols: &BTreeMap<String, usize>,
) -> Result<Vec<usize>, String> {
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

pub(crate) fn broadcast_runtime_shape(lhs: &[usize], rhs: &[usize]) -> Result<Vec<usize>, String> {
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

pub(crate) fn project_broadcast_index(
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
