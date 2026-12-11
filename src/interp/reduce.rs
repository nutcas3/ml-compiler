use super::{
    layout::{num_elements, ravel, unravel},
    value::TensorData,
};
use crate::ir::ReduceOp;

#[allow(clippy::cast_precision_loss)]
pub(crate) fn reduce_f32(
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

pub(crate) fn reduce_i32(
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
