use crate::ir::Dim;
use std::collections::BTreeSet;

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

pub(crate) fn reduce_shape(
    input_shape: &[Dim],
    axes: &[usize],
    keepdims: bool,
) -> Result<Vec<Dim>, String> {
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
