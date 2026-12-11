pub(crate) fn num_elements(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut result = vec![1usize; shape.len()];
    for index in (0..shape.len().saturating_sub(1)).rev() {
        result[index] = result[index + 1] * shape[index + 1];
    }
    result
}

pub(crate) fn unravel(mut linear: usize, shape: &[usize]) -> Vec<usize> {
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

pub(crate) fn ravel(coords: &[usize], shape: &[usize]) -> usize {
    if coords.is_empty() {
        return 0;
    }
    strides(shape)
        .iter()
        .zip(coords)
        .map(|(stride, coord)| stride * coord)
        .sum()
}
