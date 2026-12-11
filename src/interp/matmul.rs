use super::value::TensorData;

pub(crate) fn matmul_f32(
    lhs: &TensorData<f32>,
    rhs: &TensorData<f32>,
) -> Result<TensorData<f32>, String> {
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
