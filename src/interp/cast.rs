use super::value::{TensorData, Value};
use crate::ir::DType;

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub(crate) fn cast_value(value: &Value, dtype: DType) -> Result<Value, String> {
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
