use ml_compiler::{Graph, Value, interpret};
use std::collections::BTreeMap;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let graph = Graph::new();

    let x = graph.input::<f32, _>("x", [2, 3]);
    let w = graph.input::<f32, _>("w", [3, 2]);
    let bias = graph.input::<f32, _>("bias", [2]);

    let y = x.matmul(&w).add(&bias).relu();
    graph.output("y", &y);
    graph.validate()?;

    let mut inputs = BTreeMap::new();
    inputs.insert(
        "x".to_string(),
        Value::f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?,
    );
    inputs.insert(
        "w".to_string(),
        Value::f32(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?,
    );
    inputs.insert("bias".to_string(), Value::f32(vec![2], vec![0.5, -0.5])?);

    for (name, value) in interpret(&graph, &inputs)? {
        match value {
            Value::F32(tensor) => {
                println!(
                    "{name}: shape {:?}, data {:?}",
                    tensor.shape(),
                    tensor.data()
                );
            }
            Value::I32(tensor) => {
                println!(
                    "{name}: shape {:?}, data {:?}",
                    tensor.shape(),
                    tensor.data()
                );
            }
            Value::Bool(tensor) => {
                println!(
                    "{name}: shape {:?}, data {:?}",
                    tensor.shape(),
                    tensor.data()
                );
            }
        }
    }

    Ok(())
}
