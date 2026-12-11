use ml_compiler::{Graph, Value, interpret};
use std::collections::BTreeMap;

fn main() {
    let graph = Graph::new();

    let x = graph.input::<f32, _>("x", [2, 3]);
    let w = graph.input::<f32, _>("w", [3, 2]);
    let bias = graph.input::<f32, _>("bias", [2]);

    let y = x.matmul(&w).add(&bias).relu();
    graph.output("y", &y);

    if let Err(diagnostics) = graph.validate() {
        for diagnostic in diagnostics {
            eprintln!("{}: {}", diagnostic.code, diagnostic.message);
        }
        std::process::exit(1);
    }

    let mut inputs = BTreeMap::new();
    inputs.insert(
        "x".to_string(),
        Value::f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
    );
    inputs.insert(
        "w".to_string(),
        Value::f32(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
    );
    inputs.insert(
        "bias".to_string(),
        Value::f32(vec![2], vec![0.5, -0.5]).unwrap(),
    );

    match interpret(&graph, &inputs) {
        Ok(outputs) => {
            for (name, value) in outputs {
                match value {
                    Value::F32(tensor) => {
                        println!("{name}: shape {:?}, data {:?}", tensor.shape, tensor.data)
                    }
                    Value::I32(tensor) => {
                        println!("{name}: shape {:?}, data {:?}", tensor.shape, tensor.data)
                    }
                    Value::Bool(tensor) => {
                        println!("{name}: shape {:?}, data {:?}", tensor.shape, tensor.data)
                    }
                }
            }
        }
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    }
}
