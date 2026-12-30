use ml_compiler::{Dim, Graph, InterpretError, Value, interpret};
use std::collections::BTreeMap;

fn inputs(entries: Vec<(&str, Value)>) -> BTreeMap<String, Value> {
    entries
        .into_iter()
        .map(|(name, value)| (name.to_string(), value))
        .collect()
}

fn single_output(outputs: Vec<(String, Value)>, name: &str) -> Value {
    outputs
        .into_iter()
        .find(|(output_name, _)| output_name == name)
        .unwrap_or_else(|| panic!("missing output {name}"))
        .1
}

#[test]
fn tiny_mlp_validates_and_interprets() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 3]);
    let w = graph.input::<f32, _>("w", [3, 2]);
    let bias = graph.input::<f32, _>("bias", [2]);
    let y = x.matmul(&w).add(&bias).relu();
    graph.output("y", &y);

    graph.validate().unwrap();

    let values = inputs(vec![
        (
            "x",
            Value::f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
        ),
        (
            "w",
            Value::f32(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
        ),
        ("bias", Value::f32(vec![2], vec![0.5, -0.5]).unwrap()),
    ]);

    let output = single_output(interpret(&graph, &values).unwrap(), "y");
    let Value::F32(tensor) = output else {
        panic!("expected f32 output")
    };
    assert_eq!(tensor.shape(), vec![2, 2]);
    assert_eq!(tensor.data(), vec![22.5, 27.5, 49.5, 63.5]);
}

#[test]
fn reused_operand_can_have_multiple_consumers() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let square = x.multiply(&x);
    let doubled_square = square.add(&square);
    graph.output("out", &doubled_square);

    let values = inputs(vec![("x", Value::f32(vec![2], vec![3.0, 4.0]).unwrap())]);
    let output = single_output(interpret(&graph, &values).unwrap(), "out");
    let Value::F32(tensor) = output else {
        panic!("expected f32 output")
    };
    assert_eq!(tensor.data(), vec![18.0, 32.0]);
}

#[test]
fn invalid_matmul_reports_dimension_diagnostic() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 3]);
    let w = graph.input::<f32, _>("w", [4, 2]);
    let y = x.matmul(&w);
    graph.output("y", &y);

    let diagnostics = graph.validate().unwrap_err();
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "matmul_dimension_mismatch"),
        "expected matmul dimension diagnostic, got {diagnostics:?}"
    );
}

#[test]
fn incompatible_broadcast_reports_diagnostic() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 3]);
    let y = graph.input::<f32, _>("y", [4, 3]);
    let z = x.add(&y);
    graph.output("z", &z);

    let diagnostics = graph.validate().unwrap_err();
    let diagnostic = diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code == "broadcast_incompatible")
        .unwrap_or_else(|| panic!("expected broadcast diagnostic, got {diagnostics:?}"));
    assert!(diagnostic.provenance.is_some());
    assert!(
        diagnostic
            .provenance
            .as_ref()
            .unwrap()
            .file
            .ends_with("tests/basic.rs")
    );
}

#[test]
fn transpose_reshape_and_mean_interpret_correctly() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 3]);
    let transposed = x.transpose(&[1, 0]);
    let reshaped = transposed.reshape([3, 2]);
    let mean = reshaped.mean_axes(&[0]);
    graph.output("mean", &mean);

    let values = inputs(vec![(
        "x",
        Value::f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
    )]);
    let output = single_output(interpret(&graph, &values).unwrap(), "mean");
    let Value::F32(tensor) = output else {
        panic!("expected f32 output")
    };
    assert_eq!(tensor.shape(), vec![2]);
    assert_eq!(tensor.data(), vec![2.0, 5.0]);
}

#[test]
fn explicit_broadcast_interprets_correctly() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let y = x.broadcast_to([3, 2]);
    graph.output("y", &y);

    let values = inputs(vec![("x", Value::f32(vec![2], vec![7.0, 8.0]).unwrap())]);
    let output = single_output(interpret(&graph, &values).unwrap(), "y");
    let Value::F32(tensor) = output else {
        panic!("expected f32 output")
    };
    assert_eq!(tensor.shape(), vec![3, 2]);
    assert_eq!(tensor.data(), vec![7.0, 8.0, 7.0, 8.0, 7.0, 8.0]);
}

#[test]
fn i32_addition_supports_broadcasting() {
    let graph = Graph::new();
    let x = graph.input::<i32, _>("x", [2, 2]);
    let y = graph.input::<i32, _>("y", [2]);
    let z = x.add(&y);
    graph.output("z", &z);

    let values = inputs(vec![
        ("x", Value::i32(vec![2, 2], vec![1, 2, 3, 4]).unwrap()),
        ("y", Value::i32(vec![2], vec![10, 20]).unwrap()),
    ]);
    let output = single_output(interpret(&graph, &values).unwrap(), "z");
    let Value::I32(tensor) = output else {
        panic!("expected i32 output")
    };
    assert_eq!(tensor.data(), vec![11, 22, 13, 24]);
}

#[test]
fn symbolic_dimensions_are_bound_from_inputs() {
    let graph = Graph::new();
    let batch = Dim::symbol("batch");
    let x = graph.input::<f32, _>("x", [batch, Dim::Const(2)]);
    let y = x.add(&x);
    graph.output("y", &y);

    graph.validate().unwrap();
    let values = inputs(vec![(
        "x",
        Value::f32(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
    )]);
    let output = single_output(interpret(&graph, &values).unwrap(), "y");
    let Value::F32(tensor) = output else {
        panic!("expected f32 output")
    };
    assert_eq!(tensor.shape(), vec![3, 2]);
    assert_eq!(tensor.data(), vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0]);
}

#[test]
fn missing_input_is_a_runtime_error() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", &[1]);
    graph.output("x", &x);

    let result = interpret(&graph, &BTreeMap::new());
    assert!(matches!(result, Err(InterpretError::Runtime(_))));
}

#[test]
fn duplicate_outputs_are_rejected() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [1]);
    graph.output("same", &x);
    graph.output("same", &x);

    let diagnostics = graph.validate().unwrap_err();
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "duplicate_output"),
        "expected duplicate output diagnostic, got {diagnostics:?}"
    );
}

#[test]
fn node_order_is_stable() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [1]);
    let y = x.relu();
    let z = y.exp();
    graph.output("z", &z);

    let nodes = graph.nodes();
    assert_eq!(nodes.len(), 3);
    assert_eq!(nodes[0].id.index(), 0);
    assert_eq!(nodes[1].id.index(), 1);
    assert_eq!(nodes[2].id.index(), 2);
}

#[test]
fn tensor_data_constructor_returns_structured_error() {
    let error = ml_compiler::TensorData::<f32>::new(vec![2, 2], vec![1.0]).unwrap_err();
    assert_eq!(error.shape(), &[2, 2]);
    assert_eq!(error.expected(), 4);
    assert_eq!(error.actual(), 1);
}

#[test]
fn tensor_data_preserves_shape_data_invariant() {
    let tensor = ml_compiler::TensorData::new(vec![2], vec![1.0, 2.0]).unwrap();
    assert_eq!(tensor.shape(), &[2]);
    assert_eq!(tensor.data(), &[1.0, 2.0]);
    assert_eq!(tensor.into_parts(), (vec![2], vec![1.0, 2.0]));
}

#[test]
fn relu_propagates_nan() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [3]);
    let y = x.relu();
    graph.output("y", &y);

    let values = inputs(vec![(
        "x",
        Value::f32(vec![3], vec![-1.0, f32::NAN, 2.0]).unwrap(),
    )]);
    let output = single_output(interpret(&graph, &values).unwrap(), "y");
    let Value::F32(tensor) = output else {
        panic!("expected f32 output")
    };
    assert_eq!(tensor.data()[0], 0.0);
    assert!(tensor.data()[1].is_nan());
    assert_eq!(tensor.data()[2], 2.0);
}

#[test]
fn provenance_points_to_user_construction_site() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [1]);
    let y = x.relu();
    graph.output("y", &y);

    let nodes = graph.nodes();
    let input_provenance = nodes[0].provenance.as_ref().unwrap();
    let relu_provenance = nodes[1].provenance.as_ref().unwrap();
    assert!(input_provenance.file.ends_with("tests/basic.rs"));
    assert!(relu_provenance.file.ends_with("tests/basic.rs"));
    assert!(relu_provenance.line > input_provenance.line);
}

#[test]
fn max_and_min_reductions_interpret_f32_over_axes() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 3]);
    graph.output("row_max", &x.max_axes(&[1]));
    graph.output("col_min", &x.min_axes(&[0]));
    graph.output("all_max", &x.max_axes(&[0, 1]));
    graph.validate().unwrap();

    let values = inputs(vec![(
        "x",
        Value::f32(vec![2, 3], vec![1.0, -4.0, 3.0, -2.0, 5.0, 0.5]).unwrap(),
    )]);
    let outputs = interpret(&graph, &values).unwrap();
    let f32_output = |name: &str| {
        let Value::F32(tensor) = single_output(outputs.clone(), name) else {
            panic!("expected f32 output {name}")
        };
        (tensor.shape().to_vec(), tensor.data().to_vec())
    };
    assert_eq!(f32_output("row_max"), (vec![2], vec![3.0, 5.0]));
    assert_eq!(f32_output("col_min"), (vec![3], vec![-2.0, -4.0, 0.5]));
    assert_eq!(f32_output("all_max"), (vec![], vec![5.0]));
}

#[test]
fn max_and_min_reductions_interpret_i32_at_type_extremes() {
    let graph = Graph::new();
    let x = graph.input::<i32, _>("x", [2, 2]);
    graph.output("max", &x.max_axes(&[1]));
    graph.output("min", &x.min_axes(&[1]));
    graph.validate().unwrap();

    let values = inputs(vec![(
        "x",
        Value::i32(vec![2, 2], vec![i32::MIN, i32::MIN, i32::MAX, 7]).unwrap(),
    )]);
    let outputs = interpret(&graph, &values).unwrap();
    let Value::I32(max) = single_output(outputs.clone(), "max") else {
        panic!("expected i32 max output")
    };
    let Value::I32(min) = single_output(outputs, "min") else {
        panic!("expected i32 min output")
    };
    assert_eq!(max.data(), vec![i32::MIN, i32::MAX]);
    assert_eq!(min.data(), vec![i32::MIN, 7]);
}

#[test]
fn f32_max_and_min_reductions_ignore_nan_elements() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 2]);
    graph.output("max", &x.max_axes(&[1]));
    graph.output("min", &x.min_axes(&[1]));

    let values = inputs(vec![(
        "x",
        Value::f32(vec![2, 2], vec![f32::NAN, 2.0, f32::NAN, f32::NAN]).unwrap(),
    )]);
    let outputs = interpret(&graph, &values).unwrap();
    let Value::F32(max) = single_output(outputs.clone(), "max") else {
        panic!("expected f32 max output")
    };
    let Value::F32(min) = single_output(outputs, "min") else {
        panic!("expected f32 min output")
    };
    assert_eq!(max.data(), vec![2.0, f32::NEG_INFINITY]);
    assert_eq!(min.data(), vec![2.0, f32::INFINITY]);
}

#[test]
fn max_reduction_of_bool_reports_dtype_diagnostic() {
    let graph = Graph::new();
    let x = graph.input::<bool, _>("x", [2, 2]);
    graph.output("y", &x.max_axes(&[0]));

    let diagnostics = graph.validate().unwrap_err();
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "invalid_reduce_dtype"),
        "expected reduce dtype diagnostic, got {diagnostics:?}"
    );
}
