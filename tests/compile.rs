use ml_compiler::{CompileConfig, Graph, Value, compile};
use std::collections::BTreeMap;

#[test]
fn compile_preserves_reference_semantics_without_mutating_input_graph() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let y = x.relu();
    graph.output("y", &y);
    let nodes_before = graph.nodes();

    let compilation = compile(&graph, &CompileConfig::new()).unwrap();
    assert_eq!(graph.nodes(), nodes_before);

    let mut inputs = BTreeMap::new();
    inputs.insert(
        "x".to_string(),
        Value::f32(vec![2], vec![-1.0, 2.0]).unwrap(),
    );
    let outputs = compilation.interpret(&inputs).unwrap();
    let Value::F32(tensor) = &outputs[0].1 else {
        panic!("expected f32 output")
    };
    assert_eq!(tensor.data(), vec![0.0, 2.0]);
}

#[test]
fn compilation_is_deterministic_for_identical_input_and_config() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let y = x.exp();
    graph.output("y", &y);
    let config = CompileConfig::new();

    let first = compile(&graph, &config).unwrap();
    let second = compile(&graph, &config).unwrap();
    assert_eq!(first, second);
    assert_eq!(
        first
            .reports()
            .iter()
            .map(|report| report.contract().name)
            .collect::<Vec<_>>(),
        vec![
            "canonicalization",
            "algebraic-simplification",
            "directive-resolution",
            "dead-code-elimination",
            "fusion-analysis",
            "schedule-analysis",
        ]
    );
}

#[test]
fn post_pass_validation_can_be_configured() {
    let config = CompileConfig::new().with_validation_after_passes(false);
    assert!(!config.validate_after_passes());
}
