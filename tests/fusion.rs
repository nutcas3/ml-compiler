use ml_compiler::{
    CompileConfig, CompileError, DecisionOutcome, FusionKind, Graph, Value, compile,
};
use std::collections::BTreeMap;

fn compile_graph(graph: &Graph) -> ml_compiler::Compilation {
    compile(graph, &CompileConfig::new()).unwrap()
}

#[test]
fn fusion_analysis_creates_automatic_elementwise_chain_region() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let a = x.relu();
    let b = a.exp();
    graph.output("y", &b);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().fusion_regions().len(), 1);
    let region = &compilation.ir().fusion_regions()[0];
    assert_eq!(region.kind(), FusionKind::ElementwiseChain);
    assert_eq!(region.nodes(), &[a.id(), b.id()]);
    assert_eq!(region.required_group(), None);

    let report = compilation
        .reports()
        .iter()
        .find(|report| report.contract().name == "fusion-analysis")
        .unwrap();
    assert!(
        report
            .decisions()
            .iter()
            .any(|decision| decision.outcome() == DecisionOutcome::AppliedLegalProfitable)
    );

    let mut inputs = BTreeMap::new();
    inputs.insert(
        "x".to_string(),
        Value::f32(vec![4], vec![-1.0, 0.0, 1.0, 2.0]).unwrap(),
    );
    let outputs = compilation.interpret(&inputs).unwrap();
    let Value::F32(tensor) = &outputs[0].1 else {
        panic!("expected f32 output")
    };
    assert_eq!(tensor.data(), vec![1.0, 1.0, std::f32::consts::E, 7.389056]);
}

#[test]
fn required_fusion_group_includes_intermediate_chain_operations() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let a = x.relu().fuse_group("epilogue");
    let intermediate = a.exp();
    let b = intermediate.tanh().fuse_group("epilogue");
    graph.output("y", &b);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().fusion_regions().len(), 1);
    let region = &compilation.ir().fusion_regions()[0];
    assert_eq!(region.nodes(), &[a.id(), intermediate.id(), b.id()]);
    assert_eq!(region.required_group(), Some("epilogue"));

    let report = compilation
        .reports()
        .iter()
        .find(|report| report.contract().name == "fusion-analysis")
        .unwrap();
    assert!(
        report
            .decisions()
            .iter()
            .any(|decision| decision.outcome() == DecisionOutcome::AppliedUserRequired)
    );
}

#[test]
fn fusion_analysis_creates_automatic_matmul_epilogue_region() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 2]);
    let w = graph.input::<f32, _>("w", [2, 2]);
    let z = x.matmul(&w);
    let a = z.relu();
    let b = a.exp();
    graph.output("y", &b);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().fusion_regions().len(), 1);
    let region = &compilation.ir().fusion_regions()[0];
    assert_eq!(region.kind(), FusionKind::MatmulEpilogue);
    assert_eq!(region.nodes(), &[z.id(), a.id(), b.id()]);
    assert_eq!(region.required_group(), None);
}

#[test]
fn required_fusion_group_can_cover_a_matmul_epilogue_chain() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 3]);
    let w = graph.input::<f32, _>("w", [3, 4]);
    let bias = graph.input::<f32, _>("bias", [4]);
    let z = x.matmul(&w).fuse_group("dense");
    let a = z.add(&bias);
    let b = a.relu().fuse_group("dense");
    graph.output("y", &b);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().fusion_regions().len(), 1);
    let region = &compilation.ir().fusion_regions()[0];
    assert_eq!(region.kind(), FusionKind::MatmulEpilogue);
    assert_eq!(region.nodes(), &[z.id(), a.id(), b.id()]);
    assert_eq!(region.required_group(), Some("dense"));
}

#[test]
fn graph_outputs_are_not_hidden_inside_fusion_regions() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let a = x.relu();
    let b = a.exp();
    graph.output("a", &a);
    graph.output("b", &b);

    let compilation = compile_graph(&graph);
    assert!(compilation.ir().fusion_regions().is_empty());
    let report = compilation
        .reports()
        .iter()
        .find(|report| report.contract().name == "fusion-analysis")
        .unwrap();
    assert!(report.decisions().iter().any(|decision| {
        decision.outcome() == DecisionOutcome::RejectedIllegal
            && decision.nodes() == [a.id(), b.id()]
    }));
}

#[test]
fn matmul_graph_outputs_are_not_hidden_inside_epilogue_regions() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 2]);
    let w = graph.input::<f32, _>("w", [2, 2]);
    let z = x.matmul(&w);
    let y = z.relu();
    graph.output("z", &z);
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    assert!(compilation.ir().fusion_regions().is_empty());
}

#[test]
fn no_fuse_blocks_automatic_fusion_and_is_reported() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let a = x.relu().no_fuse();
    let b = a.exp();
    graph.output("y", &b);

    let compilation = compile_graph(&graph);
    assert!(compilation.ir().fusion_regions().is_empty());

    let report = compilation
        .reports()
        .iter()
        .find(|report| report.contract().name == "fusion-analysis")
        .unwrap();
    assert!(report.decisions().iter().any(|decision| {
        decision.outcome() == DecisionOutcome::RejectedUserForbidden
            && decision.nodes() == [a.id(), b.id()]
    }));
}

#[test]
fn illegal_required_fusion_group_fails_compilation() {
    let graph = Graph::new();
    let small = graph.input::<f32, _>("small", [1]);
    let wide = graph.input::<f32, _>("wide", [4]);
    let a = small.relu().fuse_group("bad");
    let b = a.add(&wide).fuse_group("bad");
    graph.output("y", &b);

    let CompileError::Validation(error) = compile(&graph, &CompileConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "illegal_fusion_group")
    );
}

#[test]
fn nonregister_intermediate_memory_directive_blocks_automatic_fusion() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let a = x.relu().memory_space(ml_compiler::MemorySpace::Global);
    let b = a.exp();
    graph.output("y", &b);

    let compilation = compile_graph(&graph);
    assert!(compilation.ir().fusion_regions().is_empty());
    let report = compilation
        .reports()
        .iter()
        .find(|report| report.contract().name == "fusion-analysis")
        .unwrap();
    assert!(report.decisions().iter().any(|decision| {
        decision.outcome() == DecisionOutcome::RejectedUserForbidden
            && decision.nodes() == [a.id(), b.id()]
    }));
}

#[test]
fn required_fusion_conflicting_with_materialization_directive_fails() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let a = x
        .relu()
        .fuse_group("epilogue")
        .memory_space(ml_compiler::MemorySpace::Global);
    let b = a.exp().fuse_group("epilogue");
    graph.output("y", &b);

    let CompileError::Validation(error) = compile(&graph, &CompileConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "illegal_fusion_group")
    );
}

#[test]
fn multiple_independent_chains_get_disjoint_deterministic_regions() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let xa = x.relu();
    let xb = xa.exp();
    let y = graph.input::<f32, _>("y", [2]);
    let ya = y.relu();
    let yb = ya.exp();
    graph.output("x_out", &xb);
    graph.output("y_out", &yb);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().fusion_regions().len(), 2);
    let first = compilation.ir().fusion_regions()[0].nodes();
    let second = compilation.ir().fusion_regions()[1].nodes();
    assert!(first.iter().all(|node| !second.contains(node)));
}
