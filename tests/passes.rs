use ml_compiler::{CompileConfig, DecisionOutcome, Graph, Op, compile};

fn compile_graph(graph: &Graph) -> ml_compiler::Compilation {
    compile(graph, &CompileConfig::new()).unwrap()
}

#[test]
fn canonicalization_removes_noop_layout_operations() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let y = x.reshape([2]).transpose(&[0]).broadcast_to([2]);
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().nodes().len(), 1);
    assert!(matches!(compilation.ir().nodes()[0].op, Op::Input { .. }));

    let report = &compilation.reports()[0];
    assert_eq!(report.contract().name, "canonicalization");
    assert_eq!(report.decisions().len(), 3);
    assert!(
        report
            .decisions()
            .iter()
            .all(|decision| decision.outcome() == DecisionOutcome::AppliedCanonicalization)
    );
}

#[test]
fn canonicalization_sorts_reduction_axes() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 3]);
    let y = x.mean_axes(&[1, 0]);
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let reduce = compilation
        .ir()
        .nodes()
        .iter()
        .find_map(|node| match &node.op {
            Op::Reduce { axes, .. } => Some(axes.clone()),
            _ => None,
        })
        .unwrap();
    assert_eq!(reduce, vec![0, 1]);
}

#[test]
fn algebraic_simplification_removes_redundant_casts() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let y = x.cast::<f32>();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().nodes().len(), 1);
    assert_eq!(
        compilation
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
    assert_eq!(compilation.reports()[1].decisions().len(), 1);
}

#[test]
fn user_directives_preserve_noop_operations() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let y = x.reshape([2]).deterministic();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().nodes().len(), 2);
    assert!(
        compilation
            .ir()
            .nodes()
            .iter()
            .any(|node| matches!(node.op, Op::Reshape { .. }))
    );
    assert!(
        compilation
            .reports()
            .iter()
            .find(|report| report.contract().name == "canonicalization")
            .unwrap()
            .decisions()
            .iter()
            .any(|decision| decision.outcome() == DecisionOutcome::RejectedUserForbidden)
    );
}

#[test]
fn user_directives_report_preserved_redundant_casts() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let y = x.cast::<f32>().deterministic();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    assert!(
        compilation
            .ir()
            .nodes()
            .iter()
            .any(|node| node.id == y.id())
    );
    assert!(
        compilation
            .reports()
            .iter()
            .find(|report| report.contract().name == "algebraic-simplification")
            .unwrap()
            .decisions()
            .iter()
            .any(|decision| {
                decision.outcome() == DecisionOutcome::RejectedUserForbidden
                    && decision.nodes() == [y.id()]
            })
    );
}

#[test]
fn canonicalization_output_is_stable_and_deterministic() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let y = x.reshape([2]).cast::<f32>();
    graph.output("y", &y);
    let config = CompileConfig::new();

    let first = compile(&graph, &config).unwrap();
    let second = compile(&graph, &config).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.ir().nodes().len(), 1);
}

#[test]
fn dead_code_elimination_removes_unreachable_operations() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let _dead = x.relu();
    let y = x.exp();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().nodes().len(), 2);
    assert!(compilation.ir().nodes().iter().all(|node| !matches!(
        node.op,
        Op::Unary {
            op: ml_compiler::UnaryOp::Relu,
            ..
        }
    )));

    let report = compilation
        .reports()
        .iter()
        .find(|report| report.contract().name == "dead-code-elimination")
        .unwrap();
    assert_eq!(report.decisions().len(), 1);
    assert_eq!(report.nodes_before(), 3);
    assert_eq!(report.nodes_after(), 2);
}

#[test]
fn dead_code_elimination_preserves_user_directed_nodes() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let dead = x.relu().no_fuse();
    let y = x.exp();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().nodes().len(), 3);
    assert!(compilation.ir().directives().contains_key(&dead.id()));
}

#[test]
fn dead_code_elimination_remaps_live_directives() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let y = x.relu().no_fuse();
    let _dead = x.exp();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().nodes().len(), 2);
    assert!(compilation.ir().directives().contains_key(&y.id()));
    assert_eq!(compilation.ir().outputs()[0].1, y.id());
}

#[test]
fn rewrites_preserve_node_identity_across_compaction() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let dead = x.relu();
    let y = x.exp().no_fuse();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().outputs()[0].1, y.id());
    assert!(compilation.ir().directives().contains_key(&y.id()));
    assert_eq!(
        compilation
            .ir()
            .nodes()
            .iter()
            .map(|node| node.id)
            .collect::<Vec<_>>(),
        vec![x.id(), y.id()]
    );
    assert!(
        compilation
            .reports()
            .iter()
            .find(|report| report.contract().name == "dead-code-elimination")
            .unwrap()
            .decisions()
            .iter()
            .any(|decision| decision.nodes() == [dead.id()])
    );
}

#[test]
fn canonicalization_does_not_reuse_removed_node_ids() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let y = x.reshape([2]).transpose(&[0]).broadcast_to([2]);
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().outputs()[0].1, x.id());
    assert_eq!(compilation.ir().nodes()[0].id, x.id());
    assert!(
        compilation
            .reports()
            .iter()
            .find(|report| report.contract().name == "canonicalization")
            .unwrap()
            .decisions()
            .iter()
            .any(|decision| decision.nodes() == [y.id()])
    );
}

#[test]
fn dead_code_elimination_preserves_declared_input_interface() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let unused = graph.input::<f32, _>("unused", [3]);
    let dead = unused.relu();
    let y = x.exp();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    assert!(
        compilation
            .ir()
            .nodes()
            .iter()
            .any(|node| node.id == unused.id())
    );
    assert!(
        !compilation
            .ir()
            .nodes()
            .iter()
            .any(|node| node.id == dead.id())
    );
}
