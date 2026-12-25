use ml_compiler::{CompileConfig, CompileError, Directive, Graph, MemorySpace, compile};

fn compile_error(graph: &Graph) -> CompileError {
    compile(graph, &CompileConfig::new()).unwrap_err()
}

#[test]
fn duplicate_directives_are_deterministically_normalized() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu().deterministic().deterministic().no_fuse().no_fuse();
    graph.output("y", &y);

    let compilation = compile(&graph, &CompileConfig::new()).unwrap();
    assert_eq!(
        compilation.ir().directives().get(&y.id()).unwrap(),
        &vec![Directive::NoFuse, Directive::Deterministic]
    );

    let report = compilation
        .reports()
        .iter()
        .find(|report| report.contract().name == "directive-resolution")
        .unwrap();
    assert_eq!(report.decisions().len(), 1);
}

#[test]
fn no_fuse_conflicts_with_multi_node_required_fusion_group() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu().fuse_group("epilogue").no_fuse();
    let z = y.exp().fuse_group("epilogue");
    graph.output("z", &z);

    let CompileError::Validation(error) = compile_error(&graph);
    let diagnostic = error
        .diagnostics()
        .iter()
        .find(|diagnostic| diagnostic.code == "conflicting_fuse_directives")
        .unwrap();
    assert!(diagnostic.provenance.is_some());
    assert!(
        diagnostic
            .to_string()
            .contains("tests/directive_resolution.rs")
    );
}

#[test]
fn distinct_fusion_groups_on_one_node_conflict() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu().fuse_group("first").fuse_group("second");
    graph.output("y", &y);

    let CompileError::Validation(error) = compile_error(&graph);
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "conflicting_fuse_groups")
    );
}

#[test]
fn distinct_tile_or_memory_directives_conflict() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x
        .relu()
        .tile(&[2])
        .tile(&[4])
        .memory_space(MemorySpace::Register)
        .memory_space(MemorySpace::Shared);
    graph.output("y", &y);

    let CompileError::Validation(error) = compile_error(&graph);
    let codes = error
        .diagnostics()
        .iter()
        .map(|diagnostic| diagnostic.code)
        .collect::<Vec<_>>();
    assert!(codes.contains(&"conflicting_tile_directives"));
    assert!(codes.contains(&"conflicting_memory_spaces"));
}

#[test]
fn malformed_tile_and_empty_fusion_group_are_diagnosed() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu().tile(&[]).fuse_group("");
    graph.output("y", &y);

    let CompileError::Validation(error) = compile_error(&graph);
    let codes = error
        .diagnostics()
        .iter()
        .map(|diagnostic| diagnostic.code)
        .collect::<Vec<_>>();
    assert!(codes.contains(&"invalid_tile_directive"));
    assert!(codes.contains(&"invalid_fuse_group"));
}

#[test]
fn singleton_fuse_group_does_not_conflict_with_no_fuse() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu().fuse_group("single").no_fuse();
    graph.output("y", &y);

    compile(&graph, &CompileConfig::new()).unwrap();
}

#[test]
fn directives_on_inputs_are_diagnosed_instead_of_ignored() {
    let graph = Graph::new();
    let x = graph
        .input::<f32, _>("x", [4])
        .memory_space(MemorySpace::Constant);
    let y = x.relu();
    graph.output("y", &y);

    let CompileError::Validation(error) = compile(&graph, &CompileConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "unsupported_directive_target")
    );
}
