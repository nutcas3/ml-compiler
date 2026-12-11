use ml_compiler::{Directive, Graph, MemorySpace};

#[test]
fn directives_attach_to_existing_tensor_node() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x
        .relu()
        .no_fuse()
        .fuse_group("epilogue")
        .tile(&[16])
        .memory_space(MemorySpace::Register)
        .deterministic();
    graph.output("y", &y);

    graph.validate().unwrap();
    let directives = graph.directives();
    let attached = directives.get(&y.id()).unwrap();
    assert_eq!(
        attached,
        &vec![
            Directive::NoFuse,
            Directive::FuseGroup("epilogue".to_string()),
            Directive::Tile(vec![16]),
            Directive::MemorySpace(MemorySpace::Register),
            Directive::Deterministic,
        ]
    );
}

#[test]
fn directive_methods_preserve_node_identity() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu();
    let directed = y.no_fuse();

    assert_eq!(y, directed);
    assert_eq!(y.id(), directed.id());
}
