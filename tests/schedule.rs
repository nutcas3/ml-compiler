use ml_compiler::{
    BoundaryHandling, CompileConfig, CompileError, DecisionOutcome, Graph, MemorySpace,
    ScheduleTarget, Synchronization, compile,
};

fn compile_graph(graph: &Graph) -> ml_compiler::Compilation {
    compile(graph, &CompileConfig::new()).unwrap()
}

#[test]
fn elementwise_region_gets_default_tile_and_memory_schedule() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let a = x.relu();
    let b = a.exp();
    graph.output("y", &b);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().schedules().len(), 1);
    let schedule = &compilation.ir().schedules()[0];
    assert!(matches!(schedule.target(), ScheduleTarget::Region(_)));
    assert_eq!(schedule.nodes(), &[a.id(), b.id()]);
    assert_eq!(schedule.tile_sizes(), &[4]);
    assert_eq!(schedule.loop_order(), &[0]);
    assert_eq!(schedule.parallel_axes(), &[0]);
    assert_eq!(schedule.boundary_handling(), BoundaryHandling::Exact);
    assert_eq!(schedule.memory_placements()[&a.id()], MemorySpace::Register);
    assert_eq!(schedule.memory_placements()[&b.id()], MemorySpace::Global);
    assert_eq!(schedule.synchronization(), Synchronization::None);
    assert_eq!(schedule.register_estimate_bytes(), 8);
    assert_eq!(schedule.shared_memory_estimate_bytes(), 0);
}

#[test]
fn user_tile_is_preserved_in_region_schedule() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [8]);
    let a = x.relu().tile(&[4]);
    let b = a.exp();
    graph.output("y", &b);

    let compilation = compile_graph(&graph);
    let schedule = &compilation.ir().schedules()[0];
    assert_eq!(schedule.tile_sizes(), &[4]);
    assert_eq!(schedule.boundary_handling(), BoundaryHandling::Exact);

    let report = compilation
        .reports()
        .iter()
        .find(|report| report.contract().name == "schedule-analysis")
        .unwrap();
    assert!(
        report
            .decisions()
            .iter()
            .any(|decision| decision.outcome() == DecisionOutcome::AppliedUserRequired)
    );
}

#[test]
fn tile_rank_mismatch_is_a_compilation_error() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 2]);
    let y = x.relu().tile(&[4]);
    graph.output("y", &y);

    let CompileError::Validation(error) = compile(&graph, &CompileConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "invalid_tile_shape")
    );
}

#[test]
fn incompatible_tiles_in_one_fused_schedule_conflict() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [8]);
    let a = x.relu().tile(&[4]);
    let b = a.exp().tile(&[8]);
    graph.output("y", &b);

    let CompileError::Validation(error) = compile(&graph, &CompileConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "conflicting_schedule_tiles")
    );
}

#[test]
fn shared_memory_placement_controls_synchronization_and_estimate() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let a = x.relu().memory_space(MemorySpace::Shared);
    let b = a.exp();
    graph.output("y", &b);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().schedules().len(), 2);
    let schedule = &compilation.ir().schedules()[0];
    assert_eq!(schedule.memory_placements()[&a.id()], MemorySpace::Shared);
    assert!(!schedule.memory_placements().contains_key(&b.id()));
    assert_eq!(schedule.synchronization(), Synchronization::BlockWide);
    assert_eq!(schedule.shared_memory_estimate_bytes(), 16);
}

#[test]
fn read_only_constant_memory_is_rejected_for_computed_tensors() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu().memory_space(MemorySpace::Constant);
    graph.output("y", &y);

    let CompileError::Validation(error) = compile(&graph, &CompileConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "illegal_memory_placement")
    );
}

#[test]
fn deterministic_directive_is_recorded_in_schedule() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let a = x.relu().deterministic();
    let b = a.exp();
    graph.output("y", &b);

    let compilation = compile_graph(&graph);
    assert!(compilation.ir().schedules()[0].deterministic());
}

#[test]
fn unfused_matmul_gets_conservative_node_schedule() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 2]);
    let w = graph.input::<f32, _>("w", [2, 2]);
    let y = x.matmul(&w);
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().schedules().len(), 1);
    let schedule = &compilation.ir().schedules()[0];
    assert!(matches!(schedule.target(), ScheduleTarget::Node(_)));
    assert_eq!(schedule.nodes(), &[y.id()]);
    assert_eq!(schedule.parallel_axes(), &[] as &[usize]);
    assert_eq!(schedule.memory_placements()[&y.id()], MemorySpace::Global);
}

#[test]
fn schedules_are_in_topological_kernel_launch_order() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 2]);
    let w = graph.input::<f32, _>("w", [2, 2]);
    let z = x.matmul(&w);
    let a = z.relu();
    let b = a.exp();
    graph.output("y", &b);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().schedules().len(), 1);
    assert!(matches!(
        compilation.ir().schedules()[0].target(),
        ScheduleTarget::Region(_)
    ));
    assert_eq!(
        compilation.ir().schedules()[0].nodes(),
        &[z.id(), a.id(), b.id()]
    );
    assert_eq!(
        compilation.ir().schedules()[0].parallel_axes(),
        &[] as &[usize]
    );
    assert_eq!(
        compilation.ir().schedules()[0].memory_placements()[&z.id()],
        MemorySpace::Register
    );
    assert_eq!(
        compilation.ir().schedules()[0].memory_placements()[&b.id()],
        MemorySpace::Global
    );
}

#[test]
fn no_fuse_preserves_topological_kernel_launch_order() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 2]);
    let w = graph.input::<f32, _>("w", [2, 2]);
    let z = x.matmul(&w);
    let a = z.relu().no_fuse();
    let b = a.exp();
    graph.output("y", &b);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().schedules().len(), 3);
    assert_eq!(compilation.ir().schedules()[0].nodes(), &[z.id()]);
    assert_eq!(compilation.ir().schedules()[1].nodes(), &[a.id()]);
    assert_eq!(compilation.ir().schedules()[2].nodes(), &[b.id()]);
}

#[test]
fn zero_tile_dimensions_are_rejected() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu().tile(&[0]);
    graph.output("y", &y);

    let error = compile(&graph, &CompileConfig::new()).unwrap_err();
    let ml_compiler::CompileError::Validation(error) = error;
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "invalid_tile_directive")
    );
}

#[test]
fn fused_kernel_schedules_wait_for_independent_operand_producers() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 3]);
    let w = graph.input::<f32, _>("w", [3, 4]);
    let z = x.matmul(&w);
    let bias_input = graph.input::<f32, _>("bias_input", [4]);
    let bias_a = bias_input.relu();
    let bias = bias_a.exp();
    let y = z.add(&bias).relu();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    assert_eq!(compilation.ir().schedules().len(), 2);
    assert_eq!(
        compilation.ir().schedules()[0].nodes(),
        &[bias_a.id(), bias.id()]
    );
    assert!(compilation.ir().schedules()[1].nodes().contains(&z.id()));
    assert!(compilation.ir().schedules()[1].nodes().contains(&y.id()));
}
