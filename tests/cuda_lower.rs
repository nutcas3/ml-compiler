use ml_compiler::{
    CompileConfig, CudaConfig, CudaKernelKind, Graph, MemorySpace, compile, lower_cuda,
};

fn compile_graph(graph: &Graph) -> ml_compiler::Compilation {
    compile(graph, &CompileConfig::new()).unwrap()
}

#[test]
fn fused_elementwise_chain_lowers_to_one_kernel() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let a = x.relu();
    let b = a.exp();
    graph.output("y", &b);

    let compilation = compile_graph(&graph);
    let module = lower_cuda(&compilation, &CudaConfig::new()).unwrap();
    assert_eq!(module.kernels().len(), 1);
    let kernel = &module.kernels()[0];
    assert_eq!(kernel.kind(), CudaKernelKind::Elementwise);
    assert_eq!(kernel.nodes(), &[a.id(), b.id()]);
    assert_eq!(kernel.inputs(), &[x.id()]);
    assert_eq!(kernel.output(), b.id());
    assert_eq!(kernel.output_shape(), &[4]);
    assert_eq!(kernel.block_threads(), 128);
}

#[test]
fn matmul_lowers_to_output_tiled_kernel() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [32, 16]);
    let w = graph.input::<f32, _>("w", [16, 32]);
    let y = x.matmul(&w);
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let module = lower_cuda(&compilation, &CudaConfig::new()).unwrap();
    assert_eq!(module.kernels().len(), 1);
    let kernel = &module.kernels()[0];
    assert_eq!(kernel.kind(), CudaKernelKind::Matmul);
    assert_eq!(kernel.inputs(), &[x.id(), w.id()]);
    assert_eq!(kernel.tile_sizes(), &[16, 16]);
    assert_eq!(kernel.block_threads(), 256);
}

#[test]
fn sum_reduction_lowers_to_reduction_kernel() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 3]);
    let y = x.sum_axes(&[1]);
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let module = lower_cuda(&compilation, &CudaConfig::new()).unwrap();
    assert_eq!(module.kernels().len(), 1);
    assert_eq!(module.kernels()[0].kind(), CudaKernelKind::Reduce);
}

#[test]
fn fused_checked_integer_arithmetic_is_not_miscompiled() {
    let graph = Graph::new();
    let x = graph.input::<i32, _>("x", [4]);
    let a = x.add(&x);
    let y = a.multiply(&a);
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let error = lower_cuda(&compilation, &CudaConfig::new()).unwrap_err();
    let diagnostic = error
        .diagnostics()
        .iter()
        .find(|diagnostic| diagnostic.code == "unsupported_cuda_lowering")
        .unwrap();
    assert!(diagnostic.provenance.is_some());
}

fn chained_inputs_graph(input_count: usize) -> Graph {
    let graph = Graph::new();
    let inputs = (0..input_count)
        .map(|index| graph.input::<f32, _>(format!("x{index}"), [4]))
        .collect::<Vec<_>>();
    let mut acc = inputs[0].add(&inputs[1]);
    for input in &inputs[2..] {
        acc = acc.add(input);
    }
    graph.output("y", &acc);
    graph
}

#[test]
fn kernel_parameter_budget_has_an_exact_conservative_boundary() {
    let accepted = compile_graph(&chained_inputs_graph(511));
    lower_cuda(&accepted, &CudaConfig::new()).unwrap();

    let rejected = compile_graph(&chained_inputs_graph(512));
    let error = lower_cuda(&rejected, &CudaConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "cuda_resource_limit")
    );
}

#[test]
fn symbolic_shapes_are_backend_diagnostics() {
    let graph = Graph::new();
    let n = Graph::dim("n");
    let x = graph.input::<f32, _>("x", [n]);
    let y = x.relu();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let error = lower_cuda(&compilation, &CudaConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "unsupported_cuda_dynamic_shape")
    );
}

#[test]
fn zero_sized_tensors_are_structured_backend_diagnostics() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [0, 3]);
    let y = x.relu();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let error = lower_cuda(&compilation, &CudaConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "unsupported_cuda_shape")
    );
}

#[test]
fn element_count_overflow_is_a_structured_backend_diagnostic() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [usize::MAX, 2]);
    let y = x.relu();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let error = lower_cuda(&compilation, &CudaConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "unsupported_cuda_shape")
    );
}

#[test]
fn cuda_block_thread_limit_is_validated() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let config = CudaConfig::new().with_max_block_threads(1025);
    let error = lower_cuda(&compilation, &config).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "invalid_cuda_config")
    );
}

#[test]
fn cuda_grid_launch_limits_are_validated() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [usize::MAX]);
    let y = x.relu();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let error = lower_cuda(&compilation, &CudaConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "cuda_resource_limit")
    );
}

#[test]
fn shared_memory_placement_is_reported_until_lowered() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu().memory_space(MemorySpace::Shared);
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let error = lower_cuda(&compilation, &CudaConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "unsupported_cuda_memory_space")
    );
}

#[test]
fn explicit_intermediate_global_memory_is_materialized_by_fusion_boundaries() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let a = x.relu().memory_space(MemorySpace::Global);
    let y = a.exp();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let module = lower_cuda(&compilation, &CudaConfig::new()).unwrap();
    assert_eq!(module.kernels().len(), 2);
    assert_eq!(module.kernels()[0].output(), a.id());
    assert_eq!(module.kernels()[1].output(), y.id());
}

#[test]
fn register_only_kernel_outputs_are_rejected() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu().memory_space(MemorySpace::Register);
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let error = lower_cuda(&compilation, &CudaConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "unsupported_cuda_memory_space")
    );
}

#[test]
fn unimplemented_elementwise_tiles_are_rejected_instead_of_ignored() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu().tile(&[2]);
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let error = lower_cuda(&compilation, &CudaConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "unsupported_cuda_schedule")
    );
}

#[test]
fn matmul_tile_resource_limits_are_checked() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [32, 16]);
    let w = graph.input::<f32, _>("w", [16, 32]);
    let y = x.matmul(&w).tile(&[32, 32]);
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let error = lower_cuda(&compilation, &CudaConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "cuda_resource_limit")
    );
}

#[test]
fn checked_integer_sum_is_not_miscompiled() {
    let graph = Graph::new();
    let x = graph.input::<i32, _>("x", [2, 3]);
    let y = x.sum_axes(&[1]);
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let error = lower_cuda(&compilation, &CudaConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "unsupported_cuda_lowering")
    );
}

#[test]
fn excessive_tensor_rank_is_a_structured_backend_diagnostic() {
    let accepted = Graph::new();
    let x = accepted.input::<f32, _>("x", vec![1; 32]);
    let y = x.relu();
    accepted.output("y", &y);
    lower_cuda(&compile_graph(&accepted), &CudaConfig::new()).unwrap();

    let rejected = Graph::new();
    let x = rejected.input::<f32, _>("x", vec![1; 33]);
    let y = x.relu();
    rejected.output("y", &y);
    let error = lower_cuda(&compile_graph(&rejected), &CudaConfig::new()).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "unsupported_cuda_shape"
                && diagnostic.message.contains("rank 33"))
    );
}
