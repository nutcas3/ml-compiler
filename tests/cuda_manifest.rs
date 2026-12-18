use ml_compiler::{CompileConfig, CudaConfig, Graph, compile, generate_cuda};

fn compile_graph(graph: &Graph) -> ml_compiler::Compilation {
    compile(graph, &CompileConfig::new()).unwrap()
}

#[test]
fn manifest_records_target_flags_kernel_metadata_and_launch_shape() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu().exp();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let artifact = generate_cuda(&compilation, &CudaConfig::new()).unwrap();
    let expected = r#"{
  "format_version": 1,
  "generator": "ml-compiler",
  "source": {
    "path": "cuda/kernels.cu",
    "format": "cuda-c++"
  },
  "target": {
    "architecture": "sm_80",
    "optimization_level": "-O3",
    "fast_math": false,
    "max_block_threads": 256,
    "max_shared_memory_bytes": 49152
  },
  "compilation": {
    "optional": true,
    "nvcc_cubin_command": "nvcc -arch=sm_80 -O3 -cubin cuda/kernels.cu -o cuda/kernels.cubin",
    "nvcc_ptx_command": "nvcc -arch=sm_80 -O3 -ptx cuda/kernels.cu -o cuda/kernels.ptx"
  },
  "interface": {
    "inputs": [
      {
        "name": "x",
        "node": 0,
        "dtype": "f32",
        "shape": [4]
      }
    ],
    "outputs": [
      {
        "name": "y",
        "node": 2,
        "dtype": "f32",
        "shape": [4]
      }
    ]
  },
  "kernels": [
    {
      "name": "mlc_kernel_0",
      "kind": "elementwise",
      "schedule": "region:0",
      "nodes": [1, 2],
      "inputs": [0],
      "output": 2,
      "output_dtype": "f32",
      "output_shape": [4],
      "tile_sizes": [4],
      "boundary_handling": "exact",
      "block_dim": [128, 1, 1],
      "grid_dim": [1, 1, 1],
      "shared_memory_bytes": 0
    }
  ]
}
"#;
    assert_eq!(artifact.manifest(), expected);
}

#[test]
fn fast_math_is_explicitly_recorded_in_compilation_commands() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let config = CudaConfig::new().with_fast_math(true);
    let artifact = generate_cuda(&compilation, &config).unwrap();
    assert!(artifact.manifest().contains(r#""fast_math": true"#));
    assert!(artifact.manifest().contains("--use_fast_math"));
    assert!(artifact.source().contains("// fast_math: true"));
}

#[test]
fn matmul_manifest_records_two_dimensional_launch_geometry() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [20, 3]);
    let w = graph.input::<f32, _>("w", [3, 18]);
    let y = x.matmul(&w);
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let artifact = generate_cuda(&compilation, &CudaConfig::new()).unwrap();
    assert!(artifact.manifest().contains(r#""block_dim": [16, 16, 1]"#));
    assert!(artifact.manifest().contains(r#""grid_dim": [2, 2, 1]"#));
}

#[test]
fn invalid_cuda_configuration_is_a_structured_diagnostic() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let config = CudaConfig::new().with_architecture("");
    let error = generate_cuda(&compilation, &config).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "invalid_cuda_config")
    );
}

#[test]
fn multiword_optimization_flags_are_config_diagnostics() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let config = CudaConfig::new().with_optimization_level("-O3 -lineinfo");
    let error = generate_cuda(&compilation, &config).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "invalid_cuda_config")
    );
}

#[test]
fn precision_flags_cannot_be_smuggled_through_optimization_level() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    for flag in [
        "--use_fast_math",
        "-use_fast_math",
        "--fmad=false",
        "-lineinfo",
    ] {
        let config = CudaConfig::new().with_optimization_level(flag);
        let error = generate_cuda(&compilation, &config).unwrap_err();
        assert!(
            error
                .diagnostics()
                .iter()
                .any(|diagnostic| diagnostic.code == "invalid_cuda_config"),
            "expected {flag} to be rejected"
        );
    }
}

#[test]
fn manifest_is_deterministic() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu().exp();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let config = CudaConfig::new();
    let first = generate_cuda(&compilation, &config).unwrap();
    let second = generate_cuda(&compilation, &config).unwrap();
    assert_eq!(first.manifest(), second.manifest());
}

#[test]
fn manifest_records_direct_input_outputs_without_inventing_copy_kernels() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2, 3]);
    graph.output("x_copy", &x);

    let compilation = compile_graph(&graph);
    let artifact = generate_cuda(&compilation, &CudaConfig::new()).unwrap();
    assert!(artifact.manifest().contains(r#""kernels": []"#));
    assert!(artifact.manifest().contains(r#""name": "x""#));
    assert!(artifact.manifest().contains(r#""name": "x_copy""#));
    assert!(artifact.manifest().contains(r#""node": 0"#));
}

#[test]
fn control_characters_in_architecture_are_config_diagnostics() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [4]);
    let y = x.relu();
    graph.output("y", &y);

    let compilation = compile_graph(&graph);
    let config = CudaConfig::new().with_architecture("sm_80\0unexpected");
    let error = generate_cuda(&compilation, &config).unwrap_err();
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.code == "invalid_cuda_config")
    );
}

#[test]
fn interface_names_are_json_escaped() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("input\"\\\n", [4]);
    let y = x.relu();
    graph.output("output\"\\\t", &y);

    let compilation = compile_graph(&graph);
    let artifact = generate_cuda(&compilation, &CudaConfig::new()).unwrap();
    assert!(artifact.manifest().contains(r#""name": "input\"\\\n""#));
    assert!(artifact.manifest().contains(r#""name": "output\"\\\t""#));
}

#[test]
fn manifest_preserves_unused_declared_inputs_in_the_interface() {
    let graph = Graph::new();
    let x = graph.input::<f32, _>("x", [2]);
    let _unused = graph.input::<f32, _>("unused", [3]);
    let y = x.relu();
    graph.output("y", &y);

    let artifact = generate_cuda(&compile_graph(&graph), &CudaConfig::new()).unwrap();
    assert!(artifact.manifest().contains(r#""name": "x""#));
    assert!(artifact.manifest().contains(r#""name": "unused""#));
}
