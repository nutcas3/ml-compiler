use crate::backend::cuda::{CudaConfig, CudaKernel, CudaKernelKind, CudaModule};
use crate::ir::{BoundaryHandling, CompilerIr, Dim, Node, Op};
use std::fmt::Write as _;

/// Emits a deterministic machine-readable manifest without requiring a
/// serialization dependency.
pub(crate) fn emit_manifest(ir: &CompilerIr, module: &CudaModule, config: &CudaConfig) -> String {
    let mut manifest = String::new();
    manifest.push_str("{\n");
    manifest.push_str("  \"format_version\": 1,\n");
    manifest.push_str("  \"generator\": \"ml-compiler\",\n");
    manifest.push_str("  \"source\": {\n");
    manifest.push_str("    \"path\": \"cuda/kernels.cu\",\n");
    manifest.push_str("    \"format\": \"cuda-c++\"\n");
    manifest.push_str("  },\n");
    emit_target(&mut manifest, config);
    emit_compilation(&mut manifest, config);
    emit_interface(&mut manifest, ir);
    manifest.push_str("  \"kernels\": [");
    if module.kernels().is_empty() {
        manifest.push_str("]\n");
    } else {
        manifest.push('\n');
        for (index, kernel) in module.kernels().iter().enumerate() {
            emit_kernel(&mut manifest, kernel);
            if index + 1 == module.kernels().len() {
                manifest.push('\n');
            } else {
                manifest.push_str(",\n");
            }
        }
        manifest.push_str("  ]\n");
    }
    manifest.push_str("}\n");
    manifest
}

fn emit_target(manifest: &mut String, config: &CudaConfig) {
    manifest.push_str("  \"target\": {\n");
    let _ = writeln!(
        manifest,
        "    \"architecture\": \"{}\",",
        json_escape(config.architecture())
    );
    let _ = writeln!(
        manifest,
        "    \"optimization_level\": \"{}\",",
        json_escape(config.optimization_level())
    );
    let _ = writeln!(manifest, "    \"fast_math\": {},", config.fast_math());
    let _ = writeln!(
        manifest,
        "    \"max_block_threads\": {},",
        config.max_block_threads()
    );
    let _ = writeln!(
        manifest,
        "    \"max_shared_memory_bytes\": {}",
        config.max_shared_memory_bytes()
    );
    manifest.push_str("  },\n");
}

fn emit_compilation(manifest: &mut String, config: &CudaConfig) {
    let fast_math = if config.fast_math() {
        " --use_fast_math"
    } else {
        ""
    };
    let common = format!(
        "nvcc -arch={} {}{}",
        config.architecture(),
        config.optimization_level(),
        fast_math
    );
    manifest.push_str("  \"compilation\": {\n");
    manifest.push_str("    \"optional\": true,\n");
    let _ = writeln!(
        manifest,
        "    \"nvcc_cubin_command\": \"{}\",",
        json_escape(&format!(
            "{common} -cubin cuda/kernels.cu -o cuda/kernels.cubin"
        ))
    );
    let _ = writeln!(
        manifest,
        "    \"nvcc_ptx_command\": \"{}\"",
        json_escape(&format!(
            "{common} -ptx cuda/kernels.cu -o cuda/kernels.ptx"
        ))
    );
    manifest.push_str("  },\n");
}

fn emit_interface(manifest: &mut String, ir: &CompilerIr) {
    manifest.push_str("  \"interface\": {\n");
    manifest.push_str("    \"inputs\": [");
    let inputs = ir
        .nodes()
        .iter()
        .filter(|node| matches!(node.op, Op::Input { .. }))
        .collect::<Vec<_>>();
    if inputs.is_empty() {
        manifest.push_str("],\n");
    } else {
        manifest.push('\n');
        for (index, node) in inputs.iter().enumerate() {
            let Op::Input { name } = &node.op else {
                unreachable!("inputs were filtered by operation kind");
            };
            emit_interface_tensor(manifest, name, node);
            if index + 1 == inputs.len() {
                manifest.push('\n');
            } else {
                manifest.push_str(",\n");
            }
        }
        manifest.push_str("    ],\n");
    }

    manifest.push_str("    \"outputs\": [");
    if ir.outputs().is_empty() {
        manifest.push_str("]\n");
    } else {
        manifest.push('\n');
        for (index, (name, node_id)) in ir.outputs().iter().enumerate() {
            let node = ir.node(*node_id).expect("manifest node IDs are valid");
            emit_interface_tensor(manifest, name, node);
            if index + 1 == ir.outputs().len() {
                manifest.push('\n');
            } else {
                manifest.push_str(",\n");
            }
        }
        manifest.push_str("    ]\n");
    }
    manifest.push_str("  },\n");
}

fn emit_interface_tensor(manifest: &mut String, name: &str, node: &Node) {
    let shape = node
        .ty
        .shape
        .iter()
        .map(Dim::as_const)
        .collect::<Option<Vec<_>>>()
        .expect("CUDA manifests are emitted only after static-shape validation");
    manifest.push_str("      {\n");
    let _ = writeln!(manifest, "        \"name\": \"{}\",", json_escape(name));
    let _ = writeln!(manifest, "        \"node\": {},", node.id.index());
    let _ = writeln!(manifest, "        \"dtype\": \"{}\",", node.ty.dtype);
    let _ = writeln!(manifest, "        \"shape\": {}", json_usize_array(shape));
    manifest.push_str("      }");
}

fn emit_kernel(manifest: &mut String, kernel: &CudaKernel) {
    manifest.push_str("    {\n");
    let _ = writeln!(manifest, "      \"name\": \"{}\",", kernel.name());
    let _ = writeln!(manifest, "      \"kind\": \"{}\",", kernel.kind());
    let _ = writeln!(
        manifest,
        "      \"schedule\": \"{}\",",
        kernel.schedule_target()
    );
    let _ = writeln!(
        manifest,
        "      \"nodes\": {},",
        json_usize_array(kernel.nodes().iter().map(|node| node.index()))
    );
    let _ = writeln!(
        manifest,
        "      \"inputs\": {},",
        json_usize_array(kernel.inputs().iter().map(|node| node.index()))
    );
    let _ = writeln!(manifest, "      \"output\": {},", kernel.output().index());
    let _ = writeln!(
        manifest,
        "      \"output_dtype\": \"{}\",",
        kernel.output_dtype()
    );
    let _ = writeln!(
        manifest,
        "      \"output_shape\": {},",
        json_usize_array(kernel.output_shape().iter().copied())
    );
    let _ = writeln!(
        manifest,
        "      \"tile_sizes\": {},",
        json_usize_array(kernel.tile_sizes().iter().copied())
    );
    let _ = writeln!(
        manifest,
        "      \"boundary_handling\": \"{}\",",
        boundary_name(kernel.boundary_handling())
    );
    emit_launch(manifest, kernel);
    let _ = writeln!(
        manifest,
        "      \"shared_memory_bytes\": {}",
        kernel.shared_memory_bytes()
    );
    manifest.push_str("    }");
}

fn emit_launch(manifest: &mut String, kernel: &CudaKernel) {
    let (block, grid) = launch_dimensions(kernel);
    let _ = writeln!(
        manifest,
        "      \"block_dim\": {},",
        json_usize_array(block)
    );
    let _ = writeln!(manifest, "      \"grid_dim\": {},", json_usize_array(grid));
}

fn launch_dimensions(kernel: &CudaKernel) -> ([usize; 3], [usize; 3]) {
    match kernel.kind() {
        CudaKernelKind::Elementwise | CudaKernelKind::Reduce => {
            let threads = kernel.block_threads().max(1);
            let blocks = kernel.output_elements().div_ceil(threads);
            ([threads, 1, 1], [blocks, 1, 1])
        }
        CudaKernelKind::Matmul => {
            let rows = kernel.output_shape().first().copied().unwrap_or(0);
            let columns = kernel.output_shape().get(1).copied().unwrap_or(0);
            let tile_rows = kernel.tile_sizes().first().copied().unwrap_or(1).max(1);
            let tile_columns = kernel.tile_sizes().get(1).copied().unwrap_or(1).max(1);
            (
                [tile_columns, tile_rows, 1],
                [columns.div_ceil(tile_columns), rows.div_ceil(tile_rows), 1],
            )
        }
    }
}

fn boundary_name(boundary: BoundaryHandling) -> &'static str {
    match boundary {
        BoundaryHandling::Exact => "exact",
        BoundaryHandling::Predicated => "predicated",
    }
}

fn json_usize_array(values: impl IntoIterator<Item = usize>) -> String {
    let items = values
        .into_iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{items}]")
}

fn json_escape(value: &str) -> String {
    let mut escaped = String::new();
    for character in value.chars() {
        match character {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            character if character.is_control() => {
                let _ = write!(escaped, "\\u{:04x}", character as u32);
            }
            character => escaped.push(character),
        }
    }
    escaped
}
