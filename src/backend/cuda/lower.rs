use crate::backend::cuda::{CudaConfig, CudaError, CudaKernel, CudaKernelKind, CudaModule};
use crate::compiler::Compilation;
use crate::ir::{
    CompilerIr, DType, Diagnostic, Dim, Directive, MemorySpace, Node, NodeId, Op, ReduceOp,
    Schedule,
};
use std::collections::BTreeSet;

/// Lowers compiled schedule metadata into deterministic CUDA-specific kernel IR.
///
/// CUDA lowering currently requires static shapes. Symbolic dimensions,
/// unsupported operations, unavailable memory-placement lowering, and target
/// resource violations are reported as structured backend diagnostics.
///
/// # Errors
///
/// Returns [`CudaError`] when any schedule cannot be lowered into supported
/// correctness-first CUDA kernel IR.
pub fn lower_cuda(compilation: &Compilation, config: &CudaConfig) -> Result<CudaModule, CudaError> {
    let ir = compilation.ir();
    let mut diagnostics = Vec::new();
    validate_config(config, &mut diagnostics);
    validate_static_ir(ir, &mut diagnostics);
    if !diagnostics.is_empty() {
        return Err(CudaError::new(diagnostics));
    }

    let mut kernels = Vec::new();
    for schedule in ir.schedules() {
        match lower_schedule(ir, schedule, config) {
            Ok(kernel) => kernels.push(kernel),
            Err(mut errors) => diagnostics.append(&mut errors),
        }
    }

    if diagnostics.is_empty() {
        Ok(CudaModule::new(kernels))
    } else {
        Err(CudaError::new(diagnostics))
    }
}

fn lower_schedule(
    ir: &CompilerIr,
    schedule: &Schedule,
    config: &CudaConfig,
) -> Result<CudaKernel, Vec<Diagnostic>> {
    let nodes = schedule.nodes();
    let output = *nodes.last().expect("schedules contain at least one node");
    let output_node = node_at(ir, output);
    let output_shape = static_shape(&output_node.ty.shape).expect("static shapes prevalidated");
    let mut diagnostics = Vec::new();

    let kind = classify_kernel(ir, nodes, &mut diagnostics);
    validate_memory_placements(ir, schedule, output, &mut diagnostics);

    if schedule.shared_memory_estimate_bytes() > config.max_shared_memory_bytes() {
        diagnostics.push(Diagnostic::error(
            "cuda_resource_limit",
            format!(
                "schedule requires {} bytes of shared memory, exceeding the configured limit of {} bytes",
                schedule.shared_memory_estimate_bytes(),
                config.max_shared_memory_bytes()
            ),
            Some(output),
        ));
    }

    let block_threads = match kind {
        Some(CudaKernelKind::Elementwise | CudaKernelKind::Reduce) => {
            config.max_block_threads().min(128)
        }
        Some(CudaKernelKind::Matmul) => {
            matmul_block_threads(schedule, config, output, &mut diagnostics)
        }
        None => 0,
    };

    if let Some(kind) = kind {
        validate_user_tile_support(ir, schedule, kind, &mut diagnostics);
        validate_launch_bounds(
            kind,
            &output_shape,
            schedule,
            block_threads,
            output,
            &mut diagnostics,
        );
    }

    if matches!(
        kind,
        Some(CudaKernelKind::Elementwise | CudaKernelKind::Reduce)
    ) && block_threads == 0
    {
        diagnostics.push(Diagnostic::error(
            "cuda_resource_limit",
            "the configured CUDA block-thread limit is zero",
            Some(output),
        ));
    }

    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }

    let Some(kind) = kind else {
        return Err(vec![Diagnostic::error(
            "unsupported_cuda_lowering",
            "schedule could not be classified as a supported CUDA kernel template",
            Some(output),
        )]);
    };

    Ok(CudaKernel::new(
        format!("mlc_kernel_{}", schedule.id().index()),
        kind,
        schedule.target(),
        nodes.to_vec(),
        kernel_inputs(ir, nodes),
        output,
        output_node.ty.dtype,
        output_shape,
        schedule.tile_sizes().to_vec(),
        schedule.boundary_handling(),
        block_threads,
        schedule.shared_memory_estimate_bytes(),
    ))
}

fn classify_kernel(
    ir: &CompilerIr,
    nodes: &[NodeId],
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<CudaKernelKind> {
    if nodes.len() == 1 {
        let node = node_at(ir, nodes[0]);
        return match &node.op {
            Op::Matmul { .. } => Some(CudaKernelKind::Matmul),
            Op::Reduce { op, .. } => {
                validate_reduce_lowering(node, *op, diagnostics);
                Some(CudaKernelKind::Reduce)
            }
            Op::Unary { .. } | Op::Binary { .. } => {
                validate_elementwise_arithmetic(node, diagnostics);
                Some(CudaKernelKind::Elementwise)
            }
            Op::Cast { .. }
            | Op::BroadcastTo { .. }
            | Op::Reshape { .. }
            | Op::Transpose { .. } => Some(CudaKernelKind::Elementwise),
            Op::Input { .. } => {
                diagnostics.push(Diagnostic::error(
                    "unsupported_cuda_lowering",
                    "input nodes do not require CUDA kernel lowering",
                    Some(node.id),
                ));
                None
            }
        };
    }

    if nodes
        .iter()
        .all(|node| matches!(node_at(ir, *node).op, Op::Unary { .. } | Op::Binary { .. }))
    {
        for node in nodes {
            validate_elementwise_arithmetic(node_at(ir, *node), diagnostics);
        }
        return Some(CudaKernelKind::Elementwise);
    }

    if nodes.len() > 1
        && matches!(node_at(ir, nodes[0]).op, Op::Matmul { .. })
        && nodes[1..]
            .iter()
            .all(|node| matches!(node_at(ir, *node).op, Op::Unary { .. } | Op::Binary { .. }))
    {
        return Some(CudaKernelKind::Matmul);
    }

    diagnostics.push(Diagnostic::error(
        "unsupported_cuda_lowering",
        "only linear elementwise and matmul-epilogue fusion regions are supported by CUDA lowering",
        nodes.first().copied(),
    ));
    None
}

fn validate_elementwise_arithmetic(node: &Node, diagnostics: &mut Vec<Diagnostic>) {
    if node.ty.dtype != DType::F32 {
        diagnostics.push(Diagnostic::error(
            "unsupported_cuda_lowering",
            format!(
                "{} arithmetic over {} is not lowered because CPU reference semantics include checked integer errors",
                node.op.kind(),
                node.ty.dtype
            ),
            Some(node.id),
        ));
    }
}

fn validate_reduce_lowering(node: &Node, op: ReduceOp, diagnostics: &mut Vec<Diagnostic>) {
    match (node.ty.dtype, op) {
        (DType::F32, _) | (DType::I32, ReduceOp::Max | ReduceOp::Min) => {}
        (DType::I32, ReduceOp::Sum) => diagnostics.push(Diagnostic::error(
            "unsupported_cuda_lowering",
            "i32 sum reduction is not lowered because the CPU reference uses checked-overflow semantics",
            Some(node.id),
        )),
        (_, _) => diagnostics.push(Diagnostic::error(
            "unsupported_cuda_lowering",
            format!(
                "reduction {} over dtype {} does not have a correctness-preserving CUDA lowering",
                op, node.ty.dtype
            ),
            Some(node.id),
        )),
    }
}

fn validate_launch_bounds(
    kind: CudaKernelKind,
    output_shape: &[usize],
    schedule: &Schedule,
    block_threads: usize,
    output: NodeId,
    diagnostics: &mut Vec<Diagnostic>,
) {
    const MAX_GRID_X: usize = (u32::MAX / 2) as usize;
    const MAX_GRID_Y: usize = 65_535;

    let (grid_x, grid_y) = match kind {
        CudaKernelKind::Elementwise | CudaKernelKind::Reduce => {
            if block_threads == 0 {
                return;
            }
            let elements = output_shape.iter().product::<usize>();
            (elements.div_ceil(block_threads), 1)
        }
        CudaKernelKind::Matmul => {
            if schedule.tile_sizes().len() != 2 || output_shape.len() != 2 {
                return;
            }
            (
                output_shape[1].div_ceil(schedule.tile_sizes()[1]),
                output_shape[0].div_ceil(schedule.tile_sizes()[0]),
            )
        }
    };
    if grid_x > MAX_GRID_X {
        diagnostics.push(Diagnostic::error(
            "cuda_resource_limit",
            format!("CUDA grid x dimension {grid_x} exceeds the launch limit {MAX_GRID_X}"),
            Some(output),
        ));
    }
    if grid_y > MAX_GRID_Y {
        diagnostics.push(Diagnostic::error(
            "cuda_resource_limit",
            format!("CUDA grid y dimension {grid_y} exceeds the launch limit {MAX_GRID_Y}"),
            Some(output),
        ));
    }
}

fn validate_user_tile_support(
    ir: &CompilerIr,
    schedule: &Schedule,
    kind: CudaKernelKind,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if matches!(kind, CudaKernelKind::Matmul) {
        return;
    }
    for node in schedule.nodes() {
        let has_tile_directive = ir.directives.get(node).is_some_and(|directives| {
            directives
                .iter()
                .any(|directive| matches!(directive, Directive::Tile(_)))
        });
        if has_tile_directive {
            diagnostics.push(Diagnostic::error(
                "unsupported_cuda_schedule",
                format!(
                    "explicit tile directives are not implemented for {kind} CUDA lowering and cannot be silently ignored"
                ),
                Some(*node),
            ));
        }
    }
}

fn validate_memory_placements(
    ir: &CompilerIr,
    schedule: &Schedule,
    output: NodeId,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for (node, space) in schedule.memory_placements() {
        let required = if *node == output {
            MemorySpace::Global
        } else {
            MemorySpace::Register
        };
        if *space != required {
            let role = if *node == output {
                "kernel outputs"
            } else {
                "fused intermediate values"
            };
            diagnostics.push(Diagnostic::error(
                "unsupported_cuda_memory_space",
                format!(
                    "memory space {space} cannot satisfy the current CUDA lowering: {role} must use {required} memory"
                ),
                Some(*node),
            ));
        }
        if node_at(ir, *node).id != *node {
            diagnostics.push(Diagnostic::error(
                "invalid_cuda_schedule",
                "schedule memory placement references a missing node",
                Some(*node),
            ));
        }
    }
}

fn matmul_block_threads(
    schedule: &Schedule,
    config: &CudaConfig,
    output: NodeId,
    diagnostics: &mut Vec<Diagnostic>,
) -> usize {
    if schedule.tile_sizes().len() != 2 {
        diagnostics.push(Diagnostic::error(
            "invalid_cuda_schedule",
            "matmul schedules must have exactly two output tile dimensions",
            Some(output),
        ));
        return 0;
    }
    let threads = schedule.tile_sizes()[0].saturating_mul(schedule.tile_sizes()[1]);
    if threads == 0 || threads > config.max_block_threads() {
        diagnostics.push(Diagnostic::error(
            "cuda_resource_limit",
            format!(
                "matmul tile requires {threads} block threads, exceeding the configured limit of {}",
                config.max_block_threads()
            ),
            Some(output),
        ));
        return 0;
    }
    threads
}

fn kernel_inputs(ir: &CompilerIr, nodes: &[NodeId]) -> Vec<NodeId> {
    let kernel_nodes = nodes.iter().copied().collect::<BTreeSet<_>>();
    let mut inputs = BTreeSet::new();
    for node in nodes {
        for operand in node_at(ir, *node).op.operands() {
            if !kernel_nodes.contains(&operand) {
                inputs.insert(operand);
            }
        }
    }
    inputs.into_iter().collect()
}

fn validate_config(config: &CudaConfig, diagnostics: &mut Vec<Diagnostic>) {
    if config.architecture().trim().is_empty()
        || config.architecture().chars().any(char::is_whitespace)
    {
        diagnostics.push(Diagnostic::error(
            "invalid_cuda_config",
            "CUDA target architecture must be one non-empty compiler argument",
            None,
        ));
    }
    if config.optimization_level().trim().is_empty()
        || config.optimization_level().chars().any(char::is_whitespace)
        || !config.optimization_level().starts_with('-')
    {
        diagnostics.push(Diagnostic::error(
            "invalid_cuda_config",
            "CUDA optimization level must be one non-empty compiler flag such as -O3",
            None,
        ));
    }
    if config.max_block_threads() == 0 {
        diagnostics.push(Diagnostic::error(
            "invalid_cuda_config",
            "CUDA block-thread limit must be greater than zero",
            None,
        ));
    }
    if config.max_block_threads() > 1024 {
        diagnostics.push(Diagnostic::error(
            "invalid_cuda_config",
            "CUDA block-thread limit exceeds the architectural maximum of 1024 threads",
            None,
        ));
    }
}

fn validate_static_ir(ir: &CompilerIr, diagnostics: &mut Vec<Diagnostic>) {
    for node in &ir.nodes {
        if node
            .ty
            .shape
            .iter()
            .any(|dim| matches!(dim, Dim::Symbol(_)))
        {
            diagnostics.push(Diagnostic::error(
                "unsupported_cuda_dynamic_shape",
                "CUDA lowering currently requires statically known tensor shapes",
                Some(node.id),
            ));
            continue;
        }

        let shape = static_shape(&node.ty.shape).expect("static dimensions prevalidated");
        let elements = shape
            .iter()
            .try_fold(1usize, |total, extent| total.checked_mul(*extent));
        match elements {
            Some(0) => diagnostics.push(Diagnostic::error(
                "unsupported_cuda_shape",
                "CUDA lowering currently rejects zero-sized tensors because they cannot form a valid launch grid",
                Some(node.id),
            )),
            None => diagnostics.push(Diagnostic::error(
                "unsupported_cuda_shape",
                "tensor element count exceeds the host size type",
                Some(node.id),
            )),
            Some(_) => {}
        }
    }
}

fn static_shape(shape: &[Dim]) -> Option<Vec<usize>> {
    shape.iter().map(Dim::as_const).collect()
}

fn node_at(ir: &CompilerIr, id: NodeId) -> &Node {
    &ir.nodes[id.index()]
}
