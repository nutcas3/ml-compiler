use super::classify::classify_kernel;
use super::constraints::{
    validate_memory_placements, validate_parameter_budget, validate_user_tile_support,
};
use super::inputs::kernel_inputs;
use super::resources::{matmul_block_threads, validate_launch_bounds};
use super::util::node_at;
use super::validation::{static_shape, validate_config, validate_static_ir};

use crate::backend::cuda::{CudaConfig, CudaError, CudaKernel, CudaKernelKind, CudaModule};
use crate::compiler::Compilation;
use crate::ir::{CompilerIr, Diagnostic, Schedule};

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
        return Err(CudaError::new(diagnostics).with_provenance(ir));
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
        Err(CudaError::new(diagnostics).with_provenance(ir))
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
    let inputs = kernel_inputs(ir, nodes);
    validate_parameter_budget(inputs.len(), output, &mut diagnostics);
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
        inputs,
        output,
        output_node.ty.dtype,
        output_shape,
        schedule.tile_sizes().to_vec(),
        schedule.boundary_handling(),
        block_threads,
        schedule.shared_memory_estimate_bytes(),
    ))
}
