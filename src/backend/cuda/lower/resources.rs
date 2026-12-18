use crate::backend::cuda::{CudaConfig, CudaKernelKind};
use crate::ir::{Diagnostic, NodeId, Schedule};

pub(super) fn validate_launch_bounds(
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

pub(super) fn matmul_block_threads(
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
