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
            if schedule.tile_sizes().len() != 2
                || output_shape.len() != 2
                || schedule.tile_sizes().contains(&0)
            {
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
    if schedule.tile_sizes().contains(&0) {
        diagnostics.push(Diagnostic::error(
            "invalid_cuda_schedule",
            "matmul tile dimensions must be greater than zero",
            Some(output),
        ));
        return 0;
    }
    let threads = schedule.tile_sizes()[0].saturating_mul(schedule.tile_sizes()[1]);
    if threads > config.max_block_threads() {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cuda::CudaConfig;
    use crate::ir::{
        BoundaryHandling, MemorySpace, NodeId, ScheduleId, ScheduleTarget, Synchronization,
    };
    use std::collections::BTreeMap;

    fn schedule_with_tiles(tile_sizes: Vec<usize>) -> Schedule {
        Schedule::new(
            ScheduleId::new(0),
            ScheduleTarget::Node(NodeId::new(1)),
            vec![NodeId::new(1)],
            tile_sizes,
            vec![0, 1],
            Vec::new(),
            BTreeMap::<NodeId, MemorySpace>::new(),
            Synchronization::None,
            0,
            0,
            BoundaryHandling::Predicated,
            false,
        )
    }

    #[test]
    fn zero_matmul_tiles_are_invalid_schedule_diagnostics_not_panics() {
        let schedule = schedule_with_tiles(vec![0, 16]);
        let output = NodeId::new(1);
        let mut diagnostics = Vec::new();
        let threads = matmul_block_threads(&schedule, &CudaConfig::new(), output, &mut diagnostics);
        assert_eq!(threads, 0);
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code == "invalid_cuda_schedule")
        );

        validate_launch_bounds(
            CudaKernelKind::Matmul,
            &[32, 32],
            &schedule,
            0,
            output,
            &mut diagnostics,
        );
    }
}
