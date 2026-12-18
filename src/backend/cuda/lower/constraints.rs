use super::util::node_at;
use crate::backend::cuda::CudaKernelKind;
use crate::ir::{CompilerIr, Diagnostic, Directive, MemorySpace, NodeId, Schedule};

pub(super) fn validate_parameter_budget(
    input_count: usize,
    output: NodeId,
    diagnostics: &mut Vec<Diagnostic>,
) {
    const CONSERVATIVE_PARAMETER_LIMIT_BYTES: usize = 4 * 1024;
    const DEVICE_POINTER_BYTES: usize = 8;

    let parameter_count = input_count.saturating_add(1);
    let parameter_bytes = parameter_count.saturating_mul(DEVICE_POINTER_BYTES);
    if parameter_bytes > CONSERVATIVE_PARAMETER_LIMIT_BYTES {
        diagnostics.push(Diagnostic::error(
            "cuda_resource_limit",
            format!(
                "kernel requires {parameter_bytes} bytes for {parameter_count} pointer parameters, exceeding the conservative CUDA limit of {CONSERVATIVE_PARAMETER_LIMIT_BYTES} bytes"
            ),
            Some(output),
        ));
    }
}

pub(super) fn validate_user_tile_support(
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

pub(super) fn validate_memory_placements(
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
