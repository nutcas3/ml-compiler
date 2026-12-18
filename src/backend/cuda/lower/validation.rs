use crate::backend::cuda::CudaConfig;
use crate::ir::{CompilerIr, Diagnostic, Dim};

pub(super) fn validate_config(config: &CudaConfig, diagnostics: &mut Vec<Diagnostic>) {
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

pub(super) fn validate_static_ir(ir: &CompilerIr, diagnostics: &mut Vec<Diagnostic>) {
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

pub(super) fn static_shape(shape: &[Dim]) -> Option<Vec<usize>> {
    shape.iter().map(Dim::as_const).collect()
}
