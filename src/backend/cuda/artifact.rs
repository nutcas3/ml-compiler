use crate::backend::cuda::{
    CudaConfig, CudaError, CudaModule, emit_cuda, emit_manifest, lower_cuda,
};
use crate::compiler::Compilation;

/// Generated deterministic CUDA source and the kernel IR used to produce it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaArtifact {
    module: CudaModule,
    source: String,
    manifest: String,
}

impl CudaArtifact {
    pub(crate) fn new(module: CudaModule, source: String, manifest: String) -> Self {
        Self {
            module,
            source,
            manifest,
        }
    }

    /// Returns CUDA-specific kernel IR in deterministic launch order.
    #[must_use]
    pub fn module(&self) -> &CudaModule {
        &self.module
    }

    /// Returns deterministic CUDA C++ source.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Returns the deterministic machine-readable artifact manifest JSON.
    #[must_use]
    pub fn manifest(&self) -> &str {
        &self.manifest
    }
}

/// Lowers compiled IR and emits deterministic CUDA C++ source.
///
/// Generation does not invoke `nvcc` or require CUDA hardware. Unsupported
/// programs are rejected with structured diagnostics rather than malformed
/// source.
///
/// # Errors
///
/// Returns [`CudaError`] when kernel lowering or source emission fails.
pub fn generate_cuda(
    compilation: &Compilation,
    config: &CudaConfig,
) -> Result<CudaArtifact, CudaError> {
    let module = lower_cuda(compilation, config)?;
    let source = emit_cuda(compilation.ir(), &module, config)?;
    let manifest = emit_manifest(&module, config);
    Ok(CudaArtifact::new(module, source, manifest))
}
