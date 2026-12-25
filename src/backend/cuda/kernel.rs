use crate::ir::{BoundaryHandling, DType, NodeId, ScheduleTarget};
use std::fmt;

/// CUDA kernel template category selected during lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CudaKernelKind {
    /// Pointwise or copy-style kernel using one thread per output element.
    Elementwise,
    /// Deterministic serial reduction within one thread per output element.
    Reduce,
    /// Correctness-first output-tiled matrix multiplication.
    Matmul,
}

impl fmt::Display for CudaKernelKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            CudaKernelKind::Elementwise => "elementwise",
            CudaKernelKind::Reduce => "reduce",
            CudaKernelKind::Matmul => "matmul",
        };
        f.write_str(name)
    }
}

/// CUDA-specific kernel IR lowered from one schedule entry.
///
/// This representation records the buffer dependencies, output, tile metadata,
/// static extents, and launch constraints needed to emit deterministic CUDA
/// C++. It does not contain raw source strings; source emission is a separate
/// deterministic backend step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaKernel {
    name: String,
    kind: CudaKernelKind,
    schedule_target: ScheduleTarget,
    nodes: Vec<NodeId>,
    inputs: Vec<NodeId>,
    output: NodeId,
    output_dtype: DType,
    output_shape: Vec<usize>,
    tile_sizes: Vec<usize>,
    boundary_handling: BoundaryHandling,
    block_threads: usize,
    shared_memory_bytes: usize,
}

impl CudaKernel {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        name: String,
        kind: CudaKernelKind,
        schedule_target: ScheduleTarget,
        nodes: Vec<NodeId>,
        inputs: Vec<NodeId>,
        output: NodeId,
        output_dtype: DType,
        output_shape: Vec<usize>,
        tile_sizes: Vec<usize>,
        boundary_handling: BoundaryHandling,
        block_threads: usize,
        shared_memory_bytes: usize,
    ) -> Self {
        Self {
            name,
            kind,
            schedule_target,
            nodes,
            inputs,
            output,
            output_dtype,
            output_shape,
            tile_sizes,
            boundary_handling,
            block_threads,
            shared_memory_bytes,
        }
    }

    /// Returns the deterministic generated kernel name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the CUDA kernel template category.
    #[must_use]
    pub fn kind(&self) -> CudaKernelKind {
        self.kind
    }

    /// Returns the schedule entry from which this kernel was lowered.
    #[must_use]
    pub fn schedule_target(&self) -> ScheduleTarget {
        self.schedule_target
    }

    /// Returns computation nodes covered by this kernel.
    #[must_use]
    pub fn nodes(&self) -> &[NodeId] {
        &self.nodes
    }

    /// Returns tensor buffers read by this kernel in deterministic parameter order.
    #[must_use]
    pub fn inputs(&self) -> &[NodeId] {
        &self.inputs
    }

    /// Returns the tensor buffer written by this kernel.
    #[must_use]
    pub fn output(&self) -> NodeId {
        self.output
    }

    /// Returns the output scalar dtype.
    #[must_use]
    pub fn output_dtype(&self) -> DType {
        self.output_dtype
    }

    /// Returns the static output shape required by CUDA lowering.
    #[must_use]
    pub fn output_shape(&self) -> &[usize] {
        &self.output_shape
    }

    /// Returns tile sizes preserved from schedule metadata.
    #[must_use]
    pub fn tile_sizes(&self) -> &[usize] {
        &self.tile_sizes
    }

    /// Returns the boundary handling strategy.
    #[must_use]
    pub fn boundary_handling(&self) -> BoundaryHandling {
        self.boundary_handling
    }

    /// Returns the maximum threads required by the generated block shape.
    #[must_use]
    pub fn block_threads(&self) -> usize {
        self.block_threads
    }

    /// Returns static shared-memory bytes required by the kernel.
    #[must_use]
    pub fn shared_memory_bytes(&self) -> usize {
        self.shared_memory_bytes
    }

    /// Returns the static number of output elements.
    #[must_use]
    pub fn output_elements(&self) -> usize {
        self.output_shape.iter().product()
    }
}

/// A deterministic CUDA kernel module lowered from compiler IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaModule {
    kernels: Vec<CudaKernel>,
}

impl CudaModule {
    pub(crate) fn new(kernels: Vec<CudaKernel>) -> Self {
        Self { kernels }
    }

    /// Returns kernels in deterministic launch order.
    #[must_use]
    pub fn kernels(&self) -> &[CudaKernel] {
        &self.kernels
    }
}
