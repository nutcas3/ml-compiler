//! A correctness-first machine-learning compiler core.
//!
//! The crate currently provides a small embedded Rust DSL, a deterministic
//! arena-based tensor IR, validation diagnostics, a CPU reference interpreter,
//! deterministic optimization passes, explicit fusion regions, schedule
//! metadata, and correctness-first CUDA C++ source generation. GPU runtime
//! execution and benchmarking are future phases.
//!
//! # Example
//!
//! ```rust
//! use ml_compiler::{interpret, Graph, Value};
//! use std::collections::BTreeMap;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let graph = Graph::new();
//! let x = graph.input::<f32, _>("x", [2]);
//! let y = x.relu();
//! graph.output("y", &y);
//! graph.validate()?;
//!
//! let mut inputs = BTreeMap::new();
//! inputs.insert("x".to_string(), Value::f32(vec![2], vec![-1.0, 2.0])?);
//! let outputs = interpret(&graph, &inputs)?;
//!
//! assert_eq!(outputs.len(), 1);
//! match &outputs[0].1 {
//!     Value::F32(output) => assert_eq!(output.data(), vec![0.0, 2.0]),
//!     _ => panic!("unexpected output type"),
//! }
//! #     Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod backend;
mod compiler;
mod dsl;
mod interp;
mod ir;
mod passes;

pub use backend::cuda::{
    CudaArtifact, CudaConfig, CudaError, CudaKernel, CudaKernelKind, CudaModule, NvccCompilation,
    NvccOptions, NvccOutputKind, compile_cuda_with_nvcc, generate_cuda, lower_cuda,
};
pub use compiler::{Compilation, CompileConfig, CompileError, compile};
pub use dsl::{DtypeOf, Graph, Tensor};
pub use interp::{InterpretError, RuntimeError, TensorData, TensorDataError, Value, interpret};
pub use ir::{
    BinaryOp, BoundaryHandling, CompilerIr, DType, Diagnostic, Dim, Directive, FusionKind,
    FusionRegion, IntoShape, MemorySpace, Node, NodeId, Op, Provenance, ReduceOp, RegionId,
    Schedule, ScheduleId, ScheduleTarget, Severity, Synchronization, TensorType, UnaryOp,
    ValidationError,
};

pub use passes::{
    DecisionOutcome, IrChange, IrDiff, IrLayer, PassContract, PassReport, TransformationDecision,
};
