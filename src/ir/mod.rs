mod diagnostic;
mod dim;
mod directive;
mod dtype;
mod fusion;
mod graph;
mod id;
mod node;
mod op;
mod schedule;
mod shape;
mod tensor_type;

pub(crate) use diagnostic::attach_provenance;
pub use diagnostic::{Diagnostic, Severity, ValidationError};
pub use dim::{Dim, IntoShape};
pub use directive::{Directive, MemorySpace};
pub use dtype::DType;
pub use fusion::{FusionKind, FusionRegion, RegionId};
pub use graph::CompilerIr;
pub use id::NodeId;
pub use node::{Node, Provenance};
pub use op::{BinaryOp, Op, ReduceOp, UnaryOp};
pub use schedule::{BoundaryHandling, Schedule, ScheduleId, ScheduleTarget, Synchronization};
pub use tensor_type::TensorType;

pub(crate) use shape::{broadcast_shapes, format_shape, reduce_shape, static_num_elements};
