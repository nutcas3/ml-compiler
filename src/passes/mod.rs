pub(crate) mod algebraic;
pub(crate) mod canonicalization;
mod contract;
pub(crate) mod dce;
mod diff;
pub(crate) mod directives;
pub(crate) mod fusion;
pub(crate) mod manager;
mod report;
pub(crate) mod rewrite;
pub(crate) mod schedule;
mod validate;

pub use contract::{IrLayer, PassContract};
pub use diff::{IrChange, IrDiff};
pub use report::{DecisionOutcome, PassReport, TransformationDecision};

pub(crate) use manager::{Pass, PassManager};
pub(crate) use validate::validate_compiler_ir;
