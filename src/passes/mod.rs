mod contract;
pub(crate) mod manager;
mod report;

pub use contract::{IrLayer, PassContract};
pub use report::{DecisionOutcome, PassReport, TransformationDecision};

pub(crate) use manager::PassManager;
