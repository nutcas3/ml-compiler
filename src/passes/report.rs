use crate::ir::{CompilerIr, NodeId};
use crate::passes::diff::diff_ir;
use crate::passes::{IrDiff, PassContract};
use std::fmt;

/// Structured outcome of an attempted compiler transformation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionOutcome {
    /// Applied because a user directive required it.
    AppliedUserRequired,
    /// Applied because it was legal and considered profitable.
    AppliedLegalProfitable,
    /// Applied as semantics-preserving canonicalization.
    AppliedCanonicalization,
    /// Rejected because a user directive forbids it.
    RejectedUserForbidden,
    /// Rejected because it is illegal.
    RejectedIllegal,
    /// Rejected because it is not expected to help.
    RejectedUnprofitable,
    /// Rejected because required information is unavailable.
    RejectedInsufficientInformation,
    /// Rejected because a target resource limit would be exceeded.
    RejectedResourceLimit,
    /// Deferred to a later pass or compilation phase.
    Deferred,
}

impl fmt::Display for DecisionOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            DecisionOutcome::AppliedUserRequired => "applied_user_required",
            DecisionOutcome::AppliedLegalProfitable => "applied_legal_profitable",
            DecisionOutcome::AppliedCanonicalization => "applied_canonicalization",
            DecisionOutcome::RejectedUserForbidden => "rejected_user_forbidden",
            DecisionOutcome::RejectedIllegal => "rejected_illegal",
            DecisionOutcome::RejectedUnprofitable => "rejected_unprofitable",
            DecisionOutcome::RejectedInsufficientInformation => "rejected_insufficient_information",
            DecisionOutcome::RejectedResourceLimit => "rejected_resource_limit",
            DecisionOutcome::Deferred => "deferred",
        };
        f.write_str(name)
    }
}

/// A structured explanation for one transformation decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransformationDecision {
    outcome: DecisionOutcome,
    subject: String,
    reason: String,
    nodes: Vec<NodeId>,
}

impl TransformationDecision {
    // Used by transformation passes introduced after the pass-manager infrastructure.
    #[allow(dead_code)]
    pub(crate) fn new(
        outcome: DecisionOutcome,
        subject: impl Into<String>,
        reason: impl Into<String>,
        nodes: Vec<NodeId>,
    ) -> Self {
        Self {
            outcome,
            subject: subject.into(),
            reason: reason.into(),
            nodes,
        }
    }

    /// Returns the structured decision outcome.
    #[must_use]
    pub fn outcome(&self) -> DecisionOutcome {
        self.outcome
    }

    /// Returns the transformation subject.
    #[must_use]
    pub fn subject(&self) -> &str {
        &self.subject
    }

    /// Returns the human-readable rationale.
    #[must_use]
    pub fn reason(&self) -> &str {
        &self.reason
    }

    /// Returns IR nodes affected by the decision.
    #[must_use]
    pub fn nodes(&self) -> &[NodeId] {
        &self.nodes
    }
}

/// A deterministic report produced by one compiler pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassReport {
    contract: PassContract,
    decisions: Vec<TransformationDecision>,
    nodes_before: usize,
    nodes_after: usize,
    validated: bool,
    snapshot_before: Option<CompilerIr>,
    snapshot_after: Option<CompilerIr>,
    diff: Option<IrDiff>,
}

impl PassReport {
    pub(crate) fn new(contract: PassContract, nodes_before: usize) -> Self {
        Self {
            contract,
            decisions: Vec::new(),
            nodes_before,
            nodes_after: nodes_before,
            validated: false,
            snapshot_before: None,
            snapshot_after: None,
            diff: None,
        }
    }

    // Used by transformation passes introduced after the pass-manager infrastructure.
    #[allow(dead_code)]
    pub(crate) fn push_decision(&mut self, decision: TransformationDecision) {
        self.decisions.push(decision);
    }

    pub(crate) fn finish(
        &mut self,
        nodes_after: usize,
        validated: bool,
        snapshot_before: Option<CompilerIr>,
        snapshot_after: Option<CompilerIr>,
    ) {
        self.nodes_after = nodes_after;
        self.validated = validated;
        self.diff = match (&snapshot_before, &snapshot_after) {
            (Some(before), Some(after)) => Some(diff_ir(before, after)),
            _ => None,
        };
        self.snapshot_before = snapshot_before;
        self.snapshot_after = snapshot_after;
    }

    /// Returns the IR snapshot captured before the pass, when enabled.
    #[must_use]
    pub fn snapshot_before(&self) -> Option<&CompilerIr> {
        self.snapshot_before.as_ref()
    }

    /// Returns the IR snapshot captured after the pass, when enabled.
    #[must_use]
    pub fn snapshot_after(&self) -> Option<&CompilerIr> {
        self.snapshot_after.as_ref()
    }

    /// Returns the deterministic structural diff around the pass, when enabled.
    #[must_use]
    pub fn diff(&self) -> Option<&IrDiff> {
        self.diff.as_ref()
    }

    /// Returns the contract declared by the pass.
    #[must_use]
    pub fn contract(&self) -> PassContract {
        self.contract
    }

    /// Returns transformation decisions in deterministic emission order.
    #[must_use]
    pub fn decisions(&self) -> &[TransformationDecision] {
        &self.decisions
    }

    /// Returns the number of IR nodes before the pass.
    #[must_use]
    pub fn nodes_before(&self) -> usize {
        self.nodes_before
    }

    /// Returns the number of IR nodes after the pass.
    #[must_use]
    pub fn nodes_after(&self) -> usize {
        self.nodes_after
    }

    /// Returns whether validation ran after the pass.
    #[must_use]
    pub fn validated(&self) -> bool {
        self.validated
    }
}
