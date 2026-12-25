use crate::ir::{CompilerIr, Diagnostic, Directive, Op};
use crate::passes::{
    DecisionOutcome, IrLayer, Pass, PassContract, PassReport, TransformationDecision,
};
use std::collections::{BTreeMap, BTreeSet};

/// Validates, resolves, and normalizes explicit user optimization directives.
pub(crate) struct DirectiveResolution;

impl Pass for DirectiveResolution {
    fn contract(&self) -> PassContract {
        PassContract {
            name: "directive-resolution",
            input_layer: IrLayer::HighLevelTensor,
            output_layer: IrLayer::HighLevelTensor,
            dependencies: &["canonicalization", "algebraic-simplification"],
            required_invariants: &["valid canonical high-level tensor IR"],
            guaranteed_invariants: &[
                "duplicate directives are normalized deterministically",
                "contradictory directive sets are diagnosed",
            ],
            modifies_semantics: false,
            modifies_numerics: false,
            observes_user_directives: true,
            required: true,
            report_outcomes: &[DecisionOutcome::AppliedCanonicalization],
        }
    }

    fn run(&self, ir: &mut CompilerIr, report: &mut PassReport) -> Result<(), Vec<Diagnostic>> {
        let fuse_group_sizes = fuse_group_sizes(ir);
        let input_nodes = ir
            .nodes
            .iter()
            .filter(|node| matches!(node.op, Op::Input { .. }))
            .map(|node| node.id)
            .collect::<BTreeSet<_>>();
        let mut diagnostics = Vec::new();

        for (node, directives) in &mut ir.directives {
            validate_directives(*node, directives, &fuse_group_sizes, &mut diagnostics);
            if input_nodes.contains(node) && !directives.is_empty() {
                diagnostics.push(Diagnostic::error(
                    "unsupported_directive_target",
                    "optimization directives on input nodes are not implemented because inputs do not have computation schedules",
                    Some(*node),
                ));
            }

            let original = directives.clone();
            directives.sort();
            directives.dedup();
            if *directives != original {
                report.push_decision(TransformationDecision::new(
                    DecisionOutcome::AppliedCanonicalization,
                    format!("node:{node}"),
                    "sorted and deduplicated equivalent user directives",
                    vec![*node],
                ));
            }
        }

        if diagnostics.is_empty() {
            Ok(())
        } else {
            Err(diagnostics)
        }
    }
}

fn fuse_group_sizes(ir: &CompilerIr) -> BTreeMap<String, usize> {
    let mut groups = BTreeMap::<String, BTreeSet<_>>::new();
    for (node, directives) in &ir.directives {
        for directive in directives {
            if let Directive::FuseGroup(name) = directive {
                groups.entry(name.clone()).or_default().insert(*node);
            }
        }
    }
    groups
        .into_iter()
        .map(|(name, nodes)| (name, nodes.len()))
        .collect()
}

fn validate_directives(
    node: crate::ir::NodeId,
    directives: &[Directive],
    fuse_group_sizes: &BTreeMap<String, usize>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut fuse_groups = BTreeSet::new();
    let mut tiles = BTreeSet::new();
    let mut memory_spaces = BTreeSet::new();
    let mut has_no_fuse = false;

    for directive in directives {
        match directive {
            Directive::NoFuse => has_no_fuse = true,
            Directive::FuseGroup(name) => {
                if name.is_empty() {
                    diagnostics.push(Diagnostic::error(
                        "invalid_fuse_group",
                        "fuse_group directive name must not be empty",
                        Some(node),
                    ));
                }
                fuse_groups.insert(name.as_str());
            }
            Directive::Tile(sizes) => {
                if sizes.is_empty() || sizes.contains(&0) {
                    diagnostics.push(Diagnostic::error(
                        "invalid_tile_directive",
                        format!("tile sizes must be non-empty positive integers, got {sizes:?}"),
                        Some(node),
                    ));
                }
                tiles.insert(sizes.clone());
            }
            Directive::MemorySpace(space) => {
                memory_spaces.insert(*space);
            }
            Directive::Deterministic => {}
        }
    }

    if fuse_groups.len() > 1 {
        diagnostics.push(Diagnostic::error(
            "conflicting_fuse_groups",
            format!(
                "node cannot belong to multiple distinct fusion groups: {}",
                fuse_groups
                    .iter()
                    .map(|name| format!("'{name}'"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Some(node),
        ));
    }

    if has_no_fuse
        && fuse_groups
            .iter()
            .any(|group| fuse_group_sizes.get(*group).copied().unwrap_or(0) > 1)
    {
        diagnostics.push(Diagnostic::error(
            "conflicting_fuse_directives",
            "no_fuse forbids fusion while membership in a multi-node fuse_group requires fusion",
            Some(node),
        ));
    }

    if tiles.len() > 1 {
        diagnostics.push(Diagnostic::error(
            "conflicting_tile_directives",
            format!(
                "node has incompatible tile directives: {}",
                tiles
                    .iter()
                    .map(|sizes| format!("{sizes:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Some(node),
        ));
    }

    if memory_spaces.len() > 1 {
        diagnostics.push(Diagnostic::error(
            "conflicting_memory_spaces",
            format!(
                "node has incompatible memory-space directives: {}",
                memory_spaces
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Some(node),
        ));
    }
}
