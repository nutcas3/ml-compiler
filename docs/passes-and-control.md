# Passes, Optimization Control, and Diagnostics

This document defines the compiler's pass architecture and user-control model. The central goal is to make optimization decisions deterministic, inspectable, and overrideable.

This document is architectural, but its initial pass-manager, directive, fusion-analysis, scheduling-metadata, and CUDA-lowering portions are now implemented. Timing metrics, advanced hardware resource modeling, reduction epilogue fusion, and broadcast-aware tree fusion remain design work.

## Problem Statement

Many ML compilers rely on heuristics whose behavior is difficult to predict. Small source-level changes can alter fusion decisions, layouts, or kernel partitioning in ways users cannot explain or control. This compiler should instead provide:

- deterministic pass execution
- explicit optimization constraints
- legality checks separate from profitability checks
- structured explanations for decisions
- reproducible IR snapshots and reports

## Pass Manager Requirements

The implemented pass manager provides:

1. deterministic pass ordering
2. explicit pass contracts
3. explicit pass dependencies checked by the pass manager
4. optional validation after every pass
5. structured transformation reports
6. stable diagnostics ordering
7. deterministic node-count and validation metadata in reports
8. optional before/after IR snapshots and deterministic structural diffs

The broader design also requires pass-specific configuration and timing metrics. Those observability features are not implemented yet.

The pass manager should not silently catch and ignore pass failures. A pass failure is a compiler error unless the pass contract explicitly says otherwise.

## Compilation Pipeline

The implemented high-level pass pipeline is:

```text
canonicalization
  -> algebraic simplification
  -> directive resolution
  -> dead-code elimination
  -> fusion analysis
  -> schedule analysis
```

Frontend validation runs before this pipeline. CUDA kernel lowering, kernel validation, and CUDA source generation run after it through the backend API rather than as passes in the current `PassManager`. Fusion legality is evaluated inside fusion analysis, while tiling and memory metadata are constructed inside schedule analysis.

A future backend pipeline may split fusion legality, tiling, memory planning, schedule validation, kernel lowering, and kernel validation into separate passes if that improves inspectability. Ordering must remain explicit and stable.

## Pass Contract

Every pass should define:

- name
- input IR layer
- output IR layer
- invariants required before execution
- invariants guaranteed after execution
- whether it can modify semantics
- whether it can modify numerics
- whether it observes user directives
- whether it is required or optional
- what transformation-decision outcomes it can emit

The implemented pass manager rejects report outcomes not declared in the emitting pass's contract.

Passes should distinguish between:

- **legality:** whether a transformation is allowed
- **profitability:** whether a transformation is expected to help
- **authority:** whether a user directive requires or forbids the transformation

A pass must not use profitability as an excuse to violate a user constraint.

## Transformation Decision Model

Each attempted transformation should produce one of these outcomes:

- `applied_user_required`
- `applied_legal_profitable`
- `applied_canonicalization`
- `rejected_user_forbidden`
- `rejected_illegal`
- `rejected_unprofitable`
- `rejected_insufficient_information`
- `rejected_resource_limit`
- `deferred`

Reports should include affected node or region IDs and a short human-readable rationale.

Example conceptual report entries:

```json
{
  "pass": "fusion-analysis",
  "decision": "rejected_user_forbidden",
  "subject": "region:matmul_relu",
  "reason": "operation relu carries a no_fuse constraint"
}
```

```json
{
  "pass": "memory-planning",
  "decision": "rejected_resource_limit",
  "subject": "tile:block_m64_n64_k32",
  "reason": "shared memory requirement exceeds target limit"
}
```

## User Directive Authority

Directives require consistent precedence.

Proposed precedence, highest to lowest:

1. correctness and semantic legality
2. explicit user constraints
3. deterministic compilation requirements
4. target hardware resource limits
5. compiler profitability heuristics
6. default canonicalization convenience

Correctness remains above user constraints: a user cannot legally request a transformation that is impossible or memory-unsafe. The compiler should reject the request with a diagnostic rather than reinterpret it.

## Directive Conflict Resolution

Contradictory directives must be diagnosed.

Examples:

- one directive requires fusion while another forbids fusion across the same boundary
- tile sizes exceed shared memory while memory placement requires shared memory
- vector width is incompatible with alignment or dtype
- deterministic execution is required but a requested reduction algorithm is nondeterministic
- two layout constraints require incompatible physical layouts

The compiler may provide a clear precedence rule for genuinely orthogonal directives, but it must not silently choose between contradictory constraints.

## Canonicalization

Canonicalization makes later passes simpler by placing IR into a normal form.

Implemented examples:

- eliminate no-op broadcasts, reshapes, and transposes when legal
- normalize reduction axes

Longer-term examples include flattening nested equivalent reshapes, canonicalizing transpose/permutation chains, and sorting commutative operands only when safe and deterministic.

Canonicalization must be conservative around floating-point arithmetic. Reordering operands in floating-point expressions can alter results and should not be treated as automatically bit-preserving.

## Algebraic Simplification

Algebraic simplification rewrites obvious mathematical identities.

The implemented simplification is deliberately narrow: removal of redundant casts when source and target types are identical.

Potentially safe future examples include `x + 0 -> x` and `x * 1 -> x` for integer arithmetic.

Floating-point identities require care because NaN, signed zero, infinity, and rounding can affect correctness. The numerical policy in [Verification](verification.md) governs which rewrites are permitted by default.

## Fusion Analysis

Fusion analysis identifies operations that can legally share a kernel without materializing intermediate results in global memory.

Implemented fusion categories:

- conservative linear elementwise producer-consumer chains with exact shape compatibility
- simple matmul epilogue fusion for pointwise chains, including broadcast-compatible external epilogue operands

Designed but not implemented categories:

- reduction epilogue fusion
- broadcast-aware tree fusion
- multi-consumer fusion with controlled duplication

Initial non-goals:

- fusion through arbitrary custom kernels
- complex reduction-to-reduction fusion
- algebraic reassociation solely to enable fusion
- layout-changing fusion without explicit layout analysis

### Fusion Legality Inputs

Fusion legality should consider:

- data dependencies
- shape and broadcast compatibility
- memory effects
- reduction structure
- user directives
- numerical policy
- layout compatibility
- resource limits
- determinism requirements

A memory-placement directive participates in legality rather than being treated as a profitability hint. In particular, fusing across a producer would make that producer an intermediate register-resident value. A producer explicitly requiring non-register memory therefore blocks automatic fusion and makes user-required fusion contradictory unless the compiler can implement the requested placement.

### Fusion Profitability Inputs

Profitability may consider:

- memory traffic reduction
- kernel launch overhead
- occupancy implications
- register pressure
- shared-memory pressure
- arithmetic intensity
- measured benchmark evidence when available

Initial profitability can be conservative and rule-based. Measurement-driven tuning is a later milestone.

## Scheduling and Memory Planning

Scheduling transforms fused regions into loop nests and hardware mappings.

The scheduler must record:

- tile sizes
- loop ordering
- parallel axes
- memory placement
- synchronization needs
- register or shared-memory estimates
- boundary handling strategy

The scheduler should not silently change user-specified tiling. If a tile is impossible, compilation should produce an error or a clearly visible rejection.

## Diagnostics

Diagnostics should be structured, stable, and user-centered. Implemented frontend, pass, and CUDA-lowering diagnostics carry a severity, stable code, message, optional node ID, and source provenance when the affected node has provenance. Shape, dtype, directive, and remediation information is included in diagnostic messages where applicable; separate structured remediation objects remain future work.

A diagnostic should include:

- severity
- stable diagnostic code where practical
- message
- affected nodes or regions
- source provenance if available
- relevant shapes, dtypes, or directives
- suggested remediation where possible

Example classes:

- frontend shape errors
- invalid operation attributes
- contradictory directives
- illegal fusion requests
- unsupported operation lowering
- target resource violations
- backend emission failures

## IR Snapshots and Diffs

The compiler can optionally capture IR before and after each pass through `CompileConfig::with_ir_snapshots(true)`. Captured snapshots live in the corresponding `PassReport`, and each report also exposes a deterministic structural diff when capture is enabled. Capture is disabled by default because snapshots can use significant memory for large graphs.

Use cases:

- debugging compiler behavior
- regression tests
- explaining performance changes
- future agentic analysis

A diff identifies:

- added nodes
- removed nodes
- modified node attributes
- added, removed, or retargeted outputs
- changed fusion regions
- changed schedule decisions
- directive interactions

Snapshot capture is in-memory only. Artifact serialization of snapshots and compact patch-style diffs remains future work.

## Determinism Rules

Pass implementation rules:

- iterate nodes in stable order
- avoid unordered hash iteration in output-affecting logic
- make tie-breaking explicit
- store target configuration explicitly
- do not depend on wall-clock time for transformation decisions
- do not depend on process-global mutable state

Benchmark-informed decisions may depend on measured performance in later phases, but such measurements must be recorded and must not be required for deterministic source-only compilation.

## Pass Acceptance Criteria

Initial implementation status:

1. Passes run in explicit deterministic order.
2. Every pass declares input/output layers and invariants.
3. Validation can run after every pass.
4. Transformation decisions produce structured reports.
5. User constraints override compiler profitability decisions.
6. Contradictory directives produce diagnostics.
7. Optional IR snapshots and structural diffs can be emitted for debugging.
8. Identical input and configuration produce identical pass reports and output IR.

Not yet complete against the broader design: pass timing metrics, pass-specific configuration, artifact serialization for snapshots, richer hardware resource modeling, reduction epilogue fusion, and broadcast-aware tree fusion.

## Resolved Initial Choices

- Pass reports live in a separate report object with stable node references rather than inline IR side tables.
- Canonicalization and algebraic simplification are separate passes with explicit ordering.
- Fusion analysis constructs explicit regions and post-pass validation checks their structure.
- Resource-limit failures are hard errors when user constraints cannot be satisfied. Conservative fallback remains allowed only when no user constraint requires the impossible choice and the fallback is deterministic and reported.

## Open Questions

- Should pass timing be recorded in deterministic transformation reports, or in a separate explicitly nondeterministic observability side channel?
- Which hardware resource limits should be target-independent schedule constraints versus backend-specific lowering constraints?
