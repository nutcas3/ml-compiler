# Agentic Optimization Hooks

This document defines future interfaces for agent-assisted schedule search, kernel synthesis, benchmarking, and verification. These systems are **not implemented in the initial compiler**. The goal is to design stable hooks now so agentic workflows can be added later without compromising compiler correctness.

## Role of Agents

Agents are treated as bounded advisors. They may propose:

- tile sizes
- fusion configurations
- loop orderings
- memory-placement choices
- vectorization widths
- alternative kernel variants
- benchmark hypotheses
- proof artifacts or invariant candidates

Agents must not directly mutate compiler internals or bypass validation.

The compiler remains responsible for:

- legality checking
- numerical correctness policy
- deterministic artifact generation
- rejecting invalid proposals
- final compilation decisions

## Why Design Hooks Early

Without structured interfaces, agentic tuning often becomes ad hoc prompt-driven mutation of source code. That would conflict with the compiler's goals of predictability and verification.

Early hook design ensures that future agents interact with:

- explicit search spaces
- structured candidate representations
- reproducible benchmark protocols
- machine-readable validation results
- auditable artifacts

## Core Interfaces

### Hardware Capability Descriptor

A hardware descriptor captures information needed for schedule generation and benchmarking.

Conceptual fields:

```json
{
  "device_name": "example",
  "compute_capability": "8.0",
  "sm_count": 108,
  "shared_memory_per_block": 49152,
  "shared_memory_per_sm": 164864,
  "registers_per_sm": 65536,
  "warp_size": 32,
  "tensor_core_support": true
}
```

The exact schema should be versioned.

### Schedule Search Space

A search space defines legal parameters an agent may choose.

Examples:

- tile dimensions and permitted ranges
- whether shared memory may be used
- allowable vector widths
- permitted loop orders
- fusion group choices
- reduction strategy choices
- numerical policy constraints

A search space should distinguish:

- fixed constraints
- user constraints
- compiler constraints
- tunable dimensions
- invalid combinations

### Candidate Schedule

A candidate schedule is structured data, not free-form code.

Conceptual fields:

```json
{
  "candidate_id": "candidate-001",
  "region": "region_12",
  "tile": {"m": 64, "n": 64, "k": 32},
  "memory": {"a": "shared", "b": "shared"},
  "vector_width": 4,
  "loop_order": ["m", "n", "k"],
  "epilogue": "fuse_bias_relu"
}
```

The compiler validates the candidate before compilation or benchmarking.

### Kernel Variant Proposal

A future agent may propose a kernel variant in a restricted representation. Direct free-form CUDA generation may be experimented with later, but it should not be the trusted initial path.

A kernel variant proposal should include:

- target operation or region
- schedule parameters
- implementation template or structured IR mutation
- expected resource usage
- claimed invariants
- numerical behavior claims
- provenance identifying the proposing agent/model if applicable

### Benchmark Request and Result

Benchmarks should be reproducible and machine-readable.

A benchmark request should include:

- candidate ID
- artifact ID
- input shapes and dtypes
- input generation policy or seed
- warmup count
- measurement count
- target device
- correctness policy
- timeout and resource limits

A benchmark result should include:

- latency statistics
- throughput if applicable
- correctness outcome
- numerical error metrics where relevant
- compilation outcome
- hardware and driver metadata
- artifact hashes

### Validation Report

Every candidate receives a validation report.

Possible outcomes:

- accepted
- rejected invalid schedule
- rejected illegal transformation
- rejected resource limit
- rejected numerical policy violation
- rejected unsupported lowering
- benchmarked correct
- benchmarked incorrect
- benchmarked inconclusive

The report should be structured enough for an agent to learn from failures without needing hidden compiler state.

## Agentic Hillclimbing Loop

A future hillclimbing loop should operate approximately as follows:

1. Extract a legal schedule-search space for a graph or region.
2. Provide hardware capabilities and user constraints.
3. Ask an agent or search procedure for candidate schedules.
4. Validate candidate schedules.
5. Compile valid candidates.
6. Check correctness using reference outputs.
7. Benchmark correct candidates on controlled hardware.
8. Rank candidates using explicit objective functions.
9. Record all accepted and rejected candidates.
10. Optionally iterate with neighborhood mutations.

The process must remain reproducible when given the same candidates, inputs, hardware state, and measurement policy. Real benchmark timing is inherently noisy, so results should include enough metadata to interpret variance.

## Objective Functions

Optimization objectives must be explicit. Possible objectives include:

- minimize latency
- minimize memory traffic
- maximize throughput
- minimize register pressure
- minimize compilation time
- satisfy a latency budget
- multi-objective tradeoff

The objective should never override correctness or user constraints.

## Agent-Generated Megakernels

Agent-authored megakernels are a possible research direction, but they are high risk because unconstrained generated CUDA can be incorrect, unsafe, or impossible to optimize further.

A safer staged approach is:

1. agents choose schedules for compiler-generated templates
2. agents compose restricted kernel fragments
3. agents propose structured IR mutations
4. agents generate free-form kernel code only inside a sandboxed validation boundary

Free-form generated code must pass compilation, correctness validation, resource checks, and preferably independent invariant checking before benchmarking.

## Formal Verification Interaction

Agents may eventually generate proof artifacts or invariant candidates.

Rules:

- proof artifacts are untrusted input
- independent checkers validate proofs or constraints
- unverified proof text is only explanatory metadata
- verification failures do not produce silent fallback
- proof coverage is recorded in artifacts

Initial practical targets are integer indexing, bounds correctness, tile coverage, and memory-safety invariants rather than complete floating-point equivalence proofs.

## Security and Isolation

If agents or generated artifacts are introduced later:

- generated code compilation should run in a controlled environment
- generated host code should not execute by default
- benchmark inputs should be bounded
- filesystem and network access should be restricted where possible
- compiler artifacts should identify agent provenance
- credentials or secrets must never be exposed to generated code or prompts

These are future implementation requirements, not current code requirements.

## Auditability

Every agent-influenced compilation should be auditable.

Artifacts should record:

- whether an agent was used
- what search space it received
- what candidates it proposed
- which candidates were accepted or rejected
- benchmark measurements
- correctness results
- model or agent identity where applicable
- prompts or conversation references only if privacy and storage policies permit

## Integration with Pass Reports

Pass reports and agent decisions should share vocabulary.

Examples:

- `rejected_resource_limit`
- `rejected_user_forbidden`
- `rejected_numerical_policy`
- `applied_user_required`
- `applied_validated_candidate`

This consistency allows humans and agents to inspect the same decision trail.

## Agent Hook Acceptance Criteria

When eventually implemented, the agent-hook milestone is complete when:

1. Search spaces are serializable and validated.
2. Candidate schedules are structured data rather than free-form mutations.
3. Benchmarks use a reproducible machine-readable protocol.
4. Correctness validation occurs before performance ranking.
5. Invalid candidates produce structured rejection reasons.
6. Agent-influenced artifacts record provenance and decision history.
7. The compiler remains fully usable without agents.
8. Agent-generated free-form code, if ever supported, is sandboxed and independently validated.

## Open Questions

- Should agents tune whole graphs or individual fusion regions first? Initial recommendation: individual regions, then whole-graph composition.
- Should candidate ranking use a cost model, measurements, or both? Initial recommendation: simple cost model first, measurements when runtime infrastructure exists.
- Should agent interaction be online during compilation or offline as a schedule database? Initial recommendation: offline or cache-backed initially so ordinary compilation remains deterministic.
- Should agent-generated proof artifacts be in SMT-LIB, Lean, Coq, or another format? Initial recommendation: defer; start with machine-checkable index invariants.
