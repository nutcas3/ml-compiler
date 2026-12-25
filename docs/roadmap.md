# Implementation Roadmap

This roadmap sequences the compiler from architecture documentation to a small correctness-first implementation and then to CUDA execution, benchmarking, and optional agentic optimization.

**Phase 0: architecture only**, **Phase 1: minimal compiler core**, **Phase 2: deterministic optimization and scheduling**, and an initial **Phase 3: CUDA C++ code generation** implementation are complete. The next planned phase is **Phase 4: runtime execution and benchmarking**.

## Phase 0 — Architecture Only

**Status: complete.**

### Scope

Produce architecture documents covering:

- Rust embedded DSL frontend
- high-level tensor IR
- schedule IR
- GPU kernel IR
- pass manager and user control
- CUDA C++ backend
- numerical correctness and verification
- future agentic hooks
- implementation sequencing

### Deliverables

- `ARCHITECTURE.md`
- `docs/frontend-dsl.md`
- `docs/ir-design.md`
- `docs/passes-and-control.md`
- `docs/cuda-backend.md`
- `docs/verification.md`
- `docs/agentic-hooks.md`
- `docs/roadmap.md`

### Acceptance Criteria

- All confirmed user decisions are captured.
- No Rust implementation code is added.
- No dependencies are added.
- The architecture distinguishes computation from schedule.
- CUDA execution is not assumed to be available locally.
- Every later phase has concrete acceptance criteria.
- Open questions are explicit rather than hidden.

## Phase 1 — Minimal Compiler Core

**Status: initial implementation complete.** The implementation currently supports `f32`, `i32`, and `bool` tensor values; arithmetic and matmul coverage is intentionally narrower than the IR type system. In particular, matmul and floating-point nonlinear operations currently support `f32`, while integer support focuses on elementwise arithmetic and non-mean reductions.

### Goal

Represent and interpret a small dense neural-network-style computation graph in Rust.

### Implement

- arena/index-based high-level tensor IR
- stable node IDs and deterministic ordering
- Rust embedded DSL graph builder
- inputs and outputs
- elementwise operations
- matmul
- reductions
- broadcast, reshape, transpose
- shape and dtype inference
- validation diagnostics
- CPU reference interpreter

### Explicitly Out of Scope

- CUDA codegen
- fusion optimization
- tiling
- GPU scheduling
- agentic optimization
- dynamic control flow

### Acceptance Criteria

1. A small MLP-like graph can be constructed with the DSL.
2. The graph lowers into high-level tensor IR.
3. Shape and dtype inference succeed for valid programs.
4. Invalid graphs produce structured diagnostics.
5. The CPU reference interpreter executes the initial operation set.
6. IR output order is deterministic.
7. Tests cover valid and invalid shape relationships.

## Phase 2 — Deterministic Optimization and Scheduling

**Status: initial implementation complete.** The compiler now has deterministic pass ordering, stable node identity across rewrites, pass contracts with dependency and report-outcome checking, validation hooks, structured reports, optional IR snapshots and deterministic diffs, canonicalization, conservative simplification, dead-code elimination, directive resolution with source-provenance diagnostics, conservative elementwise and simple matmul-epilogue fusion regions, and initial schedule metadata. Fusion remains intentionally conservative, and hardware resource modeling is minimal.

### Goal

Introduce predictable compiler transformations and explicit user control.

### Implement

- pass manager
- pass contracts and validation hooks
- canonicalization
- conservative algebraic simplification
- dead-code elimination
- user directive representation
- directive resolution and conflict diagnostics
- fusion analysis for simple elementwise chains
- explicit fusion regions
- initial schedule IR
- tiling and memory-placement metadata
- structured pass reports

### Acceptance Criteria

1. Passes execute in explicit deterministic order.
2. Validation can run after every pass.
3. `no_fuse` boundaries are respected or compilation fails.
4. Required fusion groups are honored or diagnostics explain failure.
5. Every applied or rejected transformation has a structured reason.
6. Identical input and configuration produce identical IR and reports.
7. Canonicalization is idempotent for supported cases.

## Phase 3 — CUDA C++ Code Generation

**Status: initial implementation complete.** The backend lowers supported schedules into CUDA kernel IR, emits deterministic CUDA C++ for elementwise, reduction, matmul, and simple matmul-epilogue kernels, records machine-readable manifests with graph input/output tensor bindings, validates important launch/resource boundaries, and exposes optional shell-free `nvcc` compilation. Validation includes static non-zero shapes, the conservative rank-32 lowering limit, launch geometry, conservative kernel-parameter budgets, tile control, memory placement, and explicitly allowlisted `-O0` through `-O3` optimization settings; fast math is possible only through the explicit `fast_math` configuration flag. Explicit tiles are honored for matmul output tiling but rejected for elementwise/reduction lowering until implemented. Source snapshot tests do not require CUDA hardware. Real `nvcc` compilation has not been validated on this development machine because `nvcc` is unavailable; invocation, output handling, fast-math propagation, and failure diagnostics are tested with a fake executable. GPU runtime execution remains Phase 4.

### Goal

Generate correctness-first CUDA C++ from validated schedule and kernel IR.

### Implement

- GPU kernel IR lowering
- elementwise kernel generation
- reduction kernel generation
- simple tiled matmul generation
- fused epilogue structure for simple pointwise operations
- boundary predication
- deterministic source formatting
- artifact manifest generation
- optional external `nvcc` compilation

### Acceptance Criteria

Initial implementation status:

1. Generated CUDA source is deterministic.
2. Generated kernels include boundary checks.
3. Unsupported operations produce diagnostics rather than malformed CUDA.
4. Artifact manifests record target architecture, compilation flags, launch geometry, and static graph input/output tensor bindings.
5. Source snapshot tests pass without requiring CUDA hardware.
6. External compilation is implemented for a selected target architecture when `nvcc` is available. Invocation, artifact layout, fast-math propagation, output validation, and failure diagnostics are tested with a fake executable, but real-toolchain compilation remains unvalidated on the current machine because `nvcc` is unavailable.
7. Numerically significant compile flags are explicit and recorded; optimization levels are restricted to `-O0` through `-O3`, and fast math requires the separate `fast_math` opt-in.

## Phase 4 — Runtime Execution and Benchmark Harness

### Goal

Load and execute generated CUDA artifacts on suitable NVIDIA hardware.

### Implement

- CUDA artifact loading through an appropriate driver/runtime interface
- device buffer allocation
- host-device copies
- kernel launch configuration
- correctness comparison against CPU reference outputs
- benchmark timing
- machine-readable benchmark output

### Acceptance Criteria

1. Generated kernels execute on an NVIDIA machine.
2. CUDA outputs match reference outputs under the configured numerical policy.
3. Timing results include hardware and configuration metadata.
4. Benchmark output is machine-readable.
5. Tests are cleanly skipped or gated when CUDA hardware is unavailable.
6. Incorrect candidates are not ranked as valid performance results.

## Phase 5 — Agentic Tuning Prototype

### Goal

Allow bounded automated schedule exploration through structured interfaces.

### Implement

- serializable schedule-search spaces
- candidate schedule representation
- candidate validation
- benchmark request/response schemas
- neighborhood mutation or simple hillclimbing
- correctness gates before ranking
- candidate provenance and decision history

### Acceptance Criteria

1. Agents or search procedures cannot bypass compiler validation.
2. Candidate schedules are represented as structured data.
3. Correctness validation occurs before performance ranking.
4. Invalid candidates produce machine-readable rejection reasons.
5. Compilation remains deterministic when agent input and configuration are fixed.
6. The compiler works without any agent integration.

## Phase 6 — Verification Hardening

### Goal

Strengthen confidence in transformations and generated kernels.

### Implement

- expanded property-based tests
- randomized valid graph generation
- metamorphic tests for tiling and fusion
- affine index-expression validation
- optional SMT-style bounds checking
- explicit proof-obligation generation for supported cases

### Acceptance Criteria

1. Index invariants are machine-checkable for supported affine cases.
2. Property-based tests cover fusion, tiling, and scheduling behavior.
3. Numerically unsafe rewrites are impossible without explicit opt-in.
4. User directives are tested as correctness constraints.
5. Verification failures produce actionable diagnostics.

## Possible Later Extensions

These are intentionally not part of the near-term roadmap:

- PyTorch FX or JAX import
- MLIR dialect lowering
- direct PTX generation
- tensor-core codegen
- dynamic control flow
- sparse tensor support
- quantization-aware compilation
- distributed or multi-GPU execution
- CPU backend
- AMD or Metal backends
- proof-producing compilation in a proof assistant
- free-form agent-generated megakernels

Each extension should be evaluated against the compiler's core principles: predictability, explicit control, correctness, transparency, and bounded automation.

## Dependency Policy

Dependencies should be introduced only when a phase requires them.

Expected categories:

- serialization/deserialization for artifacts
- deterministic ordered maps if needed
- property-based testing
- CUDA runtime or driver bindings in later runtime phases

No dependency is justified by the architecture-only phase.

## Verification Environment Policy

The project must remain developable on machines without NVIDIA hardware.

Test tiers:

1. portable IR and frontend tests
2. CPU reference tests
3. deterministic CUDA source snapshot tests
4. optional `nvcc` compile-only tests
5. optional NVIDIA execution tests
6. controlled benchmark tests on target hardware

## Milestone Exit Rule

A phase is complete only when its acceptance criteria are met and its limitations are documented. Do not begin broad performance optimization before correctness and transparency infrastructure exists.
