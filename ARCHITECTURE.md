# ML Compiler Architecture

This document defines the architecture for a predictable, user-controllable machine-learning compiler written in Rust. The first backend target is CUDA C++. The design favors explicit control, deterministic compilation, transparent optimization decisions, and verifiable correctness over opaque heuristic-driven performance.

This document is the overall architecture reference. The initial compiler core, deterministic passes, fusion metadata, schedule metadata, CUDA kernel lowering, deterministic CUDA source generation, artifact manifests, and optional external `nvcc` compilation are implemented. GPU runtime execution remains future work.

## Goals

1. **Predictable performance:** compilation decisions must be deterministic and explainable.
2. **Explicit user control:** users can constrain fusion, tiling, layout, memory placement, and numerical behavior from source code.
3. **Separation of computation and schedule:** high-level tensor semantics remain independent from GPU execution strategy.
4. **CUDA C++ as the first backend:** generate readable CUDA source before attempting more complex direct PTX or MLIR lowering.
5. **Correctness before performance:** a CPU reference semantics defines the meaning of programs before optimizations are introduced.
6. **Agent-ready interfaces:** future agents can propose schedules and kernel variants through validated structured interfaces, but agents are not trusted compiler internals.
7. **Numerical transparency:** precision-changing transformations are explicit, opt-in, and visible in compiler output.

## Non-Goals for the Initial Implementation

The first implementation should not attempt to provide:

- A complete PyTorch or JAX frontend.
- A complete CUDA replacement for mature libraries such as cuBLAS or cuDNN.
- Automatic tensor-core codegen.
- A general agentic optimizer.
- A formal proof engine.
- Multi-GPU or distributed execution.
- CPU, AMD, Metal, or portable GPU backends.

These may become future extensions, but the initial architecture should remain narrow enough to implement and validate.

## End-to-End Pipeline

```text
Rust embedded DSL
  -> high-level tensor graph IR
  -> validation, shape inference, canonicalization
  -> explicit user directives / annotations
  -> optimization passes
  -> schedule IR
  -> GPU kernel IR
  -> CUDA C++ source generation
  -> external nvcc compilation artifacts
  -> optional runtime loading, execution, benchmarking
```

The current implementation covers CPU-interpreted high-level IR through deterministic CUDA C++ source generation. Runtime execution and benchmarking are later milestones defined in [the roadmap](docs/roadmap.md).

## Conceptual Components

### Frontend: Rust Embedded DSL

The frontend is a Rust-native embedded DSL for constructing computation graphs. It should use builder-style tensor operations with limited operator overloading where the semantics are obvious.

Illustrative example only:

```rust
let x = graph.input::<f32, _>("x", [batch, hidden]);
let w = graph.input::<f32, _>("w", [hidden, hidden]);
let y = x.matmul(&w).relu();
```

The frontend is responsible for constructing IR nodes, attaching source provenance, and carrying explicit user directives into the compiler. Detailed API choices are documented in [Frontend DSL](docs/frontend-dsl.md).

### High-Level Tensor IR

The tensor IR represents *what* is computed, not *how* it is executed. It is an SSA-style operation graph with arena-allocated nodes, stable node identities, dtype and shape metadata, and provenance side tables.

It supports a deliberately small initial operation set:

- inputs and outputs
- elementwise unary and binary operations
- broadcast and reshape
- transpose and permutation
- matrix multiplication
- reductions
- common activation functions

Details are in [IR Design](docs/ir-design.md).

### Schedule IR

The schedule IR represents *how* computation is mapped onto hardware. It contains loop nests, tiling, fusion groups, memory placement, parallelization dimensions, and vectorization decisions.

This separation prevents CUDA-specific decisions from contaminating high-level semantics. It also gives users a stable place to control performance without rewriting the model.

### GPU Kernel IR

The GPU kernel IR is a CUDA-specific constrained lowering form of the schedule IR. It records grid/block/thread mapping, shared-memory allocation, synchronization, predication, register temporaries, and epilogue structure.

The initial design treats GPU kernel IR as a distinct conceptual layer even if it is implemented using the same underlying arena infrastructure as schedule IR.

### Optimization and Pass Control

Optimization passes must be deterministic, validated, and explainable. User directives are constraints, not advisory hints. If directives conflict, compilation must emit a diagnostic rather than silently choosing one interpretation.

The pass manager should record:

- which passes ran
- in what order they ran
- which transformations were applied
- which transformations were rejected
- why each decision occurred
- which IR nodes were affected

Details are in [Passes and Control](docs/passes-and-control.md).

### CUDA C++ Backend

The first backend emits CUDA C++ source. It does not initially emit PTX directly.

The backend starts with correctness-first templates:

- elementwise kernel chains
- reduction kernels
- basic tiled matmul
- fused epilogues

Generated CUDA should be deterministic and inspectable. Compilation through `nvcc` is optional and hardware-dependent. Details are in [CUDA Backend](docs/cuda-backend.md).

### Verification

The CPU reference interpreter is the semantic source of truth for high-level IR. CUDA behavior is compared against that reference when suitable NVIDIA hardware is available. Precision-changing rewrites require explicit opt-in.

Details are in [Verification](docs/verification.md).

### Agentic Hooks

Agentic optimization is a later extension. The architecture defines structured search-space, benchmark, candidate, and validation interfaces now so that agents can be added later without redesigning the compiler.

Agents should propose structured schedules or kernel variants. They must not directly mutate compiler internals. Details are in [Agentic Hooks](docs/agentic-hooks.md).

## Repository Shape

The architecture is crate-oriented, but the first implementation may begin as a single crate with internal modules. The logical boundaries are:

```text
ml-compiler/
  frontend/       Rust embedded DSL construction API
  ir/             tensor, schedule, and kernel IR definitions
  passes/         validation, canonicalization, optimization, scheduling
  backend/cuda/   CUDA C++ emission
  runtime/        later CUDA loading/execution/benchmarking
  verify/         reference interpreter and correctness utilities
  artifacts/      generated compiler output descriptions
```

These are logical modules, not necessarily separate crates on day one. Splitting into multiple crates should happen only when compile time, dependency boundaries, or reuse justify it.

## Determinism Requirements

Compiler output must be reproducible for identical input, compiler version, target configuration, and compilation options.

Implementation consequences:

- Use stable node ordering.
- Avoid nondeterministic iteration over hash-based maps in output paths.
- Preserve insertion order or use sorted keys for serialized output.
- Record target GPU architecture and compilation flags in artifact manifests.
- Avoid time-dependent names in generated kernels except where explicitly recorded in metadata.
- Validate IR after passes rather than only at the end.

## Transparency Requirements

The compiler should be inspectable at every stage.

Required outputs in later implementation phases:

- human-readable IR dumps
- machine-readable JSON IR snapshots
- pass-by-pass reports
- CUDA source with IR provenance comments
- artifact manifest connecting input graph, IR, pass decisions, source, binary artifacts, and benchmark results

A user should be able to answer: **why did this operation fuse or not fuse?**

## User Control Model

Planned source-level directives include:

- `fuse_group(name)`
- `no_fuse()`
- `tile(...)`
- `parallelize(...)`
- `memory_space(shared | global | register)`
- `layout(...)`
- `vector_width(...)`
- `deterministic()`

Directive rules:

1. User directives override heuristics.
2. Illegal directives are rejected with diagnostics.
3. Contradictory directives are errors unless an explicit precedence rule applies.
4. Directives survive lowering as structured metadata rather than unstructured comments.
5. Passes must record when they follow or reject a directive.

## Numerical Correctness Policy

Default compilation is numerically conservative.

The following transformations require explicit opt-in:

- floating-point reassociation
- contraction of operations into fused multiply-add where this changes rounding behavior
- fast-math-style approximations
- reduced-precision accumulation
- reciprocal or division approximations
- reordering reductions in ways that change results

The compiler must distinguish:

- bit-preserving transformations
- tolerance-bound transformations
- numerically unsafe transformations
- explicitly approximate transformations

## Initial Operation Set

The first implementation should support only operations necessary for small dense neural-network graphs:

- tensor input/output
- add, subtract, multiply, divide
- negate, exp, tanh, relu, sigmoid
- matmul
- sum and mean reductions
- broadcast
- reshape
- transpose

Convolution, attention-specific operators, sparse operators, quantized operations, and dynamic control flow are out of scope initially.

## Hardware Target

The initial backend targets NVIDIA GPUs through CUDA C++.

However, this architecture must support development on machines without CUDA hardware. Local verification should include CPU reference execution, deterministic IR tests, generated-source snapshot tests, and optional compile-only validation when `nvcc` is installed.

## Key Design Principles

1. **Predictability beats cleverness.** A stable explainable decision is better than an occasionally better fragile heuristic.
2. **User intent is authoritative.** Directives must not be silently ignored.
3. **Computation and schedule remain separate.** High-level semantics must not depend on CUDA mapping details.
4. **Every transformation needs evidence.** Legality, cost, and rationale should be recorded.
5. **Correctness precedes performance.** Generated kernels are validated against reference semantics.
6. **Agents are bounded advisors.** Agents may search and propose, but validation remains authoritative.
7. **No hidden numerics changes.** Precision-changing optimizations are explicit.
8. **Small cores beat large vague frameworks.** The first compiler should compile a small set of graphs extremely well before broadening scope.

## Document Map

- [Frontend DSL](docs/frontend-dsl.md)
- [IR Design](docs/ir-design.md)
- [Passes and Control](docs/passes-and-control.md)
- [CUDA Backend](docs/cuda-backend.md)
- [Verification](docs/verification.md)
- [Agentic Hooks](docs/agentic-hooks.md)
- [Roadmap](docs/roadmap.md)
