# IR Design

The compiler uses a multi-level intermediate representation. The central design rule is that **computation semantics and execution schedule are separate**.

This document defines the intended IR architecture. The high-level tensor IR, fusion/schedule metadata, and initial CUDA-specific kernel IR are implemented; richer GPU kernel IR invariants and serialization remain design work.

## IR Layers

```text
High-Level Tensor IR
  what the program computes

Schedule IR
  how computation is tiled, fused, ordered, and parallelized

GPU Kernel IR
  how scheduled computation maps to CUDA blocks, threads, memory, and synchronization
```

The layers may share common infrastructure such as arenas, identifiers, attributes, provenance, and serialization, but they should not collapse into one undifferentiated graph.

## Shared Infrastructure

### Stable Identifiers

All IR nodes are referenced by stable identifiers rather than direct references.

Conceptual identifiers:

- `NodeId`
- `TypeId`
- `SymbolId`
- `DirectiveId`
- `PassId`
- `ArtifactId`

Stable identifiers allow transformations to be tracked across pass boundaries and make reports, diffs, and provenance useful.

### Arena Storage

The preferred representation is an arena or index-based table.

Possible implementation approaches:

- plain `Vec` arenas with integer indices
- generational arenas for safer stale-reference detection
- `slotmap`-style key types
- typed side tables indexed by node identity

Initial recommendation: use plain `Vec` arenas with newtype IDs, then move to generational arenas if stale-ID bugs become a practical problem.

Advantages of arena storage:

- avoids ownership and borrow-checker friction in graph rewrites
- supports stable ordering
- permits cheap cloning of node references
- makes serialization straightforward
- enables side-table metadata without embedding every field in node structures

### Side Tables

Not every fact belongs inside the core node enum. Side tables can store:

- inferred types
- shapes
- provenance
- user directives
- pass decisions
- layout constraints
- memory-placement constraints
- cost-model observations
- external-kernel metadata

This design keeps the core IR compact while allowing passes to attach rich information.

### Deterministic Ordering

The IR must have deterministic iteration order.

Requirements:

- node insertion order is stable
- serialized maps use sorted or insertion-ordered keys
- pass output does not depend on hash iteration order
- node identifiers are stable within a compilation but need not be stable across different compilations unless serialized as part of an artifact contract

## High-Level Tensor IR

High-level tensor IR is an SSA-style dataflow graph. Values are produced once and consumed by operations. There is no in-place mutation at this level.

### Tensor Types

A tensor type consists of:

- dtype
- rank
- shape
- optional layout
- optional symbolic constraints

Candidate dtypes:

- `f16`
- `bf16`
- `f32`
- `f64`
- `i32`
- `i64`
- `u32`
- `bool`

The implemented compiler currently supports only `f32`, `i32`, and `bool`. Other dtypes require explicit interpreter, validation, and backend semantics before they are added.

### Dimension Representation

Dimensions may be:

- static constants
- named symbolic dimensions
- affine expressions over symbols

Initial recommendation:

```text
Dim = constant integer | named symbol
```

The implementation currently supports exactly the recommended subset: constant integers and named symbols. Affine expressions should be added when needed for reshape, slicing, or dynamic-shape verification.

### Core Operations

Long-term operation families:

#### Inputs and Outputs

- `input(name, type)`
- `output(name, value)`

#### Elementwise Unary

- `neg`
- `exp`
- `log`
- `sqrt`
- `tanh`
- `sigmoid`
- `relu`

#### Elementwise Binary

- `add`
- `sub`
- `mul`
- `div`
- `pow`

#### Shape Operations

- `broadcast_to`
- `reshape`
- `transpose`
- `permute`
- `squeeze`
- `unsqueeze`

#### Linear Algebra

- `matmul`

#### Reductions

- `sum`
- `mean`
- `max`
- `min`

#### Type Operations

- `cast`

Reductions and matmul need explicit semantics around accumulation dtype. Accumulation precision must not be accidental. The current implementation uses the input dtype as the fixed accumulation dtype for supported reductions and `f32` accumulation for rank-2 `f32` matmul; configurable accumulation is future work.

Not every operation family above is implemented. The current frontend/IR subset omits `pow`, `squeeze`, `unsqueeze`, `f16`/`bf16` operations, dynamic control flow, and external operations.

### Attributes

Operations can carry attributes. Examples:

- reduction axes
- transpose permutation
- reshape target shape
- broadcast target shape
- accumulation dtype
- activation-specific parameters
- numerical-semantics flags

Attributes should be strongly typed rather than loosely represented as strings.

### Provenance

Each node should carry optional provenance:

- source file
- line and column
- user-assigned tensor or operation name
- transformation history

Implemented nodes carry optional source provenance. Transformation-history accumulation and combined provenance for fused regions remain design work; current fusion regions preserve member node IDs so users can trace contributing operations.

## Legality Invariants

High-level IR validation should check:

- every operand reference exists
- operand dtype rules are satisfied
- shapes are compatible
- reduction axes are unique and in range
- transpose/permutation axes are valid
- reshape element counts are compatible when statically known
- graph outputs exist
- no operation depends on itself
- directives reference valid operations or groups

Validation errors must be deterministic and reported in stable order.

## Schedule IR

Schedule IR describes execution strategy without changing mathematical semantics.

It is derived from high-level tensor IR through analysis, user directives, and optimization passes. The implemented schedule subset covers schedule targets, node membership, tile sizes, loop ordering, parallel-axis metadata, memory placement, synchronization requirements, boundary handling, deterministic flags, and conservative resource estimates.

### Schedule Entities

Conceptual entities:

- loop nests
- iteration domains
- tile sizes
- fusion groups
- memory placement decisions
- vectorization decisions
- parallelization dimensions
- execution ordering constraints

### Fusion Representation

Fusion should be represented as an explicit region or group, not inferred only by inspecting generated code.

A fusion region records:

- member operations
- fusion boundary
- producer/consumer relationships
- shared-memory or register-resident intermediates
- whether fusion is user-required, compiler-selected, or prohibited
- legality constraints
- profitability evidence when available

### Tiling Representation

Tile decisions should record:

- loop dimension being tiled
- tile size
- whether size is static or symbolic
- remainder/epilogue strategy
- interaction with parallelization dimensions

### Layout Representation

Layout describes logical-to-physical indexing.

Initial layouts can be simple row-major or column-major striding. More advanced layouts can be added later, but layout must be explicit before high-performance shared-memory codegen.

### Memory Placement

Memory spaces include:

- global memory
- shared memory
- registers
- constant memory
- local memory

The first implementation likely uses global memory for inputs/outputs and registers for scalar temporaries. Shared-memory use should require explicit schedule decisions because occupancy and synchronization costs are significant.

## GPU Kernel IR

GPU kernel IR is the CUDA-facing execution representation.

It is best treated as a distinct conceptual IR, even if implemented using related data structures.

### Kernel Entities

The complete conceptual GPU kernel IR records:

- kernel name
- grid dimensions
- block dimensions
- thread-index expressions
- loop nests
- memory declarations
- shared-memory allocations
- synchronization points
- bounds checks and predication
- register temporaries
- kernel parameters
- epilogue operations
- launch bounds or occupancy hints

### Mapping from Schedule IR

Schedule IR answers questions such as:

- which operations are fused
- which loops are tiled
- which tensors are placed in shared memory

GPU kernel IR answers questions such as:

- which CUDA thread computes which element
- when `__syncthreads()` is required
- how boundary conditions are guarded
- how the kernel signature is emitted

This separation makes it possible to inspect scheduling decisions before becoming entangled in CUDA syntax.

The implemented CUDA-specific kernel representation is narrower than the complete conceptual list: it records kernel name and kind, schedule target, member nodes, external inputs, output tensor and dtype, static output shape, tile sizes, boundary handling, required block threads, and shared-memory bytes. Grid dimensions are derived deterministically for the manifest rather than stored as independent mutable state. Synchronization and shared-memory allocation details remain future work because shared-memory lowering is not implemented.

## External Operation Representation

External or custom kernels must not be invisible black boxes.

An external operation should have metadata describing:

- inputs and outputs
- dtype and shape constraints
- memory effects
- whether it may write outside its outputs
- whether it can be duplicated
- whether it is deterministic
- whether it has a reference implementation
- whether fusion before or after it is legal
- numerical tolerance or bitwise-equivalence expectations

Until such metadata exists, external operations are optimization barriers.

## Transformation Model

Transformations fall into three categories.

### Semantics-Preserving

Examples:

- removing unused operations
- canonicalizing equivalent transpose sequences
- eliminating no-op reshapes
- reordering independent pure operations

These must not change numerical results.

### Semantics-Equivalent Within Explicit Tolerance

Examples:

- rearranging reduction order within a documented tolerance
- using different accumulation order in parallel reduction

These require explicit numerical policy.

### Numerically Approximate or Unsafe

Examples:

- fast reciprocal approximations
- reduced-precision accumulation
- fast-math transformations
- reassociation without a bounded numerical policy

These must require explicit opt-in and be clearly reported.

## Serialization Formats

The compiler should eventually support two forms of IR output.

### Human-Readable Text

Optimized for inspection and debugging. It does not need to be a stable round-trip format initially.

### Machine-Readable JSON

Used for pass diffs, tooling, artifacts, and future agentic interfaces. JSON output should be deterministic.

A serialized node should include or reference:

- stable node ID
- operation kind
- operand IDs
- attributes
- inferred type
- directives
- provenance
- pass annotations where relevant

## Design Decisions

1. Use arena/index-based storage rather than direct graph references.
2. Use side tables for extensible metadata.
3. Treat computation and schedule as separate IR layers.
4. Treat GPU kernel IR as a distinct conceptual layer.
5. Use explicit fusion regions instead of implicit fusion state.
6. Require accumulation dtype to be explicit where it affects numerics.
7. Treat external operations as opaque barriers unless semantic metadata is provided.
8. Prefer deterministic output even when this requires extra ordering work.

## IR Acceptance Criteria

Initial implementation status:

1. High-level tensor IR represents the implemented operation subset.
2. Nodes have stable IDs and deterministic ordering.
3. Shape and dtype metadata can be inferred and validated.
4. Source provenance is attached and survives the current graph transformations through preserved node metadata.
5. Schedule metadata represents fusion targets, tiling, memory placement, synchronization requirements, boundary handling, and resource estimates.
6. CUDA-specific kernel IR represents the implemented launch/resource information needed by current templates.
7. CUDA artifact manifests are deterministic machine-readable JSON.
8. Validation detects malformed operand references and invalid shape relations.

Not yet complete against the broader design: full IR serialization, artifact serialization of pass snapshots, transformation-history provenance, independent grid/block IR entities, shared-memory allocation details, synchronization-point modeling, external operations, richer dtypes, and affine symbolic dimensions.

## Open Questions

- Should affine dimension expressions be part of the first IR version? Initial recommendation: no, unless dynamic reshape requires them.
- Should layout be part of tensor type or schedule metadata? Initial recommendation: optional high-level annotation plus concrete schedule-level layout.
- Should fusion groups be graph regions or pass-side metadata? Initial recommendation: explicit regions by the time scheduling begins.
- Should GPU kernel IR reuse the same node arena as schedule IR? Initial recommendation: shared infrastructure, distinct node types.
