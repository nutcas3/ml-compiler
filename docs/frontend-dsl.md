# Rust Embedded DSL Frontend

The frontend is a Rust-native embedded DSL for constructing machine-learning computation graphs. It is intentionally small: its job is to construct high-level tensor IR with types, shapes, provenance, and user directives. It is not intended to clone PyTorch or JAX.

This document defines the intended design. The initial builder API, typed tensor handles, validation, provenance, and user directives are implemented; broader operations and external-kernel metadata remain design work.

## Design Goals

1. Rust code should feel natural to compiler users.
2. Invalid graphs should be rejected as early as possible.
3. Dtype mismatches should be compile-time errors where practical.
4. Shape errors should produce compiler diagnostics with useful provenance.
5. User optimization directives should be first-class metadata.
6. The DSL should remain simple enough to test without Python, PyTorch, or GPU dependencies.

## Primary API Style

The preferred style is a **builder-method API with limited operator overloading**.

Builder methods are primary because they are explicit, easy to document, and can carry optional parameters. Operator overloading may be added only for operations whose behavior is obvious, such as addition, subtraction, multiplication, and negation.

Illustrative example:

```rust
let mut graph = Graph::new();

let batch = graph.dim("batch");
let hidden = graph.dim("hidden");

let x = graph.input::<f32>("x", [batch, hidden]);
let w = graph.input::<f32>("w", [hidden, hidden]);

let y = x
    .matmul(w)
    .relu()
    .fuse_group("mlp_epilogue")
    .output("y");
```

This example is descriptive, not final implementation code.

## Core User-Facing Concepts

### Graph Builder

A graph builder owns or borrows the IR arena while a model is being constructed. It is responsible for:

- creating symbols for dynamic dimensions
- declaring inputs and outputs
- interning operation attributes
- attaching provenance
- tracking user directives
- validating operation construction

The frontend should avoid exposing raw node storage to normal users.

### Typed Tensor Handles

Tensor handles are lightweight identifiers parameterized by dtype:

```rust
Tensor<f32>
Tensor<f16>
Tensor<i32>
```

A tensor handle does not own data. It represents a node identity plus dtype information. Internally, the compiler still stores dtype dynamically in IR so that passes can operate uniformly.

This hybrid design gives users compile-time dtype checking while keeping the compiler's internal representation flexible.

### Dimensions and Shapes

Dimensions can be:

- static constants
- named symbolic values
- initially, a small set of affine expressions over symbols

Examples:

```rust
let batch = graph.dim("batch");
let hidden = graph.dim("hidden");
let sequence = graph.dim("sequence");
```

The first implementation may restrict shapes to static dimensions plus named symbolic dimensions. Arithmetic dimension expressions can be deferred until needed.

Shapes should be rank-explicit arrays or vectors. Rank-polymorphic programming is not an initial goal.

## Operation Construction

Each operation method should perform construction-time validation where possible:

- elementwise operations require broadcast-compatible shapes
- matmul requires rank-compatible operands and matching contraction dimensions
- reductions require valid reduction axes
- reshape requires compatible element counts when statically known
- transpose/permutation requires unique axes covering the rank

Validation failures should not panic in normal use. They should be accumulated or returned as structured diagnostics.

## Explicit User Directives

Directives are attached to tensor handles or operation groups. They lower into structured IR metadata.

Candidate API forms:

```rust
let z = x.matmul(w).tile([64, 64, 32]);
let epilogue = z.relu().fuse_group("mlp_epilogue");
let independent = norm.no_fuse();
```

Candidate directives:

| Directive | Meaning |
| --- | --- |
| `fuse_group(name)` | operations in this group should be considered or required to fuse, depending on mode |
| `no_fuse()` | operation boundary must not be fused across |
| `tile(...)` | request or require tile sizes for supported loop dimensions |
| `parallelize(...)` | constrain parallel loop mapping |
| `memory_space(...)` | constrain tensor or temporary placement |
| `layout(...)` | constrain physical tensor layout |
| `vector_width(...)` | constrain vector width |
| `deterministic()` | forbid nondeterministic scheduling or numerically unstable rewrites |

### Directive Modes

Directives need a consistent strength model:

- **Hint:** compiler may ignore it, but must report that it did so.
- **Constraint:** compiler must obey it or fail compilation.
- **Forbidden:** compiler must not perform the transformation.

The initial design should prefer constraints for user-authored performance decisions. Hints can be added later, but a system dominated by hints risks recreating the unpredictability this compiler is intended to avoid.

## Error and Diagnostic Model

Frontend diagnostics should include:

- operation kind
- offending tensor names or node identities
- expected and actual dtype/shape information
- source provenance where available
- conflicting directives when relevant

Example diagnostic shape:

```text
error: matmul contraction dimension mismatch
  left operand:  x, shape [batch, hidden]
  right operand: w, shape [hidden2, hidden]
  expected left dim 1 == right dim 0
```

Rust source provenance can be captured using `#[track_caller]` in the eventual implementation. The architecture does not require exact editor integration, but diagnostics should be useful enough to locate the originating DSL expression.

## Graph Boundary

A graph is not complete until outputs are declared. Explicit outputs make codegen and artifact generation deterministic.

Example:

```rust
let loss = prediction.subtract(target).square().mean_all();
graph.output("loss", loss);
```

Multiple outputs should be supported, but the initial backend may require that all outputs share a compatible kernel-partitioning strategy.

## Control Flow

Dynamic control flow is out of scope for the first implementation. In particular, the initial DSL does not support:

- data-dependent `if`
- data-dependent loops
- recursive graph construction
- mutation of existing tensor values

Static metaprogramming is already available because the DSL is embedded in Rust. Users can use ordinary Rust loops and conditionals to construct static graph structure.

## Custom Operations and External Kernels

Custom operations are a major architectural concern because opaque calls can block fusion and optimization. The DSL should eventually support external kernels with explicit semantic metadata:

- input/output arity
- dtype and shape relationships
- memory effects
- whether the operation is elementwise, reduction-like, or opaque
- whether it is safe to reorder, fuse, or duplicate
- numerical equivalence contract

Until this metadata system exists, external operations should be treated as hard optimization boundaries.

## API Style Tradeoffs

### Builder Methods

Advantages:

- explicit operation names
- straightforward validation
- easy documentation and discoverability
- easy attachment of optional parameters and directives

Disadvantages:

- more verbose than mathematical notation

### Operator Overloading

Advantages:

- concise arithmetic expressions
- natural for elementwise arithmetic

Disadvantages:

- can hide broadcasting or type promotion semantics
- difficult to attach operation-specific options
- risk of surprising behavior for matrix multiplication versus elementwise multiplication

Decision: use builder methods as the canonical API. Add operator overloads only for elementwise arithmetic after semantics are stable.

### Macros

Advantages:

- can provide concise declarative graph syntax
- useful for tests

Disadvantages:

- worse diagnostics
- more complexity
- less idiomatic for incremental construction

Decision: no macro frontend in the initial implementation.

## Type Promotion

Implicit type promotion is out of scope initially. Mixed-dtype arithmetic should require explicit casts.

Rationale:

- hidden promotion can change memory usage and performance
- implicit conversion complicates numerical correctness
- explicit casts are easier to optimize and explain

A later version may define controlled promotion rules, but they must be deterministic and documented.

## Frontend Acceptance Criteria

When implemented, the frontend milestone is complete when:

1. A small MLP-like graph can be constructed using the Rust DSL.
2. Inputs and outputs have explicit names, dtypes, and shapes.
3. Shape and dtype validation produce structured diagnostics.
4. Tensor handles expose directive attachment methods.
5. Graph construction preserves stable node ordering.
6. Source provenance is captured for user-facing diagnostics.
7. The frontend lowers directly into high-level tensor IR without CUDA-specific details.

## Open Questions

- Should shapes be type-level Rust values for stronger compile-time checking, or runtime values for ergonomics? Initial recommendation: runtime shapes with compile-time dtype tracking.
- Should directives apply to individual operations only, or also to subgraphs? Initial recommendation: operations plus named groups.
- Should output ordering be explicit or infer from insertion order? Initial recommendation: explicit ordered output registration.
- Should symbolic dimension constraints such as `batch > 0` or `hidden % 32 == 0` be representable? Initial recommendation: yes, but after basic symbolic dimensions work.
