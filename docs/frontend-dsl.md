# Rust Embedded DSL Frontend

The frontend is a Rust-native embedded DSL for constructing machine-learning computation graphs. It is intentionally small: its job is to construct high-level tensor IR with types, shapes, provenance, and user directives. It is not intended to clone PyTorch or JAX.

The initial builder API, typed tensor handles, static and symbolic shapes, validation, provenance, CPU-interpretable operations, and user directives are implemented. Operator overloading, richer symbolic shape algebra, external-kernel metadata, dynamic control flow, and broader operator coverage remain design work.

## Design Goals

1. Rust code should feel natural to compiler users.
2. Invalid graphs should be rejected deterministically before compilation or interpretation.
3. Dtype mismatches should be compile-time errors where practical.
4. Shape errors should produce compiler diagnostics with useful provenance.
5. User optimization directives should be first-class metadata.
6. The DSL should remain simple enough to test without Python, PyTorch, or GPU dependencies.

## Implemented API Style

The canonical API is a **builder-method API**. Operator overloading is not currently implemented; it may be added later only for operations whose semantics are obvious, such as elementwise addition, subtraction, multiplication, and negation.

Representative implemented example:

```rust
use ml_compiler::Graph;

let graph = Graph::new();
let batch = Graph::dim("batch");
let hidden = Graph::dim("hidden");

let x = graph.input::<f32, _>("x", [batch, hidden]);
let w = graph.input::<f32, _>("w", [hidden, hidden]);

let y = x.matmul(&w).relu().fuse_group("mlp_epilogue");
graph.output("y", &y);
```

`Graph` uses interior mutability, so graph construction methods take `&self`. Cloning a `Graph` or `Tensor` handle does not deep-copy the underlying arena.

## Core User-Facing Concepts

### Graph Builder

`Graph` owns the high-level IR arena while a model is being constructed. It is responsible for:

- declaring inputs and outputs
- assigning stable node IDs in insertion order
- attaching source provenance
- tracking user directives
- producing immutable node/output/directive snapshots for validation and compilation

Normal users do not mutate raw node storage.

`Graph::dim` creates a named symbolic dimension. It is an associated function rather than a method because symbols are values independent of any one graph arena.

### Typed Tensor Handles

Implemented tensor handles include:

```rust
Tensor<f32>
Tensor<i32>
Tensor<bool>
```

A tensor handle does not own data. It represents a node identity plus dtype information. Internally, the compiler still stores dtype dynamically in IR so passes can operate uniformly.

This hybrid design gives users compile-time dtype checking for operation methods while keeping the compiler's internal representation flexible. `f16`, `bf16`, and additional scalar types require explicit compiler support before they can implement the sealed dtype mapping.

### Dimensions and Shapes

Implemented dimensions are:

- static constants
- named symbolic values

Example:

```rust
let batch = Graph::dim("batch");
let hidden = Graph::dim("hidden");
let x = graph.input::<f32, _>("x", [batch, hidden]);
```

Arithmetic dimension expressions are not implemented. They can be added later if reshape, slicing, or dynamic-shape verification requires them.

Shape arguments use the `IntoShape` conversion trait and support common owned or borrowed array/slice forms. Rank-polymorphic programming is not an initial goal.

## Operation Construction and Validation

Operation methods construct IR nodes and infer best-effort output types. They do not reject every invalid relationship immediately because some relationships depend on graph-wide validation and symbolic dimensions. Instead, `Graph::validate`, `compile`, and interpretation validate the complete graph deterministically before use.

Validation covers:

- elementwise broadcast compatibility
- dtype compatibility
- matmul rank and contraction dimensions
- reduction axis validity and dtype restrictions
- reshape element-count compatibility when statically known
- transpose permutation validity
- broadcast target compatibility
- output references and duplicate output names
- malformed or contradictory user directives during compilation

Validation failures are structured diagnostics, not ordinary control-flow panics. Cross-graph tensor operation misuse remains a programmer error and panics with `#[track_caller]` provenance support.

## Implemented Operations

The implemented frontend includes:

- inputs and outputs
- elementwise add, subtract, multiply, and divide
- `f32` unary negate, exp, log, sqrt, tanh, sigmoid, and ReLU
- rank-2 `f32` matmul
- sum, mean, max, and min reductions over explicit axes, plus mean over all axes
- broadcast-to
- reshape
- transpose/permutation
- casts among `f32`, `i32`, and `bool`

Operation coverage remains intentionally narrower than the long-term IR design.

## Explicit User Directives

Implemented directive methods are chainable and return a handle to the same IR node:

```rust
use ml_compiler::MemorySpace;

let z = x.matmul(&w).tile(&[16, 16]);
let epilogue = z.relu().fuse_group("mlp_epilogue");
let independent = normalized.no_fuse();
let temporary = epilogue.memory_space(MemorySpace::Register);
```

Implemented directives:

| Directive | Meaning |
| --- | --- |
| `fuse_group(name)` | require compatible operations in the group to fuse or produce a diagnostic |
| `no_fuse()` | forbid fusion across the operation boundary |
| `tile(sizes)` | require exact tile sizes for the scheduled output dimensions |
| `memory_space(space)` | require a specific memory placement |
| `deterministic()` | record a deterministic treatment requirement for the operation |

Future directive candidates include `parallelize`, `layout`, and `vector_width`. They are not implemented and must not be silently ignored if added to user-facing APIs later.

### Directive Strength Model

Implemented user directives are constraints, not profitability hints:

- legal constraints are obeyed and recorded
- illegal or contradictory constraints produce diagnostics
- directives attached to input nodes are rejected because inputs do not own computation schedules
- numerically or semantically impossible requests are rejected rather than reinterpreted

A separate hint strength may be added later, but a system dominated by ignorable hints would recreate the unpredictability this compiler is intended to avoid.

## Error and Diagnostic Model

Frontend diagnostics include:

- stable machine-readable diagnostic codes
- operation-specific messages
- optional node identities
- deterministic ordering
- source provenance captured through `#[track_caller]` where applicable

Example conceptual diagnostic:

```text
error invalid_matmul_shape at %3: matmul contraction dimensions differ
```

Exact formatting can evolve, but codes and structured data are the stable machine-readable interface.

## Graph Boundary

A graph is not complete for compilation until outputs are declared. Explicit outputs make codegen and artifact generation deterministic.

```rust
let loss = prediction.subtract(&target).mean_all();
graph.output("loss", &loss);
```

Multiple outputs are supported in registration order. If an intermediate value is both a graph output and a producer inside a potential fusion chain, the compiler materializes that value at the fusion boundary rather than hiding it inside a fused kernel.

## Control Flow

Dynamic control flow is out of scope. In particular, the DSL does not support:

- data-dependent `if`
- data-dependent loops
- recursive graph construction
- mutation of existing tensor values

Static metaprogramming is already available because the DSL is embedded in Rust. Users can use ordinary Rust loops and conditionals to construct static graph structure.

## Custom Operations and External Kernels

Custom operations are not currently implemented. They remain a major architectural concern because opaque calls can block fusion and optimization. A future external-operation mechanism must include explicit semantic metadata:

- input/output arity
- dtype and shape relationships
- memory effects
- whether the operation is elementwise, reduction-like, or opaque
- whether it is safe to reorder, fuse, or duplicate
- numerical equivalence contract

Until this metadata system exists, external operations must be treated as hard optimization boundaries.

## API Style Tradeoffs

### Builder Methods

Advantages:

- explicit operation names
- straightforward validation
- easy documentation and discoverability
- easy attachment of optional parameters and directives

Disadvantages:

- more verbose than mathematical notation

Decision: builder methods are the canonical implemented API.

### Operator Overloading

Advantages:

- concise arithmetic expressions
- natural for elementwise arithmetic

Disadvantages:

- can hide broadcasting or type promotion semantics
- difficult to attach operation-specific options
- risk of confusing matrix multiplication with elementwise multiplication

Decision: operator overloads may be added only after elementwise semantics are stable.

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

Implicit type promotion is out of scope. Mixed-dtype arithmetic requires explicit casts.

Rationale:

- hidden promotion can change memory usage and performance
- implicit conversion complicates numerical correctness
- explicit casts are easier to optimize and explain

A later version may define controlled promotion rules, but they must be deterministic and documented.

## Frontend Acceptance Criteria

Initial implementation status:

1. A small MLP-like graph can be constructed using the Rust DSL.
2. Inputs and outputs have explicit names, dtypes, and shapes.
3. Shape and dtype validation produce structured diagnostics.
4. Tensor handles expose directive attachment methods.
5. Graph construction preserves stable node ordering.
6. Source provenance is captured for user-facing diagnostics.
7. The frontend lowers directly into high-level tensor IR without CUDA-specific details.

These criteria are satisfied for the implemented subset. Broader dtype coverage, external operations, affine symbolic dimensions, operator overloading, and dynamic control flow are extensions rather than missing pieces of the initial milestone.

## Open Questions

- Should shapes become type-level Rust values for stronger compile-time checking, or remain runtime values for ergonomics? Current decision: runtime shapes with compile-time dtype tracking.
- Should future directives apply to individual operations only, or also to subgraphs? Current direction: operations plus named groups.
- Should symbolic dimension constraints such as `batch > 0` or `hidden % 32 == 0` be representable? Initial recommendation: yes, but only after basic symbolic dimensions are connected to backend specialization or runtime shape checking.
- Should implicit output ordering ever be inferred? Current decision: no; output registration is explicit and ordered.
