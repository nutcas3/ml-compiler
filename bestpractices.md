# Rust API Best Practices

This document records the Rust API and implementation practices applied to the compiler core. It is project-specific guidance rather than a copy of the general Rust API guidelines.

## Core principles

1. **Correctness before performance**: preserve reference semantics, validate graph structure, and document numerical behavior before optimizing.
2. **Predictability**: use deterministic ordering, explicit validation, stable diagnostics, and conservative semantics.
3. **Encapsulation**: expose small, intentional public APIs while keeping implementation details crate-private.
4. **Inspectability**: keep IR nodes, types, operations, provenance, and diagnostics visible through immutable data types.
5. **No hidden unsafety**: the crate forbids unsafe code with `#![forbid(unsafe_code)]`.

## Crate organization

- Library modules are private implementation details.
- Public APIs are exported selectively from `src/lib.rs`.
- The crate root contains a short overview and a tested example.
- `#![warn(missing_docs)]` is enabled so new public APIs are documented.
- Package metadata includes `description` and `rust-version`.

## Module layout

- Split large modules into folders once they mix multiple responsibilities.
- Use `mod.rs` files as narrow module façades that declare child modules and re-export crate-internal items.
- Keep public API re-exports in `src/lib.rs`; do not expose folder internals directly to users.
- Name files after cohesive responsibilities, such as `diagnostic.rs`, `tensor.rs`, `validation.rs`, or `elementwise.rs`.
- Prefer several focused files over one large file, but avoid one-file-per-function fragmentation.
- As a practical guideline, inspect files that grow beyond roughly 300 lines and split them when multiple independent responsibilities are present.
- Keep helper functions near the code that uses them; extract shared helpers only when multiple modules need them.
- Do not move types or functions solely for cosmetic reasons if doing so weakens encapsulation or creates circular dependencies.

Current compiler-core layout:

```text
src/
  ir/
    mod.rs              # IR facade and re-exports
    id.rs               # NodeId
    dtype.rs            # scalar dtypes
    dim.rs              # dimensions and shape conversion
    tensor_type.rs      # tensor dtype/shape type
    op.rs               # operation enums
    node.rs             # nodes and provenance
    diagnostic.rs       # diagnostics and validation errors
    shape.rs            # shape algebra helpers
    directive.rs        # user optimization directives
    fusion.rs           # explicit fusion regions
    schedule.rs         # schedule metadata
    graph.rs            # compiler IR container
  dsl/
    mod.rs              # DSL facade and re-exports
    dtype.rs            # sealed Rust scalar mapping
    graph.rs            # graph builder and arena ownership
    provenance.rs       # source-location capture
    tensor/
      mod.rs            # tensor handle identity and invariant methods
      ops.rs            # tensor operation builders
    validation/
      mod.rs            # validation dispatcher
      arithmetic.rs     # arithmetic operation validation
      shape.rs          # shape operation validation
  interp/
    mod.rs              # interpreter facade and re-exports
    error.rs            # public error types
    value.rs            # tensor values and constructors
    execute.rs          # graph execution and input checking
    elementwise.rs      # unary and binary kernels
    matmul.rs           # matrix multiplication kernel
    reduce.rs           # reduction kernels
    shape.rs            # broadcast/reshape/transpose execution
    cast.rs             # dtype conversion kernels
    layout.rs           # row-major indexing helpers
  passes/
    mod.rs              # pass-module declarations and shared report types
    manager.rs          # deterministic pass execution and validation
    contract.rs         # pass contracts and IR-layer metadata
    report.rs           # transformation decisions and outcomes
    rewrite.rs          # deterministic graph rewrite helpers
    canonicalization.rs # canonical graph normalization
    algebraic.rs        # conservative algebraic simplification
    dce.rs              # dependency-aware dead-code elimination
    directives.rs       # directive normalization and conflict diagnostics
    fusion/
      mod.rs            # fusion facade
      analysis.rs       # fusion pass orchestration
      required.rs       # user-required fusion groups
      automatic.rs      # automatic region discovery
      legality.rs       # legality and profitability constraints
      chain.rs          # consumer-chain utilities
      decisions.rs      # rejected-edge reporting
    schedule/
      mod.rs            # schedule facade
      analysis.rs       # schedule pass orchestration
      builder.rs        # schedule construction and directive validation
      ordering.rs       # dependency-ordered kernel launches
      heuristics.rs     # default tile and boundary heuristics
  backend/cuda/
    mod.rs              # CUDA backend facade
    config.rs           # target and resource configuration
    error.rs            # structured backend errors
    kernel.rs           # CUDA-specific kernel IR
    lower/
      mod.rs            # lowering facade
      pipeline.rs       # schedule-to-kernel lowering orchestration
      classify.rs       # kernel-template classification
      validation.rs     # configuration and static-shape validation
      resources.rs      # launch and resource validation
      constraints.rs    # user tile and memory constraints
      inputs.rs         # external kernel-input collection
      util.rs           # lowering lookup helpers
    artifact.rs         # source/manifest artifact generation API
    manifest.rs         # deterministic JSON manifest emission
    nvcc.rs             # optional external nvcc compilation
    emit/
      mod.rs            # source emission dispatcher
      shared.rs         # indexing and expression helpers
      elementwise.rs    # elementwise kernel bodies
      reduce.rs         # reduction kernel bodies
      matmul.rs         # matmul and epilogue kernel bodies
```

## Type and invariant design

- `NodeId` is an encapsulated arena index rather than a raw public integer.
- `TensorData<T>` keeps its shape and data private so callers cannot violate the length invariant.
- `Tensor<T>` carries dtype information in the Rust type system while graph validation checks shape and operation compatibility.
- `DtypeOf` is sealed because only compiler-supported scalar types may implement it.
- `Dim` supports static and symbolic dimensions; use `Dim::symbol` for named symbolic dimensions.
- Shape arguments use the `IntoShape` trait and support owned or borrowed arrays and slices.

## Error handling

- Public fallible APIs return structured error types instead of strings or bare diagnostic vectors.
- `Graph::validate` returns `ValidationError` containing ordered `Diagnostic` values.
- `interpret` returns `InterpretError`, distinguishing validation failures from runtime failures.
- `TensorData::new` returns `TensorDataError` with structured shape, expected-length, and actual-length information.
- Error types implement `Display` and `std::error::Error`.
- Error enums implement `source` and useful `From` conversions where appropriate.
- Internal implementation details may use simpler error representations when they are converted into structured public errors at API boundaries.

## Documentation expectations

Public APIs should document:

- what the item represents or does;
- error conditions using `# Errors`;
- panic conditions using `# Panics`;
- numerical semantics where precision, saturation, rounding, NaN, or overflow behavior matters;
- ownership or cloning behavior when cloning does not create a deep copy.

Examples:

- `Tensor::cast` documents Rust `as` conversion semantics.
- `Tensor::add`, `subtract`, `multiply`, `divide`, and `matmul` document cross-graph panics.
- `Graph` documents that cloning shares the same underlying graph arena.

## Common traits and attributes

Use standard Rust traits and attributes where meaningful:

- `Debug` for public data types;
- `Clone` where duplication is semantically valid;
- `PartialEq` and `Eq` where equality is well-defined;
- `Hash` where values can reasonably be used as keys;
- `Default` for types with an obvious empty/default value;
- `Display` for user-facing identifiers, diagnostic types, dtypes, dimensions, and operations;
- `#[must_use]` for values that are incorrect or meaningless to ignore;
- `#[track_caller]` for DSL construction APIs that capture user-source provenance.

Do not implement traits merely because they exist. In particular, ordering or copying should only be implemented when the semantics are natural.

## Determinism and diagnostics

- IR nodes remain in stable insertion order.
- Validation diagnostics remain deterministic.
- Diagnostic codes are stable machine-readable strings.
- Diagnostics carry optional node references for traceability.
- Source provenance is captured with `#[track_caller]` and points to user construction sites.

## Testing expectations

Tests should cover:

- valid end-to-end graph execution;
- invalid graph diagnostics;
- broadcasting, transpose, reshape, reductions, and matrix multiplication;
- symbolic dimension binding;
- missing inputs and runtime errors;
- tensor-data invariant violations;
- stable node ordering;
- source provenance;
- special floating-point behavior such as NaN propagation.

Doctests should exercise the most important public API path.

## Verification checklist

Run before considering compiler changes complete:

```sh
cargo fmt --check
cargo clippy -- -W clippy::pedantic -D warnings
cargo test
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps
cargo run --quiet
```

Pedantic Clippy warnings should normally be fixed rather than suppressed. Use targeted `#[allow]` only when the lint conflicts with intentional semantics, and keep the suppression as narrow as possible.

## Dependency and safety policy

- Do not add dependencies unless the current phase requires them.
- Do not commit secrets or credentials.
- Do not weaken validation, deterministic behavior, or lint checks to silence failures.
- Do not introduce numerically unsafe behavior silently; document or gate it behind explicit user control.

## Cross-phase API work

When extending passes, scheduling, CUDA codegen, runtime execution, or agentic hooks:

- expose explicit configuration objects rather than long parameter lists;
- keep pass ordering and transformation reports deterministic;
- use structured error and report types;
- document directive conflict behavior;
- avoid public APIs that require users to rely on implementation details;
- preserve the ability to inspect intermediate representations without mutating compiler internals accidentally.
