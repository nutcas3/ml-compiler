# ML Compiler

A correctness-first machine-learning compiler core written in Rust.

The project is building toward a predictable, user-controllable GPU compiler. It currently provides a Rust embedded DSL, deterministic tensor IR, validation diagnostics, a CPU reference interpreter, optimization passes, explicit fusion regions, and initial scheduling metadata. CUDA C++ code generation is the next major phase and is not implemented yet.

## Design Principles

1. **Correctness before performance** — the CPU reference interpreter defines the semantic baseline.
2. **Deterministic compilation** — identical input and configuration produce identical IR, reports, and metadata.
3. **Explicit user control** — optimization directives are constraints, not opaque profitability hints.
4. **Explainable decisions** — passes report applied and rejected transformations with structured reasons.
5. **Separation of semantics and schedule** — tensor meaning is independent from tiling, fusion, and memory placement.
6. **Conservative numerical behavior** — floating-point rewrites must not silently change program semantics.

## Current Capabilities

### Frontend and tensor IR

- Rust embedded DSL graph builder
- Typed tensor handles for `f32`, `i32`, and `bool`
- Static and symbolic dimensions
- Arena-based high-level tensor IR with stable node IDs
- Inputs, outputs, unary and binary elementwise operations
- Matrix multiplication for rank-2 `f32` tensors
- Reductions, broadcast, reshape, transpose, and casts
- Shape/dtype validation with structured diagnostics and source provenance
- CPU reference interpreter

### Optimization and control

- Deterministic pass manager
- Pass contracts and post-pass validation
- Canonicalization
- Conservative algebraic simplification
- Dead-code elimination
- Structured pass reports
- User directive resolution and conflict diagnostics
- Conservative fusion analysis for linear elementwise chains
- Explicit fusion-region metadata
- Initial schedule metadata:
  - tile sizes
  - loop ordering
  - parallel axes
  - memory placement
  - synchronization requirements
  - boundary handling
  - conservative resource estimates

The initial optimization pipeline is:

```text
canonicalization
  -> algebraic simplification
  -> directive resolution
  -> dead-code elimination
  -> fusion analysis
  -> schedule analysis
```

## User Directives

Optimization directives can be attached directly to tensor operations:

```rust
use ml_compiler::{Graph, MemorySpace};

let graph = Graph::new();
let x = graph.input::<f32, _>("x", [8]);

let a = x.relu().fuse_group("epilogue");
let b = a.exp().fuse_group("epilogue").tile(&[4]);
let c = b.tanh().memory_space(MemorySpace::Register);
graph.output("y", &c);
```

Supported directives:

| Directive | Meaning |
| --- | --- |
| `no_fuse()` | forbid fusion across the operation boundary |
| `fuse_group(name)` | require compatible operations in the group to fuse |
| `tile(sizes)` | require exact tile sizes for the scheduled output dimensions |
| `memory_space(space)` | require a specific memory placement |
| `deterministic()` | require deterministic treatment for the operation |

Contradictory or impossible directives produce compilation diagnostics instead of being silently ignored.

## Example

```rust
use ml_compiler::{compile, CompileConfig, Graph, Value};
use std::collections::BTreeMap;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let graph = Graph::new();

    let x = graph.input::<f32, _>("x", [2, 3]);
    let w = graph.input::<f32, _>("w", [3, 2]);
    let bias = graph.input::<f32, _>("bias", [2]);

    let y = x.matmul(&w).add(&bias).relu();
    graph.output("y", &y);

    let compilation = compile(&graph, &CompileConfig::new())?;

    let mut inputs = BTreeMap::new();
    inputs.insert(
        "x".to_string(),
        Value::f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?,
    );
    inputs.insert(
        "w".to_string(),
        Value::f32(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?,
    );
    inputs.insert(
        "bias".to_string(),
        Value::f32(vec![2], vec![0.5, -0.5])?,
    );

    let outputs = compilation.interpret(&inputs)?;
    println!("{outputs:?}");

    Ok(())
}
```

Run the included demo:

```sh
cargo run --quiet
```

Expected output:

```text
y: shape [2, 2], data [22.5, 27.5, 49.5, 63.5]
```

## Requirements

- Rust 1.88 or newer
- No external crate dependencies are currently required
- No NVIDIA GPU or CUDA installation is required for the current compiler core

## Verification

Before considering compiler changes complete, run:

```sh
cargo fmt --check
cargo clippy -- -W clippy::pedantic -D warnings
cargo test
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps
cargo run --quiet
```

## Repository Layout

```text
src/
  compiler.rs       compilation entry point and configuration
  dsl/              Rust embedded DSL and frontend validation
  interp/           CPU reference interpreter
  ir/               tensor IR, directives, fusion regions, schedules
  passes/           deterministic compiler passes
  main.rs           small end-to-end demo

tests/              integration tests
docs/               architecture and phase-specific design documents
ARCHITECTURE.md     overall compiler architecture
bestpractices.md    project Rust API and implementation practices
AGENTS.md           project verification and maintenance notes
```

## Current Limitations

- CUDA code generation and GPU execution are not implemented yet.
- Fusion is limited to conservative linear elementwise chains.
- Schedule metadata is not yet lowered into executable kernels.
- Matmul currently supports rank-2 `f32` tensors.
- Nonlinear unary operations currently support `f32`.
- Dynamic control flow, custom kernels, serialization, agentic tuning, and formal proof generation are future work.
- Hardware resource modeling is minimal and conservative.

## Roadmap

Implementation status and future phases are tracked in [docs/roadmap.md](docs/roadmap.md).

Completed initial phases:

1. Architecture documentation
2. Minimal compiler core
3. Deterministic optimization and scheduling metadata

Next major phase: **CUDA C++ code generation**.

## Documentation

- [Overall architecture](ARCHITECTURE.md)
- [Frontend DSL design](docs/frontend-dsl.md)
- [IR design](docs/ir-design.md)
- [Passes and optimization control](docs/passes-and-control.md)
- [CUDA backend design](docs/cuda-backend.md)
- [Verification policy](docs/verification.md)
- [Agentic hook design](docs/agentic-hooks.md)
- [Implementation roadmap](docs/roadmap.md)
- [Rust best practices](bestpractices.md)
