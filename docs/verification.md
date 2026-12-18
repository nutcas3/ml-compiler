# Verification and Numerical Correctness

This document defines how the compiler should establish correctness before and during optimization work. The key principle is that correctness infrastructure comes before performance infrastructure.

This document is architectural, but its initial CPU reference interpreter, deterministic compilation tests, structured diagnostics, CUDA source snapshots, and optional external-compile tests are implemented. GPU execution comparison, property-based graph generation, metamorphic testing, SMT-style index validation, and formal proof generation remain future work.

## Correctness Philosophy

The compiler must distinguish between:

1. **bit-preserving transformations**
2. **semantically equivalent transformations with controlled ordering differences**
3. **tolerance-bound numerical transformations**
4. **explicitly approximate transformations**
5. **incorrect or unsupported transformations**

Floating-point optimization is not automatically correct merely because it is common in ML compilers. The user must be able to understand when numerical behavior changed and why.

## Semantic Source of Truth

The CPU reference interpreter is the initial semantic source of truth for high-level tensor IR.

The implemented interpreter:

- executes high-level IR directly
- uses deterministic iteration order
- uses fixed sequential accumulation order
- produces outputs suitable for comparison with future backend results

Configurable accumulation dtypes, independent test-input generation utilities, and alternative reference implementations remain future work.

The interpreter does not need to be fast. It needs to be simple, inspectable, and trustworthy.

## Default Numerical Policy

Default compilation is conservative.

The following are forbidden unless explicitly enabled:

- floating-point reassociation
- changing accumulation precision
- fast reciprocal or division approximations
- fast-math compiler flags
- reordering reductions without a numerical policy
- replacing exact operations with approximations
- implicit contraction that changes rounding semantics when preventable

The compiler should not pretend that all floating-point behavior is bitwise stable across every backend. Instead, it should make numerical expectations explicit. In the CUDA backend, fast math is off by default and can only be enabled through the explicit `fast_math` compiler configuration; optimization levels are constrained so precision-changing flags cannot be smuggled through generic compiler arguments.

## Transformation Classes

### Bit-Preserving Transformations

These transformation classes are design vocabulary rather than a fully implemented typed numerical-policy API. The current compiler uses them to constrain implementation choices and tests.

Bit-preserving transformations are expected to produce identical results for all inputs.

Examples may include:

- dead-code elimination
- removal of no-op reshapes
- reordering independent pure operations when no numerical computation changes
- fusion of elementwise operations when evaluation order is preserved

Fusion can still affect performance and temporary materialization, but if evaluation order and rounding are unchanged it may be bit-preserving.

### Controlled Ordering Transformations

These transformations alter execution order but define the new order explicitly.

Examples:

- tree reductions
- tiled accumulation
- block-level reductions

These require explicit acceptance criteria because results may differ from sequential reference execution.

### Tolerance-Bound Transformations

These transformations are accepted when output differences remain within configured tolerances.

Tolerances must specify:

- absolute tolerance
- relative tolerance
- dtype
- operation or operation family
- treatment of NaN and infinity
- whether signed zero differences matter

### Explicitly Approximate Transformations

Examples:

- approximate reciprocal
- approximate exponential
- reduced-precision accumulation
- fast-math compilation modes

These must be opt-in, visible in pass reports, and recorded in artifacts.

## Test Input Domains

Correctness tests should cover more than convenient random values.

Required input categories include:

- zero
- negative zero
- one and negative one
- small normal values
- denormal values
- large finite values
- infinity
- negative infinity
- NaN
- mixed magnitudes
- broadcast edge cases
- non-divisible shapes for tiling and predication tests
- empty or zero-sized dimensions if supported

If a category is unsupported, the IR validator should reject it rather than relying on undefined behavior.

## Differential Testing

Differential testing compares backend behavior against the CPU reference interpreter.

Initial comparison targets:

1. high-level IR reference output
2. CUDA-generated output when GPU execution is available
3. alternative schedules of the same graph
4. pre-optimization versus post-optimization IR

A test should record:

- input generation seed
- shape and dtype configuration
- compiler configuration
- target architecture
- numerical policy
- output comparison result
- maximum absolute and relative error where meaningful

## Property-Based Testing

Property-based testing should eventually generate random valid graphs and inputs.

Useful properties include:

- elementwise fusion preserves output within the expected numerical class
- reordering independent pure operations does not affect output
- serialization/deserialization preserves IR structure
- validation never accepts malformed shape relationships
- canonicalization is idempotent
- optimization does not violate user directives

Graph generation must avoid invalid programs unless the test is specifically checking validator rejection.

## Metamorphic Testing

Some transformations may not have simple exact equality properties. Metamorphic tests compare relationships between outputs.

Examples:

- scaling inputs should scale outputs for linear operations
- permutation of inputs should produce correspondingly permuted outputs for permutation-invariant operations
- changing tile size should not change output beyond the allowed numerical class
- fusion boundaries should not alter pure elementwise results

These tests are especially useful for tiling and scheduling correctness.

## Compiler Self-Verification

The compiler should validate its own IR and artifacts.

Checks include:

- IR validation after every pass
- stable serialization round trips
- deterministic output hashes for identical compilation
- no stale node references in reports
- all user directives either obeyed, rejected, or diagnosed
- generated CUDA passes basic structural validation

## Formal Methods Roadmap

Formal verification is not part of the initial implementation. The architecture should nevertheless prepare for it.

### Near-Term Machine-Checked Invariants

The first formal or semi-formal target should be integer index algebra.

Potential checks:

- array accesses remain in bounds under stated shape constraints
- tile offsets do not overlap incorrectly in shared memory
- reshape index mappings are bijective when required
- broadcast index reconstruction is correct
- permutation inverses are correct

These properties are more tractable than proving floating-point equivalence.

### SMT-Style Checking

An eventual implementation may encode affine index expressions and constraints for an SMT solver. This is best suited to static or symbolically constrained shapes.

Candidate proof obligations:

- `0 <= index < extent`
- tile coverage is complete
- no out-of-bounds shared-memory access
- loop nest iteration domains match tensor iteration domains

### Proof Assistants

Deeper proof-assistant integration is exploratory. It may eventually be useful for reusable algebraic rewrite proofs or kernel correctness certificates, but it should not block practical compiler development.

### Agent-Generated Proof Artifacts

If future agents generate kernels or transformations, they may also generate proof artifacts. Such artifacts are untrusted until checked by an independent verifier. The verifier interface matters more than the agent's confidence or explanation.

## Verification of User Directives

Correctness includes respecting user intent.

Tests should verify that:

- `no_fuse` boundaries are never fused across
- required fusion groups are fused or compilation fails
- explicit tile sizes are preserved or rejected
- deterministic mode avoids nondeterministic algorithms
- explicit numerical modes are reflected in pass decisions and artifacts

## Hardware-Dependent Testing

CUDA execution tests require suitable NVIDIA hardware and tooling. They must be optional and clearly gated.

Test tiers:

1. **portable tests:** IR, validation, serialization, CPU reference interpreter
2. **source tests:** deterministic CUDA source snapshots
3. **compile-only tests:** run when `nvcc` is available
4. **execution tests:** run when NVIDIA hardware and runtime are available
5. **performance tests:** run only on controlled target hardware

This structure allows meaningful development on macOS or non-CUDA machines.

## Verification Acceptance Criteria

Initial implementation status:

1. High-level IR has a deterministic CPU reference interpreter.
2. Numerical transformation classes are documented as design constraints.
3. CUDA fast-math compilation requires explicit opt-in and is recorded in artifacts.
4. Optimization levels are constrained so precision-changing flags cannot be smuggled through generic compiler arguments.
5. Deterministic CUDA source snapshot tests do not require GPU hardware.
6. Optional external compilation tests are gated on configurable compiler tooling.
7. User fusion, tiling, memory-placement, and arithmetic directives are tested as correctness constraints.
8. CUDA compilation manifests record target architecture and compilation flags.
9. Formal-methods work is scoped as an extension rather than a blocking dependency.

Not yet complete against the broader design: GPU execution comparisons, differential CPU/GPU testing, exhaustive edge-case input domains, tolerance-configuration APIs, property-based valid graph generation, metamorphic scheduling tests, serialization round trips, SMT-style index validation, formal proof artifacts, and controlled benchmark verification.

## Open Questions

- Should the reference interpreter preserve bitwise IEEE behavior or define a portable canonical subset? Initial recommendation: start with Rust IEEE semantics and document backend differences.
- Should NaN payload differences matter? Initial recommendation: no initially; treat NaN equality as NaN-ness equality unless strict mode is requested.
- Should signed zero differences matter by default? Initial recommendation: preserve signed zero in strict mode but allow tolerance-based comparisons to ignore it when explicitly configured.
- What tolerance format should be used per operation? Initial recommendation: explicit absolute and relative tolerance plus dtype-specific defaults that can be overridden.
