# Project Notes

## Verification Commands

Run these before considering compiler changes complete:

```sh
cargo fmt --check
cargo clippy -- -W clippy::pedantic -D warnings
cargo test
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps
cargo run --quiet
```

## Project Direction

- Architecture documents live in `ARCHITECTURE.md` and `docs/`.
- Rust API and implementation practices are documented in `bestpractices.md`.
- Phase status and implementation sequencing are tracked in `docs/roadmap.md`.
- Keep compilation deterministic and avoid adding dependencies unless a phase requires them.
- Correctness and validation come before performance or CUDA backend work.
