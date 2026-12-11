# Project Notes

## Verification Commands

Run these before considering compiler changes complete:

```sh
cargo fmt --check
cargo clippy -- -D warnings
cargo test
cargo run --quiet
```

## Project Direction

- Architecture documents live in `ARCHITECTURE.md` and `docs/`.
- Phase status and implementation sequencing are tracked in `docs/roadmap.md`.
- Keep compilation deterministic and avoid adding dependencies unless a phase requires them.
- Correctness and validation come before performance or CUDA backend work.
