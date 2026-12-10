# Contributing to `dora-pose-tree`

Thank you for your interest in contributing to `dora-pose-tree`!

## Development Prerequisites

- **Rust:** Stable toolchain, Edition 2021, MSRV `1.85` (`rustfmt` and `clippy` components installed).
- **C/C++:** A C11 / C++17 compiler (`gcc`/`g++` or `clang`/`clang++`) for `dora-pose-tree-c` tests.
- **Python:** Python `>= 3.10` with `maturin`, `numpy`, and `pytest` for `dora-pose-tree-py` tests.

## Key Invariants

- **Zero runtime heap allocations:** Hot-path operations in `dora-pose-tree` and `dora-pose-tree-wire` must perform zero heap allocations after `PoseTree::new()`. This is enforced by `#[global_allocator]` tests in CI.
- **Generated C header:** Any C ABI change in `crates/dora-pose-tree-c/src/lib.rs` regenerates `crates/dora-pose-tree-c/include/dora_pose_tree.h` via `cbindgen`. Commit the updated header and verify `git diff --exit-code crates/dora-pose-tree-c/include/dora_pose_tree.h` passes after `cargo build -p dora-pose-tree-c`.
- **Lean FFI boundaries:** Keep `dora-pose-tree-c` and `dora-pose-tree-py` free of Tokio and Zenoh dependencies.

## Running Checks Locally

```bash
# Format & Clippy
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p dora-pose-tree-sync --features zenoh --all-targets -- -D warnings
cargo clippy -p tracer-b601-example --features zenoh --all-targets -- -D warnings
cargo clippy --manifest-path crates/dora-pose-tree-py/Cargo.toml --features extension-module -- -D warnings

# Rust tests (including zero-alloc and Zenoh)
cargo test --workspace
cargo test -p dora-pose-tree --no-default-features
cargo test -p dora-pose-tree-sync --features zenoh
cargo test -p tracer-b601-example --features zenoh

# C++17 RAII tests
cargo build -p dora-pose-tree-c
c++ -std=c++17 -Wall -Wextra -Werror -Icrates/dora-pose-tree-c/include \
  crates/dora-pose-tree-c/tests/test_cpp.cc \
  target/debug/libdora_pose_tree_c.a -lpthread -ldl -lm -o /tmp/test_dpt_cpp && /tmp/test_dpt_cpp

# Python tests (inside an active virtualenv)
maturin develop --manifest-path crates/dora-pose-tree-py/Cargo.toml
pytest crates/dora-pose-tree-py/tests/test_pose_tree.py -v
```

## Commit & Pull Request Guidelines

- Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `perf:`, `docs:`, `refactor:`, `test:`, `ci:`, `chore:`) so release changelogs generate cleanly via `git-cliff`.
- Keep PRs focused, well-tested, and include regression tests for bug fixes.

## License

By contributing to `dora-pose-tree`, you agree that your contributions will be licensed under the [Apache License, Version 2.0](LICENSE).
