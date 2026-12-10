## Summary

<!-- Describe what this PR changes and why. -->

## Related Issues

<!-- Closes #... -->

## Checklist

- [ ] `cargo fmt --check` passes
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes
- [ ] `cargo test --workspace` passes (including zero-alloc tests)
- [ ] `cargo test -p dora-pose-tree-sync --features zenoh` passes (if sync/Zenoh touched)
- [ ] Regenerated `crates/dora-pose-tree-c/include/dora_pose_tree.h` (if C ABI touched)
- [ ] Updated tests and documentation as needed
