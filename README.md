# dora-pose-tree

Pure-Rust, zero-allocation, time-indexed SE(3) transform tree for the Dora robotics ecosystem.

## Overview

`dora-pose-tree` provides a ROS-free, C++/Eigen-free SE(3) coordinate transform tree with exact nanosecond timestamp interpolation, versioned snapshots, static and dynamic edges, and zero-copy binary wire transport (`DPT1`).

## Conventions

- **Coordinate system:** Right-handed SE(3), SI meters and radians.
- **Quaternion order:** `[x, y, z, w]` (`f64`).
- **Euler RPY order:** `R = Rz(yaw) · Ry(pitch) · Rx(roll)` (`rpy = [roll, pitch, yaw]`).
- **Optical frame helper:** `Pose3::BODY_TO_OPTICAL` (`[-0.5, 0.5, -0.5, 0.5]`, `xyzw`) transforms optical frame axes (Z-forward, X-right, Y-down) to robotics body axes (X-forward, Y-left, Z-up).
- **Timestamps:** Opaque `i64` nanoseconds.

## Requirements

- Rust Edition 2021, MSRV `1.85`

## Build & Test

```bash
cargo test -p dora-pose-tree
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
