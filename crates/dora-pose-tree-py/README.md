# dora-pose-tree

Zero-allocation, time-indexed SE(3) transform tree for Python, powered by Rust (`PyO3` `abi3-py310`) with zero-copy NumPy batch point transforms and binary wire protocol support.

Built for the [Dora](https://github.com/dora-rs/dora) robotics ecosystem as a lightweight, ROS-free alternative to `tf2` (4–12× lower lookup latency, ~70% less RSS than ROS 2 `rclpy` + DDS nodes).

![Tracer Mini + B601 TF Animation](https://raw.githubusercontent.com/dorobot-org/dora-pose-tree/main/docs/media/tracer_b601_tf.gif)

## Installation

```bash
pip install dora-pose-tree
```

Pre-built `abi3` wheels (Python 3.10+) are published for Linux (`x86_64` and `aarch64`, `manylinux_2_28` / Ubuntu 20.04+ / openEuler) and macOS (`arm64`). Only `numpy>=1.24` is required at runtime.

## Quickstart

### Build a tree and query interpolated SE(3) transforms

```python
import numpy as np
from dora_pose_tree import Pose3, PoseTree

tree = PoseTree()
f_map = tree.frame("map")
f_base = tree.frame("base_link")
f_lidar = tree.frame("rslidar")

# Static mount: T_base_lidar
tree.set_static(f_base, f_lidar, Pose3.from_xyz_rpy([0.25, 0.0, 0.25], [0.0, 0.0, 0.0]))

# Dynamic odometry samples (nanosecond timestamps)
tree.set(f_map, f_base, 1_000_000_000, Pose3.from_xyz_rpy([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]))
tree.set(f_map, f_base, 2_000_000_000, Pose3.from_xyz_rpy([1.0, 0.5, 0.0], [0.0, 0.0, 0.4]))

# Query interpolated T_map_lidar at t = 1.5 s (shortest-arc SLERP + LERP)
pose = tree.get(f_map, f_lidar, 1_500_000_000, mode="interpolate")
print(pose.translation, pose.rotation)
```

### Zero-copy batch point cloud transform (GIL released for N >= 1024)

```python
points = np.random.randn(100_000, 3).astype(np.float32)

# Transform in-place directly inside the NumPy buffer
tree.transform_points(f_map, f_lidar, 1_500_000_000, points, inplace=True)
```

### Load static extrinsics from YAML

```python
tree.load_frames_yaml("frames.yaml")
# Or dora-nav robot.yaml format:
tree.load_dora_nav_robot_yaml("robot.yaml")
```

### Zero-copy wire sync (`DPT1` binary protocol)

```python
import dora_pose_tree as dpt

pkt = dpt.encode_dynamic_batch([("map", "base_link", 1_500_000_000, pose)])
applied = tree.apply_wire_bytes(memoryview(pkt))  # accepts bytes, bytearray, memoryview, pyarrow.Buffer
```

## Documentation & Multi-Language SDKs

- Repository & full bilingual docs: [dorobot-org/dora-pose-tree](https://github.com/dorobot-org/dora-pose-tree)
- Chinese README: [README.zh-CN.md](https://github.com/dorobot-org/dora-pose-tree/blob/main/README.zh-CN.md)
- Rust crates, C11/C++17/Eigen3 SDK, and standalone Zenoh TF bridge binaries: [GitHub Releases](https://github.com/dorobot-org/dora-pose-tree/releases)

## License

Licensed under the [Apache License, Version 2.0](https://github.com/dorobot-org/dora-pose-tree/blob/main/LICENSE).
