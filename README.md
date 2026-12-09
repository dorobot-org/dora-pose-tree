<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">中文</a>
</p>

# dora-pose-tree

> `dora-pose-tree` replaces ROS 2 `tf2` with a pure-Rust, zero-heap-allocation, zero-copy `DPT1` wire, ROS-free SE(3) transform tree — delivering **3–4.6× faster** C++ lookups/writes (up to **7.6×** at p99) and **16–41× faster** Python queries & 100k-point transforms (up to **91×** at p99) in apples-to-apples benchmarks, with native versioned snapshot isolation and calibration hot-reload.

Pure-Rust, zero-allocation, time-indexed SE(3) transform tree for the Dora robotics ecosystem.

`dora-pose-tree` provides a ROS-free, C++/Eigen-free coordinate transform tree with exact nanosecond timestamp interpolation, versioned snapshots, static and dynamic edges, zero-copy `DPT1` binary wire transport, optional Zenoh `1.x` per-edge replication, C11/C++17 RAII bindings, and PyO3 `abi3-py310` Python/NumPy bindings.

<p align="center">
  <img src="docs/media/tracer_b601_tf.gif" alt="dora-pose-tree live 3D SE(3) transform tree on Tracer Mini + ReBot B601 + D415 + D405" width="900" />
</p>

## Architecture & Workspace Crates

Every process embeds a lightweight, preallocated local `PoseTree` (~2.6 MiB default arena split across static and dynamic edge rings) and synchronizes updates across processes or boards via fixed-layout `#[repr(C)]` `bytemuck::Pod` `DPT1` binary packets:

| Crate | Purpose |
| --- | --- |
| [`dora-pose-tree`](crates/dora-pose-tree) | Pure-Rust zero-alloc `PoseTree` core, SE(3) / SLERP math, `frames.yaml` & `dora-nav` `robot.yaml` loaders (`yaml` default feature) |
| [`dora-pose-tree-wire`](crates/dora-pose-tree-wire) | Zero-copy `DPT1` binary wire protocol (`TfPacketHeader` 16 B, `TfWireSample` 80 B, `TfFrameEntry` 80 B, `TfRemoveEdge` 16 B) |
| [`dora-pose-tree-sync`](crates/dora-pose-tree-sync) | Zero-dep Dora `TfPublisherBuffer` wire helpers + optional Zenoh `1.x` replicator & `dora-tf-zenoh-bridge` (`--features zenoh`) |
| [`dora-pose-tree-c`](crates/dora-pose-tree-c) | C11 ABI (`cdylib`/`staticlib`), `cbindgen` header [`dora_pose_tree.h`](crates/dora-pose-tree-c/include/dora_pose_tree.h), header-only C++17 RAII wrapper [`dora_pose_tree.hpp`](crates/dora-pose-tree-c/include/dora_pose_tree.hpp), optional [`dora_pose_tree_eigen.hpp`](crates/dora-pose-tree-c/include/dora_pose_tree_eigen.hpp) |
| [`dora-pose-tree-py`](crates/dora-pose-tree-py) | PyO3 `abi3-py310` Python module (`dora_pose_tree`) with zero-copy NumPy `(N, 3)` batch point transforms and buffer-protocol `apply_wire_bytes` |
| [`tracer-b601-example`](examples/tracer_b601) | Tracer Mini + ReBot B601 + elevated mast D415 + dorsal wrist D405 end-to-end validation scenario |

### Visual Tour by Crate

- **`dora-pose-tree` & `examples/tracer_b601`** *(shown above)* — Pure-Rust zero-alloc SE(3) `PoseTree` evaluating a 50 Hz mobile base (`map → odom → base_footprint`), 100 Hz 6-DOF arm (`arm_base → ee_link`), elevated mast D415, and dorsal wrist D405 optical frustums with exact nanosecond SLERP interpolation.

- **`dora-pose-tree-wire`** — Zero-copy `#[repr(C)]` little-endian `DPT1` binary framing (`TfPacketHeader` 16 B + `TfWireSample` 80 B) cast directly via `bytemuck::try_cast_slice` into the consumer's preallocated ring arena:

  ![dora-pose-tree-wire zero-copy DPT1 wire protocol animation](docs/media/wire_dpt1_zero_copy.gif)

- **`dora-pose-tree-sync`** — Per-edge Zenoh `1.x` static-TF authority cache (`dora-tf-zenoh-bridge`), live hand-eye calibration hot-reload, late-joiner catch-up, and `get_at_version(v_before)` snapshot isolation:

  ![dora-pose-tree-sync Zenoh 1.x replication and calibration hot-reload animation](docs/media/zenoh_sync_hot_reload.gif)

- **`dora-pose-tree-py` & `dora-pose-tree-c`** — Zero-copy in-place NumPy `(N, 3)` batch point-cloud transforms (`wrist_d405_optical → arm_base`) paired with measured speedups over ROS 2 Humble `tf2` / `tf2_ros`:

  ![dora-pose-tree-py and dora-pose-tree-c zero-copy point cloud transform and ROS 2 tf2 speedup animation](docs/media/bindings_points_bench.gif)

### Key Design Guarantees

- **Zero runtime heap allocations:** `PoseTree::new()` preallocates the arena once; `find_or_create_frame`, `set`, `set_static`, `remove_edge`, `get`, `get_at_version`, `transform_points_f64`, and `apply_wire_bytes` execute with **0 heap allocations** (enforced in CI via custom `#[global_allocator]` tests).
- **Undirected acyclic forest:** Cycles are rejected with `CycleDetected`; writing `(B, A)` after `(A, B)` automatically inverts and stores in the canonical slot.
- **Fail-closed temporal bounds:** Default `default_max_extrapolation_ns = 0` rejects stale/future extrapolations unless a per-query or config tolerance is explicitly provided.
- **Versioned snapshots:** `get_at_version` evaluates edges and samples strictly up to a snapshot version, remaining isolated across concurrent dynamic writes, static calibration hot-reloads, and `remove_edge` tombstones.
- **Lean FFI boundaries:** Neither `dora-pose-tree-c` nor `dora-pose-tree-py` embeds Tokio or Zenoh; multi-board Zenoh replication runs in Rust (`dora-pose-tree-sync` / `dora-tf-zenoh-bridge`).

## Conventions

- **Coordinate system:** Right-handed SE(3), SI meters and radians.
- **Quaternion order:** `[x, y, z, w]` (`f64`), normalized on creation and validated against `NaN`/`Inf`/zero-norm.
- **Euler RPY order:** `R = Rz(yaw) · Ry(pitch) · Rx(roll)` (`[roll, pitch, yaw]`, positive pitch = nose down).
- **Optical frame helper:** `Pose3::BODY_TO_OPTICAL` (`[-0.5, 0.5, -0.5, 0.5]`, `xyzw`) maps optical axes (Z-forward, X-right, Y-down) into robotics body axes (X-forward, Y-left, Z-up).
- **Timestamps:** Opaque `i64` nanoseconds (`CLOCK_MONOTONIC` on a single host; OS PTP/`chrony` across multi-board deployments).

## Quickstart

### Rust

```rust
use dora_pose_tree::{Pose3, PoseTree, PoseTreeConfig, QueryMode, QueryOptions};
use dora_pose_tree_sync::TfPublisherBuffer;
use dora_pose_tree_wire::{apply_wire_bytes, TfWireSample};

let tree = PoseTree::new(PoseTreeConfig::default());
let map = tree.find_or_create_frame("map")?;
let odom = tree.find_or_create_frame("odom")?;
let base = tree.find_or_create_frame("base_footprint")?;

tree.set_static(map, odom, Pose3::identity())?;
tree.set(odom, base, 1_000_000_000, Pose3::from_xyz_rpy([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])?)?;
tree.set(odom, base, 1_020_000_000, Pose3::from_xyz_rpy([0.2, 0.0, 0.0], [0.0, 0.0, 0.1])?)?;

let pose = tree.get(
    map,
    base,
    1_010_000_000,
    QueryOptions {
        mode: QueryMode::Interpolate,
        max_extrapolation_ns: None,
    },
)?;

// Zero-copy DPT1 wire encode & apply across processes
let mut buf = TfPublisherBuffer::new();
let consumer = PoseTree::new(PoseTreeConfig::default());
buf.push_manifest_name("odom")?;
buf.push_manifest_name("base_footprint")?;
apply_wire_bytes(&consumer, buf.finish_manifest()?)?;
buf.push_dynamic(TfWireSample::from_names("odom", "base_footprint", 1_040_000_000, pose));
let bytes = buf.finish_dynamic()?;
apply_wire_bytes(&consumer, bytes)?;
```

### Python (`abi3-py310` + NumPy)

Build and install into an active Python virtual environment (`>= 3.10`):

```bash
pip install maturin numpy pytest
maturin develop --manifest-path crates/dora-pose-tree-py/Cargo.toml
```

```python
import numpy as np
from dora_pose_tree import Pose3, PoseTree

tree = PoseTree()
tree.load_dora_nav_robot_yaml("examples/tracer_b601/robot.yaml")
tree.load_frames_yaml("examples/tracer_b601/frames.yaml")

tree.frame("map")
tree.frame("odom")
tree.set_static("map", "odom", Pose3.identity())
tree.set("odom", "base_footprint", 1_000_000_000, Pose3.from_xyz_rpy([0.4, 0.0, 0.0], [0.0, 0.0, 0.25]))
tree.set("odom", "base_footprint", 1_020_000_000, Pose3.from_xyz_rpy([0.5, 0.0, 0.0], [0.0, 0.0, 0.30]))

# Zero-copy in-place NumPy (N, 3) point cloud transform (releases GIL for N >= 1024)
points = np.array([[0.1, -0.05, 1.2], [0.0, 0.0, 0.85]], dtype=np.float64)
tree.transform_points("map", "front_d415_optical", 1_010_000_000, points, inplace=True)

# Zero-copy wire buffer application (bytes, bytearray, memoryview, pyarrow.Buffer)
pkt = PoseTree.encode_manifest(["map", "odom"])
tree.apply_wire_bytes(memoryview(pkt))
```

### C++17 & C11

Build the C ABI library (auto-generates `crates/dora-pose-tree-c/include/dora_pose_tree.h` via `cbindgen`) and link against `libdora_pose_tree_c.a`:

```bash
cargo build -p dora-pose-tree-c --release
c++ -std=c++17 -O2 -Icrates/dora-pose-tree-c/include your_app.cc \
  target/release/libdora_pose_tree_c.a -lpthread -ldl -lm -o your_app
```

```cpp
#include "dora_pose_tree.hpp"

int main() {
    dora_pose_tree::PoseTree tree;
    auto arm = tree.frame("arm_base");
    auto ee = tree.frame("ee_link");
    auto wrist = tree.frame("wrist_d405_optical");

    tree.set_static(ee, wrist, dora_pose_tree::Pose3::body_to_optical());
    tree.set_dynamic(arm, ee, 1'000'000'000,
                     dora_pose_tree::Pose3::from_xyz_rpy({0.35, 0.0, 0.30}, {0.0, 0.35, 0.0}));

    auto pose = tree.get(arm, wrist, 1'000'000'000);
    (void)pose;
}
```

## Tracer Mini + ReBot B601 End-to-End Scenario

The reference mobile-manipulator tree in [`examples/tracer_b601/`](examples/tracer_b601) models a Tracer Mini base, ReBot B601 arm, elevated mast RealSense D415 (pitched down `25°` = `0.4363 rad`), and dorsal wrist RealSense D405 (10 cm behind `ee_link`, pitched down `20°`):

```text
map
 └─ odom                         (dynamic, 50 Hz)
     └─ base_footprint           (dynamic, 50 Hz)
         ├─ base_link            (static — robot.yaml)
         ├─ lidar                (static — robot.yaml)
         │   └─ imu              (static — robot.yaml imu_in_lidar)
         ├─ front_d415           (static — robot.yaml + frames.yaml)
         │   └─ front_d415_optical  (static — optical: true / BODY_TO_OPTICAL)
         └─ arm_base             (static — frames.yaml)
             └─ ee_link          (dynamic, 100 Hz)
                 └─ wrist_d405_link      (static — frames.yaml dorsal wrist mount)
                     └─ wrist_d405_optical (static — BODY_TO_OPTICAL)
```

Run the end-to-end validation (wire transport + exact `image_capture_ns` transforms + D405 hand-eye calibration hot-reload + `v_before` snapshot isolation):

```bash
cargo run -p tracer-b601-example
cargo test -p tracer-b601-example --features zenoh
```

Standalone Zenoh `1.x` static-TF host / authority bridge:

```bash
cargo run -p dora-pose-tree-sync --features zenoh --bin dora-tf-zenoh-bridge -- \
  --robot-id tracer_b601 \
  --robot-yaml examples/tracer_b601/robot.yaml \
  --frames-yaml examples/tracer_b601/frames.yaml
```

## TF Animation Tool (`tools/tf_animator.py`)

Render 3D coordinate frame triads with glowing motion trails and camera frustums into `.gif` or `.mp4` directly from `dora_pose_tree` — **no ROS 2 installation required**.

Install optional visualization dependencies into the venv where `dora_pose_tree` is installed (`ffmpeg` is only required for `.mp4` output; `eclipse-zenoh` is only required for `--zenoh`):

```bash
pip install matplotlib pillow
```

```bash
# 1. Built-in Tracer Mini + B601 + D415 + D405 scenario
python3 tools/tf_animator.py --demo -d 4 -f map -o tf_demo.gif --fps 16
python3 tools/tf_animator.py --demo -d 8 -f odom --keep base_footprint arm_base ee_link wrist_d405_optical -o tf_arm.mp4 --fps 30

# 2. Replay a length-prefixed (u32 LE) DPT1 binary capture recorded from Dora or Zenoh
python3 tools/tf_animator.py --dpt1-log capture.dpt1 -f map -o replay.gif --fps 20

# 3. Record a live Zenoh 1.x stream (dora/tf/<robot_id>/**) and export MP4 or GIF
python3 tools/tf_animator.py --zenoh --robot-id tracer_b601 -d 10 -f map -o live.mp4 --fps 30

# Regenerate all crate README animations from live dora_pose_tree queries
python3 tools/generate_crate_gifs.py
```

## Benchmarks

Measured with Criterion `0.7` (`cargo bench --workspace`, 100 samples after 3.0 s warmup) on **Apple M2 Max (macOS arm64, `rustc 1.100.0`)**:

| Benchmark | Measured Result | Target | Notes |
| --- | --- | --- | --- |
| 1-hop `get()` (`Interpolate`, 512-sample ring) | **169.90 ns** (`[169.40 ns, 170.46 ns]`) | `< 200 ns` | `odom -> base_footprint` at mid-interval timestamp |
| 5-hop `get()` (`Interpolate`, mixed dynamic + static) | **480.17 ns** (`[478.01 ns, 482.85 ns]`) | `< 1 µs` | `map -> odom -> base_footprint -> arm_base -> ee_link -> wrist_d405_optical` |
| `apply_wire_bytes()` (100-sample `DynamicBatch`) | **2.990 µs / batch** (**33.44M samples/s**) | `> 1M samples/s` | Zero-copy `DPT1` decode & monotonic append across 4 dynamic edges |
| `transform_points_f64()` (100,000 points, 5-hop) | **94.08 µs** (**1.063 Gelem/s**) | `< 2 ms` | Single 5-hop lookup + contiguous in-place SE(3) point transform |

Re-run locally:

```bash
cargo bench --workspace
```

### Comparison vs. ROS 2 Humble `tf2` / `tf2_ros`

Apples-to-apples in-memory benchmark on **Intel Core i7-8550U (Ubuntu 22.04 x86_64, ROS 2 Humble, `g++ -O3`, `rustc 1.99.0 --release`, Python 3.10)** using the identical Tracer Mini + B601 + D415 + D405 tree (5 s history: 50 Hz `map -> odom -> base_footprint`, 100 Hz `arm_base -> ee_link`, plus static mounts/optical frames) with verified machine-epsilon output parity (`5.55e-17` to `6.66e-16` max pose/point difference):

#### C++17 (`-O3`): `dora-pose-tree` vs. `tf2::BufferCore` (zero DDS overhead)

| Benchmark | ROS 2 `tf2::BufferCore` (mean / p99 / p99.9) | `dora-pose-tree` C++ `FrameId` (mean / p99 / p99.9) | `dora-pose-tree` C++ by name (mean / p99) | Speedup (`FrameId`) |
| --- | ---: | ---: | ---: | ---: |
| 1-hop (`arm_base -> ee_link`) | 870 ns / 2,675 ns / 5,454 ns | **285 ns** / **350 ns** / **634 ns** | 358 ns / 385 ns | **3.05×** mean (**7.6×** p99) |
| 6-hop (`map -> wrist_d405_optical`) | 2,289 ns / 3,014 ns / 19,233 ns | **738 ns** / **819 ns** / **7,447 ns** | 872 ns / 1,041 ns | **3.10×** mean (**3.7×** p99) |
| Set 100 dynamic transforms | 32.41 µs / 73.63 µs / 79.72 µs | **7.01 µs** / **11.35 µs** / **32.16 µs** | — | **4.62×** mean (**6.5×** p99) |
| Ingest 100-sample `DPT1` wire batch | *(32.41 µs in-mem only, excl. CDR/DDS)* | **9.67 µs** / **29.47 µs** / **45.87 µs** | — | **3.35×** faster incl. wire decode |
| 100k 3D points (`wrist_d405_optical -> arm_base`) | 180.9 µs / 404.4 µs / 408.2 µs | **161.0 µs** / **227.0 µs** / **251.7 µs** | — | **1.12×** mean (**1.8×** p99) |

#### Python 3.10: `dora_pose_tree` (`abi3-py310`) vs. `tf2_ros.Buffer`

| Benchmark | ROS 2 `tf2_ros.Buffer` (mean / p99) | `dora_pose_tree` Py `FrameId` (mean / p99) | `dora_pose_tree` Py by name (mean / p99) | Speedup (`FrameId`) |
| --- | ---: | ---: | ---: | ---: |
| 1-hop (`arm_base -> ee_link`) | 26.82 µs / 63.07 µs | **0.64 µs** / **0.69 µs** | 3.11 µs / 7.09 µs | **41.6×** mean (**91×** p99) |
| 6-hop (`map -> wrist_d405_optical`) | 30.46 µs / 69.47 µs | **1.17 µs** / **1.33 µs** | 3.90 µs / 10.18 µs | **26.1×** mean (**52×** p99) |
| 100k NumPy `(N, 3)` points | 4.32 ms / 5.72 ms *(NumPy `pts @ R.T + t`)* | **0.27 ms** / **0.93 ms** *(p50 **0.22 ms**, `inplace=True`)* | — | **16.1×** mean (**19.4×** p50) |

## Prebuilt Releases (Linux `glibc >= 2.28`, AMD64 & ARM64)

Automated GitHub Releases (`.github/workflows/release.yml`, modeled on `dora-rs/dora`) publish prebuilt `glibc >= 2.28` artifacts (compatible with Ubuntu 20.04, 22.04, 24.04+, Debian 10+, and RK3588 / Jetson ARM64 edge boards) for both `x86_64` (AMD64) and `aarch64` (ARM64) on every version tag:

| Artifact | Target | Contents |
| --- | --- | --- |
| `dora-tf-zenoh-bridge-x86_64-unknown-linux-gnu.tar.gz` | Linux AMD64 (`glibc >= 2.28`) | Standalone `dora-tf-zenoh-bridge` binary |
| `dora-tf-zenoh-bridge-aarch64-unknown-linux-gnu.tar.gz` | Linux ARM64 (`glibc >= 2.28`) | Standalone `dora-tf-zenoh-bridge` binary |
| `dora-pose-tree-c-cpp-x86_64-unknown-linux-gnu.tar.gz` | Linux AMD64 (`glibc >= 2.28`) | `libdora_pose_tree_c.{a,so}`, C11/C++17/Eigen headers, `pkg-config` `.pc` |
| `dora-pose-tree-c-cpp-aarch64-unknown-linux-gnu.tar.gz` | Linux ARM64 (`glibc >= 2.28`) | `libdora_pose_tree_c.{a,so}`, C11/C++17/Eigen headers, `pkg-config` `.pc` |
| `dora_pose_tree-*-cp310-abi3-manylinux_2_28_x86_64.whl` | Linux AMD64 (Python `>= 3.10`) | PyO3 `abi3-py310` wheel |
| `dora_pose_tree-*-cp310-abi3-manylinux_2_28_aarch64.whl` | Linux ARM64 (Python `>= 3.10`) | PyO3 `abi3-py310` wheel |
| `dora_pose_tree-*.tar.gz` | Any | Python source distribution (`sdist`) |
| `SHA256SUMS.txt` | All | SHA-256 checksums for every release asset |

### Release Cadence (`pre-release` → `release`)

- **Pre-release tags** (`vX.Y.Z-alpha.N`, `vX.Y.Z-beta.N`, `vX.Y.Z-rc.N`): automatically marked as GitHub **Pre-release** (`make_latest: false`) for hardware validation on AMD64 workstations and ARM64 edge boards.
- **Stable tags** (`vX.Y.Z`): automatically promoted to GitHub **Latest Release** (`prerelease: false`).
- Single source of truth: `[workspace.package].version` in `Cargo.toml` drives all Rust crates, C/C++ packages, and Python wheels (`pyproject.toml` uses `dynamic = ["version"]`), enforced by the `check-version` CI gate before building.

## Verification Suite

```bash
# Formatting & strict lints
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p dora-pose-tree-sync --features zenoh --all-targets -- -D warnings
cargo clippy -p tracer-b601-example --features zenoh --all-targets -- -D warnings
cargo clippy --manifest-path crates/dora-pose-tree-py/Cargo.toml --features extension-module -- -D warnings

# Core, zero-alloc, wire, local sync, ABI parity, and example tests
cargo test --workspace
cargo test -p dora-pose-tree --no-default-features
cargo test -p dora-pose-tree-sync --features zenoh
cargo test -p tracer-b601-example --features zenoh

# C++17 RAII test suite
cargo build -p dora-pose-tree-c
c++ -std=c++17 -Wall -Wextra -Werror -Icrates/dora-pose-tree-c/include \
  crates/dora-pose-tree-c/tests/test_cpp.cc \
  target/debug/libdora_pose_tree_c.a -lpthread -ldl -lm -o /tmp/test_dpt_cpp && /tmp/test_dpt_cpp

# Python pytest suite
maturin develop --manifest-path crates/dora-pose-tree-py/Cargo.toml
pytest crates/dora-pose-tree-py/tests/test_pose_tree.py -v
```

- **Rust Edition & MSRV:** Edition `2021`, MSRV `1.85`.
- **Clean-room licensing:** Licensed under the [Apache License, Version 2.0](LICENSE).
