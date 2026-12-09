<p align="center">
  <a href="README.md">English</a> | <strong>中文</strong>
</p>

# dora-pose-tree

> `dora-pose-tree` 用纯 Rust 零堆分配、零拷贝 `DPT1` 传输和零 ROS 依赖替代了 ROS 2 `tf2`，在实测中将 C++ 查询/写入提速 **3–4.6 倍**（p99 最高 **7.6 倍**）、Python 查询与 10 万点云变换提速 **16–41 倍**（p99 最高 **91 倍**），并原生支持版本快照隔离与标定热更新。

面向 Dora 机器人生态的纯 Rust、零运行期堆分配、按时间索引的 SE(3) 坐标变换树。

`dora-pose-tree` 提供无 ROS、无 C++/Eigen 依赖的坐标变换树，支持纳秒级精确时间戳插值、版本化快照隔离、静态与动态边、零拷贝 `DPT1` 二进制线协议、可选的 Zenoh `1.x` 按边跨进程/跨板同步、C11/C++17 RAII 绑定以及 PyO3 `abi3-py310` Python/NumPy 绑定。

<p align="center">
  <img src="docs/media/tracer_b601_tf.gif" alt="dora-pose-tree Tracer Mini + ReBot B601 + D415 + D405 实时 3D SE(3) 坐标变换树" width="900" />
</p>

## 架构与 Workspace Crates

每个进程内置一个轻量级预分配本地 `PoseTree`（默认约 2.6 MiB 内存池，分别承载静态边与动态环形缓冲），进程间或跨板之间通过定长 `#[repr(C)]` `bytemuck::Pod` `DPT1` 二进制数据包零拷贝同步：

| Crate | 用途 |
| --- | --- |
| [`dora-pose-tree`](crates/dora-pose-tree) | 纯 Rust 零分配 `PoseTree` 核心、SE(3) / SLERP 数学运算、`frames.yaml` 与 `dora-nav` `robot.yaml` 加载器（默认开启 `yaml` 特性） |
| [`dora-pose-tree-wire`](crates/dora-pose-tree-wire) | 零拷贝 `DPT1` 二进制线协议（`TfPacketHeader` 16 B、`TfWireSample` 80 B、`TfFrameEntry` 80 B、`TfRemoveEdge` 16 B） |
| [`dora-pose-tree-sync`](crates/dora-pose-tree-sync) | 零外部依赖的 Dora `TfPublisherBuffer` 线协议缓冲工具，以及可选的 Zenoh `1.x` 同步器与独立服务 `dora-tf-zenoh-bridge`（`--features zenoh`） |
| [`dora-pose-tree-c`](crates/dora-pose-tree-c) | C11 ABI（`cdylib`/`staticlib`）、`cbindgen` 自动生成的 [`dora_pose_tree.h`](crates/dora-pose-tree-c/include/dora_pose_tree.h)、纯头文件 C++17 RAII 封装 [`dora_pose_tree.hpp`](crates/dora-pose-tree-c/include/dora_pose_tree.hpp) 与可选 [`dora_pose_tree_eigen.hpp`](crates/dora-pose-tree-c/include/dora_pose_tree_eigen.hpp) |
| [`dora-pose-tree-py`](crates/dora-pose-tree-py) | PyO3 `abi3-py310` Python 模块（`dora_pose_tree`），支持零拷贝原地 NumPy `(N, 3)` 批量点云变换与 buffer 协议 `apply_wire_bytes` |
| [`tracer-b601-example`](examples/tracer_b601) | Tracer Mini + ReBot B601 + 高架杆 D415 + 腕部背侧 D405 端到端移动操作场景验证 |

### 各 Crate 动态演示

- **`dora-pose-tree` 与 `examples/tracer_b601`** *（见顶部主图）* — 纯 Rust 零分配 SE(3) `PoseTree`，实时计算 50 Hz 移动底盘（`map → odom → base_footprint`）、100 Hz 六自由度机械臂（`arm_base → ee_link`）、高架杆 D415 与腕部背侧 D405 相机视锥及精确纳秒级 SLERP 插值。

- **`dora-pose-tree-wire`** — 零拷贝 `#[repr(C)]` 小端序 `DPT1` 二进制帧（`TfPacketHeader` 16 B + `TfWireSample` 80 B），通过 `bytemuck::try_cast_slice` 直接零拷贝写入消费端预分配环形内存池：

  ![dora-pose-tree-wire 零拷贝 DPT1 线协议动画](docs/media/wire_dpt1_zero_copy.gif)

- **`dora-pose-tree-sync`** — 基于 Zenoh `1.x` 的按边静态 TF 权威缓存（`dora-tf-zenoh-bridge`）、手眼标定在线热更新、迟到订阅节点自动补齐，以及 `get_at_version(v_before)` 版本快照隔离：

  ![dora-pose-tree-sync Zenoh 1.x 同步与标定热更新动画](docs/media/zenoh_sync_hot_reload.gif)

- **`dora-pose-tree-py` 与 `dora-pose-tree-c`** — 零拷贝原地 NumPy `(N, 3)` 批量点云变换（`wrist_d405_optical → arm_base`）及对比 ROS 2 Humble `tf2` / `tf2_ros` 的实测加速比：

  ![dora-pose-tree-py 与 dora-pose-tree-c 零拷贝点云变换与 ROS 2 tf2 加速对比动画](docs/media/bindings_points_bench.gif)

### 核心设计保证

- **零运行期堆分配：** `PoseTree::new()` 启动时一次性预分配内存池；`find_or_create_frame`、`set`、`set_static`、`remove_edge`、`get`、`get_at_version`、`transform_points_f64` 与 `apply_wire_bytes` 全程 **0 次堆分配**（CI 中通过自定义 `#[global_allocator]` 测试强制门禁）。
- **无向无环森林：** 自动检测并拒绝成环写入（`CycleDetected`）；先写 `(A, B)` 后写 `(B, A)` 时自动求逆并写入规范槽位。
- **默认 fail-closed 时间边界：** 默认 `default_max_extrapolation_ns = 0`，除非查询或配置显式放开容差，否则严格拒绝过期或超前外推。
- **版本化快照隔离：** `get_at_version` 仅在指定快照版本范围内求值，在并发动态写入、静态标定热更新及 `remove_edge` 墓碑删除期间保持一致性。
- **轻量 FFI 边界：** `dora-pose-tree-c` 与 `dora-pose-tree-py` 均不内嵌 Tokio 或 Zenoh 运行时；多板 Zenoh 同步由 Rust 侧 `dora-pose-tree-sync` / `dora-tf-zenoh-bridge` 承担。

## 坐标系与时间约定

- **坐标系：** 右手 SE(3)，国际单位制（米、弧度）。
- **四元数顺序：** `[x, y, z, w]`（`f64`），构造时自动归一化并校验 `NaN`/`Inf`/零模长。
- **欧拉角 RPY 顺序：** `R = Rz(yaw) · Ry(pitch) · Rx(roll)`（`[roll, pitch, yaw]`，正 pitch 为俯仰向下）。
- **相机光学坐标系辅助常量：** `Pose3::BODY_TO_OPTICAL`（`[-0.5, 0.5, -0.5, 0.5]`，`xyzw`）将光学系（Z 向前、X 向右、Y 向下）映射至机器人机体系（X 向前、Y 向左、Z 向上）。
- **时间戳：** 不透明 `i64` 纳秒（单机使用 `CLOCK_MONOTONIC`；多板部署使用系统 PTP/`chrony` 同步时钟）。

## 快速上手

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

// 跨进程零拷贝 DPT1 编码与应用
let mut buf = TfPublisherBuffer::new();
let consumer = PoseTree::new(PoseTreeConfig::default());
buf.push_manifest_name("odom")?;
buf.push_manifest_name("base_footprint")?;
apply_wire_bytes(&consumer, buf.finish_manifest()?)?;
buf.push_dynamic(TfWireSample::from_names("odom", "base_footprint", 1_040_000_000, pose));
let bytes = buf.finish_dynamic()?;
apply_wire_bytes(&consumer, bytes)?;
```

### Python（`abi3-py310` + NumPy）

在 Python `>= 3.10` 虚拟环境中从源码编译安装（或直接下载 GitHub Releases 预编译 `.whl`）：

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

# 零拷贝原地 NumPy (N, 3) 点云变换（N >= 1024 自动释放 GIL）
points = np.array([[0.1, -0.05, 1.2], [0.0, 0.0, 0.85]], dtype=np.float64)
tree.transform_points("map", "front_d415_optical", 1_010_000_000, points, inplace=True)

# 零拷贝 buffer 协议线协议解包（支持 bytes / bytearray / memoryview / pyarrow.Buffer）
pkt = PoseTree.encode_manifest(["map", "odom"])
tree.apply_wire_bytes(memoryview(pkt))
```

### C++17 与 C11

编译 C ABI 库（构建时由 `cbindgen` 自动生成 `crates/dora-pose-tree-c/include/dora_pose_tree.h`）并链接 `libdora_pose_tree_c.a`：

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

## Tracer Mini + ReBot B601 端到端场景

[`examples/tracer_b601/`](examples/tracer_b601) 完整建模了一台移动操作机器人：Tracer Mini 底盘 + ReBot B601 机械臂 + 高架杆前视 RealSense D415（下俯 `25°` = `0.4363 rad`）+ 腕部背侧 RealSense D405（位于 `ee_link` 后方 10 cm，下俯 `20°`）：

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
                 └─ wrist_d405_link      (static — frames.yaml 腕部背侧安装)
                     └─ wrist_d405_optical (static — BODY_TO_OPTICAL)
```

运行端到端验证（零拷贝线协议传输 + 精确 `image_capture_ns` 点云变换 + D405 手眼标定热更新 + `v_before` 版本快照隔离）：

```bash
cargo run -p tracer-b601-example
cargo test -p tracer-b601-example --features zenoh
```

启动独立的 Zenoh `1.x` 静态 TF 权威同步桥接服务：

```bash
cargo run -p dora-pose-tree-sync --features zenoh --bin dora-tf-zenoh-bridge -- \
  --robot-id tracer_b601 \
  --robot-yaml examples/tracer_b601/robot.yaml \
  --frames-yaml examples/tracer_b601/frames.yaml
```

## TF 动画录制与渲染工具（`tools/tf_animator.py`）

直接基于 `dora_pose_tree` 将 3D 坐标三轴、运动拖尾与相机视锥渲染为 `.gif` 或 `.mp4` —— **完全无需安装 ROS 2**。

在已安装 `dora_pose_tree` 的虚拟环境中安装可选可视化依赖（导出 `.mp4` 需安装 `ffmpeg`；`--zenoh` 实时录制需安装 `eclipse-zenoh`）：

```bash
pip install matplotlib pillow
```

```bash
# 1. 运行内置 Tracer Mini + B601 + D415 + D405 演示场景
python3 tools/tf_animator.py --demo -d 4 -f map -o tf_demo.gif --fps 16
python3 tools/tf_animator.py --demo -d 8 -f odom --keep base_footprint arm_base ee_link wrist_d405_optical -o tf_arm.mp4 --fps 30

# 2. 回放从 Dora 或 Zenoh 录制的定长前缀（u32 LE）DPT1 二进制文件
python3 tools/tf_animator.py --dpt1-log capture.dpt1 -f map -o replay.gif --fps 20

# 3. 录制在线 Zenoh 1.x 数据流（dora/tf/<robot_id>/**）并导出 MP4 或 GIF
python3 tools/tf_animator.py --zenoh --robot-id tracer_b601 -d 10 -f map -o live.mp4 --fps 30

# 重新基于实时 dora_pose_tree 查询生成全部 crate 演示动图
python3 tools/generate_crate_gifs.py
```

## 性能基准测试

### Rust 核心基准（Criterion `0.7`）

在 **Apple M2 Max（macOS arm64，`rustc 1.100.0`）** 上运行 `cargo bench --workspace`（预热 3.0 s，采样 100 次）：

| 测试项 | 实测结果 | 目标 | 说明 |
| --- | --- | --- | --- |
| 1 跳 `get()`（`Interpolate`，512 样本环） | **169.90 ns**（`[169.40 ns, 170.46 ns]`） | `< 200 ns` | `odom -> base_footprint` 区间中点插值 |
| 5 跳 `get()`（`Interpolate`，动静混合） | **480.17 ns**（`[478.01 ns, 482.85 ns]`） | `< 1 µs` | `map -> odom -> base_footprint -> arm_base -> ee_link -> wrist_d405_optical` |
| `apply_wire_bytes()`（100 样本 `DynamicBatch`） | **2.990 µs / 批**（**33.44M samples/s**） | `> 1M samples/s` | 零拷贝 `DPT1` 解包并跨 4 条动态边追加 |
| `transform_points_f64()`（100,000 点，5 跳） | **94.08 µs**（**1.063 Gelem/s**） | `< 2 ms` | 单次 5 跳查询 + 连续原地 SE(3) 点云变换 |

### 对比 ROS 2 Humble `tf2` / `tf2_ros`

在 **Intel Core i7-8550U（Ubuntu 22.04 x86_64，ROS 2 Humble，`g++ -O3`，`rustc 1.99.0 --release`，Python 3.10）** 上使用完全相同的 Tracer Mini + B601 + D415 + D405 坐标树（5 秒历史：50 Hz 底盘 + 100 Hz 机械臂 + 静态相机/光学外参），并验证两侧输出达到机器精度一致（最大位姿/点云误差 `5.55e-17` 至 `6.66e-16`）：

#### C++17（`-O3`）：`dora-pose-tree` vs. `tf2::BufferCore`（纯内存，不含 DDS 开销）

| 测试项 | ROS 2 `tf2::BufferCore`（均值 / p99 / p99.9） | `dora-pose-tree` C++ `FrameId`（均值 / p99 / p99.9） | `dora-pose-tree` C++ 按名称（均值 / p99） | 加速比（`FrameId`） |
| --- | ---: | ---: | ---: | ---: |
| 1 跳（`arm_base -> ee_link`） | 870 ns / 2,675 ns / 5,454 ns | **285 ns** / **350 ns** / **634 ns** | 358 ns / 385 ns | **3.05×** 均值（**7.6×** p99） |
| 6 跳（`map -> wrist_d405_optical`） | 2,289 ns / 3,014 ns / 19,233 ns | **738 ns** / **819 ns** / **7,447 ns** | 872 ns / 1,041 ns | **3.10×** 均值（**3.7×** p99） |
| 写入 100 条动态变换 | 32.41 µs / 73.63 µs / 79.72 µs | **7.01 µs** / **11.35 µs** / **32.16 µs** | — | **4.62×** 均值（**6.5×** p99） |
| 导入 100 样本 `DPT1` 线协议批包 | *（仅内存 32.41 µs，未计 CDR/DDS）* | **9.67 µs** / **29.47 µs** / **45.87 µs** | — | **3.35×**（含线协议解包仍更快） |
| 10 万 3D 点云（`wrist_d405_optical -> arm_base`） | 180.9 µs / 404.4 µs / 408.2 µs | **161.0 µs** / **227.0 µs** / **251.7 µs** | — | **1.12×** 均值（**1.8×** p99） |

#### Python 3.10：`dora_pose_tree`（`abi3-py310`）vs. `tf2_ros.Buffer`

| 测试项 | ROS 2 `tf2_ros.Buffer`（均值 / p99） | `dora_pose_tree` Py `FrameId`（均值 / p99） | `dora_pose_tree` Py 按名称（均值 / p99） | 加速比（`FrameId`） |
| --- | ---: | ---: | ---: | ---: |
| 1 跳（`arm_base -> ee_link`） | 26.82 µs / 63.07 µs | **0.64 µs** / **0.69 µs** | 3.11 µs / 7.09 µs | **41.6×** 均值（**91×** p99） |
| 6 跳（`map -> wrist_d405_optical`） | 30.46 µs / 69.47 µs | **1.17 µs** / **1.33 µs** | 3.90 µs / 10.18 µs | **26.1×** 均值（**52×** p99） |
| 10 万 NumPy `(N, 3)` 点云 | 4.32 ms / 5.72 ms *（NumPy `pts @ R.T + t`）* | **0.27 ms** / **0.93 ms** *（p50 **0.22 ms**，`inplace=True`）* | — | **16.1×** 均值（**19.4×** p50） |

## 预编译发布包（Linux `glibc >= 2.28`，AMD64 与 ARM64）

参考 `dora-rs/dora` 的发布机制，仓库配置了自动化 GitHub Releases 流水线（`.github/workflows/release.yml`），在每次推送版本 Tag 时统一以 `glibc 2.28`（`cargo-zigbuild` + `manylinux_2_28`）构建并校验全量 `x86_64`（AMD64）与 `aarch64`（ARM64）产物，原生兼容 Ubuntu 20.04 / 22.04 / 24.04+、Debian 10+ 及 RK3588 / Jetson 边缘板卡：

| 发布产物 | 目标平台 | 内容 |
| --- | --- | --- |
| `dora-tf-zenoh-bridge-x86_64-unknown-linux-gnu.tar.gz` | Linux AMD64（`glibc >= 2.28`） | 独立 `dora-tf-zenoh-bridge` 可执行程序 |
| `dora-tf-zenoh-bridge-aarch64-unknown-linux-gnu.tar.gz` | Linux ARM64（`glibc >= 2.28`） | 独立 `dora-tf-zenoh-bridge` 可执行程序 |
| `dora-pose-tree-c-cpp-x86_64-unknown-linux-gnu.tar.gz` | Linux AMD64（`glibc >= 2.28`） | `libdora_pose_tree_c.{a,so}`、C11/C++17/Eigen 头文件、`pkg-config` `.pc` |
| `dora-pose-tree-c-cpp-aarch64-unknown-linux-gnu.tar.gz` | Linux ARM64（`glibc >= 2.28`） | `libdora_pose_tree_c.{a,so}`、C11/C++17/Eigen 头文件、`pkg-config` `.pc` |
| `dora_pose_tree-*-cp310-abi3-manylinux_2_28_x86_64.whl` | Linux AMD64（Python `>= 3.10`） | PyO3 `abi3-py310` wheel 安装包 |
| `dora_pose_tree-*-cp310-abi3-manylinux_2_28_aarch64.whl` | Linux ARM64（Python `>= 3.10`） | PyO3 `abi3-py310` wheel 安装包 |
| `dora_pose_tree-*.tar.gz` | 通用 | Python 源码分发包（`sdist`） |
| `SHA256SUMS.txt` | 全部 | 全量发布产物的 SHA-256 校验文件 |

### 版本迭代机制（`pre-release` → `release`）

- **预发布 Tag（`vX.Y.Z-alpha.N`、`vX.Y.Z-beta.N`、`vX.Y.Z-rc.N`）：** 自动标记为 GitHub **Pre-release**（`make_latest: false`），用于 AMD64 工作站与 ARM64 边缘板卡的真机联调验证。
- **正式发布 Tag（`vX.Y.Z`）：** 自动升级为 GitHub **Latest Release**（`prerelease: false`）。
- **单一版本号来源：** 仅需修改根目录 `Cargo.toml` 中的 `[workspace.package].version`，即可自动同步所有 Rust crate、C/C++ 产物及 Python wheel（`pyproject.toml` 使用 `dynamic = ["version"]`），发布前由 `check-version` 门禁强制校验 Tag 与版本号一致。

## 本地验证命令

```bash
# 代码格式与严格 Clippy 检查
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p dora-pose-tree-sync --features zenoh --all-targets -- -D warnings
cargo clippy -p tracer-b601-example --features zenoh --all-targets -- -D warnings
cargo clippy --manifest-path crates/dora-pose-tree-py/Cargo.toml --features extension-module -- -D warnings

# 核心、零分配、线协议、同步、ABI 一致性与端到端测试
cargo test --workspace
cargo test -p dora-pose-tree --no-default-features
cargo test -p dora-pose-tree-sync --features zenoh
cargo test -p tracer-b601-example --features zenoh

# C++17 RAII 测试集
cargo build -p dora-pose-tree-c
c++ -std=c++17 -Wall -Wextra -Werror -Icrates/dora-pose-tree-c/include \
  crates/dora-pose-tree-c/tests/test_cpp.cc \
  target/debug/libdora_pose_tree_c.a -lpthread -ldl -lm -o /tmp/test_dpt_cpp && /tmp/test_dpt_cpp

# Python pytest 测试集
maturin develop --manifest-path crates/dora-pose-tree-py/Cargo.toml
pytest crates/dora-pose-tree-py/tests/test_pose_tree.py -v
```

- **Rust Edition 与最低支持版本（MSRV）：** Edition `2021`，MSRV `1.85`。
- **开源协议：** 基于 [Apache License, Version 2.0](LICENSE) 发布。
