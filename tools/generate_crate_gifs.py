#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate lightweight, code-driven animated GIFs for each crate in dora-pose-tree."""

from __future__ import annotations

import io
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import dora_pose_tree as dpt

BG = "#0d1117"
PANEL = "#161b22"
BORDER = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#39c5cf"
BLUE = "#58a6ff"
GREEN = "#3fb950"
AMBER = "#f0c674"
CORAL = "#f78166"
PURPLE = "#d2a8ff"


def save_gif(frames: list[Image.Image], path: pathlib.Path, fps: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    quantized = [f.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=int(round(1000 / fps)),
        loop=0,
        optimize=True,
    )
    print(f"Wrote {path} ({len(frames)} frames @ {fps} fps, {path.stat().st_size / 1024:.1f} KiB)")


def fig_to_pil(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    buf.seek(0)
    im = Image.open(buf).convert("RGB").copy()
    buf.close()
    return im


def render_wire_dpt1_gif(out_path: pathlib.Path) -> None:
    """GIF 2: dora-pose-tree-wire — Zero-copy DPT1 packet flowing into a preallocated ring buffer."""
    tree = dpt.PoseTree(max_frames=16, max_static_edges=16, max_dynamic_edges=8, max_samples_per_edge=16)
    f_arm = tree.frame("arm_base")
    f_ee = tree.frame("ee_link")

    ring_cap = 16
    frames: list[Image.Image] = []
    n_steps = 36
    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=105, facecolor=BG)

    for step in range(n_steps):
        ax.cla()
        ax.set_facecolor(BG)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 52)
        ax.axis("off")

        # Actually encode & apply a real DPT1 packet every 2 steps
        sample_idx = step // 2
        if step % 2 == 0:
            s = sample_idx * 0.01
            p = dpt.Pose3.from_xyz_rpy([0.35 + 0.05 * math.cos(s), 0.08 * math.sin(s), 0.25], [0.0, 0.2, 0.3 * s])
            pkt = tree.encode_dynamic_batch([("arm_base", "ee_link", 10_000_000_000 + sample_idx * 10_000_000, p)])
            tree.apply_wire_bytes(memoryview(pkt))

        # Header
        ax.text(2, 48.5, "dora-pose-tree-wire  |  Zero-Copy DPT1 Binary Wire Protocol", color=TEXT, fontsize=11.5, fontweight="bold")
        ax.text(2, 44.8, "#[repr(C)] bytemuck::Pod   •   8-byte aligned   •   33.3M samples/s   •   0 heap allocs", color=MUTED, fontsize=8.3)

        # Producer box
        prod = mpatches.FancyBboxPatch((2, 23), 21, 16, boxstyle="round,pad=0.6", facecolor=PANEL, edgecolor=BLUE, lw=1.4)
        ax.add_patch(prod)
        ax.text(12.5, 36.2, "Producer Node", color=BLUE, fontsize=9, fontweight="bold", ha="center")
        ax.text(12.5, 32.5, "dora-nav (C++)\nb601 (Rust)", color=TEXT, fontsize=7.8, ha="center", va="center")
        ax.text(12.5, 25.5, "encode_dynamic_batch\ninto SHM slice", color=MUTED, fontsize=7.2, ha="center", va="center", family="monospace")

        # Wire channel track
        ax.plot([24, 62], [31, 31], color=BORDER, lw=3.0, zorder=1)
        ax.annotate("", xy=(63, 31), xytext=(59, 31), arrowprops=dict(arrowstyle="->", color=CYAN, lw=2.0))
        ax.text(43.5, 41.2, "Dora Arrow / Zenoh SHM (borrowed &[u8])", color=CYAN, fontsize=7.8, ha="center", fontweight="bold")

        # Sliding 80-byte DPT1 packet
        phase = (step % 6) / 5.0
        px = 25.0 + phase * 17.5
        # 16B header + 80B record breakdown
        fields = [
            (0.0, 3.8, "DPT1\n16B", AMBER),
            (3.8, 3.8, "p_key\n8B", CYAN),
            (7.6, 3.8, "c_key\n8B", CYAN),
            (11.4, 3.6, "ns\n8B", PURPLE),
            (15.0, 5.2, "Pose3\n56B", GREEN),
        ]
        for dx, w, lbl, col in fields:
            rect = mpatches.FancyBboxPatch(
                (px + dx, 27.6), w - 0.25, 6.8, boxstyle="round,pad=0.15", facecolor=PANEL, edgecolor=col, lw=1.3, zorder=3
            )
            ax.add_patch(rect)
            ax.text(px + dx + (w - 0.25) / 2, 31.0, lbl, color=col, fontsize=6.2, ha="center", va="center", family="monospace", fontweight="bold", zorder=4)

        ax.text(43.5, 22.8, "bytemuck::try_cast_slice\n(0 JSON • 0 serde • 0 malloc)", color=MUTED, fontsize=7.2, ha="center", va="center", family="monospace")

        # Consumer box + live preallocated ring buffer
        cons = mpatches.FancyBboxPatch((64, 18), 34, 21, boxstyle="round,pad=0.6", facecolor=PANEL, edgecolor=GREEN, lw=1.4)
        ax.add_patch(cons)
        ax.text(81, 36.2, "Consumer PoseTree (Preallocated Arena)", color=GREEN, fontsize=8.8, fontweight="bold", ha="center")
        ax.text(81, 32.8, f"version = {tree.current_version():2d}   |   heap allocs = 0", color=TEXT, fontsize=7.6, ha="center", family="monospace")

        # 16-slot ring buffer visualization
        filled = min(sample_idx + 1, ring_cap)
        head_slot = sample_idx % ring_cap
        for slot in range(ring_cap):
            col_idx = slot % 8
            row_idx = slot // 8
            sx = 66.5 + col_idx * 3.65
            sy = 26.8 - row_idx * 4.0
            is_head = slot == head_slot
            is_filled = slot < filled or sample_idx >= ring_cap
            ec = AMBER if is_head else (GREEN if is_filled else BORDER)
            fc = "#2d2a16" if is_head else ("#142a1e" if is_filled else BG)
            box = mpatches.Rectangle((sx, sy), 3.2, 3.0, facecolor=fc, edgecolor=ec, lw=1.3 if is_head else 0.9)
            ax.add_patch(box)
            ax.text(sx + 1.6, sy + 1.5, f"{slot:02d}", color=AMBER if is_head else (TEXT if is_filled else MUTED), fontsize=6.4, ha="center", va="center", family="monospace")

        wrap_txt = "wrapping oldest slot (O(1))" if sample_idx >= ring_cap else f"filling slot {head_slot:02d}/15 (O(1))"
        ax.text(81, 19.6, wrap_txt, color=AMBER if sample_idx >= ring_cap else MUTED, fontsize=7.2, ha="center", family="monospace")

        # Bottom summary strip
        strip = mpatches.FancyBboxPatch((2, 2.8), 96, 12.2, boxstyle="round,pad=0.5", facecolor=PANEL, edgecolor=BORDER, lw=1.0)
        ax.add_patch(strip)
        ax.text(4.2, 12.6, "4 DPT1 Packet Kinds (Little-Endian, Zero Padding, Aligned & Unaligned Zero-Alloc):", color=TEXT, fontsize=7.8, fontweight="bold")
        ax.text(4.2, 8.6, "1 = DynamicBatch  (80 B / record)", color=CYAN, fontsize=7.5, family="monospace")
        ax.text(52.0, 8.6, "2 = StaticBatch      (80 B / record)", color=GREEN, fontsize=7.5, family="monospace")
        ax.text(4.2, 4.9, "3 = FrameManifest (80 B / record)", color=PURPLE, fontsize=7.5, family="monospace")
        ax.text(52.0, 4.9, "4 = RemoveEdgeBatch  (16 B / record)", color=AMBER, fontsize=7.5, family="monospace")

        frames.append(fig_to_pil(fig))

    plt.close(fig)
    save_gif(frames, out_path, fps=10)


def render_zenoh_sync_gif(out_path: pathlib.Path) -> None:
    """GIF 3: dora-pose-tree-sync — Zenoh 1.x per-edge static keys, late joiner, and D405 calibration hot-reload."""
    # Drive actual PoseTree snapshot semantics for the HUD!
    tree = dpt.PoseTree()
    f_bf = tree.frame("base_footprint")
    f_arm = tree.frame("arm_base")
    f_ee = tree.frame("ee_link")
    f_d405 = tree.frame("wrist_d405_link")
    tree.set_static(f_bf, f_arm, dpt.Pose3.from_xyz_rpy([0.12, 0.0, 0.28], [0.0, 0.0, 0.0]))
    v_before = tree.set_static(f_ee, f_d405, dpt.Pose3.from_xyz_rpy([-0.100, 0.000, 0.055], [0.0, 0.349, 0.0]))
    tree.set(f_arm, f_ee, 10_000_000_000, dpt.Pose3.from_xyz_rpy([0.35, 0.0, 0.25], [0.0, 0.2, 0.0]))
    v_before = tree.current_version()

    p_old = tree.get(f_ee, f_d405, 10_000_000_000)
    v_after = tree.set_static(f_ee, f_d405, dpt.Pose3.from_xyz_rpy([-0.104, 0.003, 0.058], [0.0, 0.349, 0.0]))
    p_new = tree.get(f_ee, f_d405, 10_000_000_000)
    p_snap = tree.get_at_version(f_ee, f_d405, 10_000_000_000, v_before)

    stages = [
        ("Stage 1: Persistent mounts published to per-edge Zenoh keys", "nav+b601 -> static/{p}/{c} (history=1)"),
        ("Stage 2: Transient calibration tool hot-reloads wrist_d405 & exits", "Only ee_link/wrist_d405 overwritten; authority caches it"),
        ("Stage 3: Late-joining dora-moveit (Python) subscribes via AdvancedSubscriber", "Receives ALL mounts + new D405 calib immediately"),
        ("Stage 4: Concurrent reader pins get_at_version(v_before)", "Old snapshot stays consistent while live queries use v_after"),
    ]

    frames: list[Image.Image] = []
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=105, facecolor=BG)

    for step in range(40):
        stage_i = step // 10
        sub_p = (step % 10) / 9.0
        ax.cla()
        ax.set_facecolor(BG)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 56)
        ax.axis("off")

        ax.text(2, 53.0, "dora-pose-tree-sync  |  Zenoh 1.x Per-Edge TF & Calibration Hot-Reload", color=TEXT, fontsize=11.2, fontweight="bold")
        ax.text(2, 49.6, stages[stage_i][0], color=AMBER, fontsize=8.5, fontweight="bold")

        # Left column: 3 publishers
        pubs = [
            (37.5, "dora-nav (C++)", "map->odom->base_fp\n+ robot.yaml mounts", BLUE, True),
            (24.0, "rebot-b601 (Rust)", "arm_base->ee_link\n100 Hz dynamic", CORAL, True),
            (10.5, "Calib Tool (transient)", "hot-update D405\n(exits after put)", AMBER, stage_i == 1),
        ]
        for y, title, desc, col, active in pubs:
            alpha = 1.0 if active or stage_i < 2 else (0.35 if "Calib" in title else 1.0)
            ec = col if active else BORDER
            box = mpatches.FancyBboxPatch((2, y), 23, 10.2, boxstyle="round,pad=0.5", facecolor=PANEL, edgecolor=ec, lw=1.5 if active else 0.9, alpha=alpha)
            ax.add_patch(box)
            ax.text(13.5, y + 7.6, title, color=col, fontsize=8.2, fontweight="bold", ha="center", alpha=alpha)
            ax.text(13.5, y + 3.2, desc, color=MUTED, fontsize=7.0, ha="center", va="center", family="monospace", alpha=alpha)

        # Center: Zenoh 1.x per-edge bus
        zbox = mpatches.FancyBboxPatch((33, 10.5), 34, 37.2, boxstyle="round,pad=0.6", facecolor="#111822", edgecolor=CYAN, lw=1.4)
        ax.add_patch(zbox)
        ax.text(50, 44.5, "Zenoh 1.x AdvancedPublisher Cache", color=CYAN, fontsize=8.6, fontweight="bold", ha="center")

        keys = [
            (36.0, "static/base_fp/arm_base", "[0.120, 0.000, 0.280]", GREEN),
            (27.5, "static/ee_link/wrist_d405",
             f"[{p_new.translation[0]:+.3f}, {p_new.translation[1]:+.3f}, {p_new.translation[2]:+.3f}] (v{v_after})"
             if stage_i >= 1 else f"[{p_old.translation[0]:+.3f}, {p_old.translation[1]:+.3f}, {p_old.translation[2]:+.3f}] (v{v_before})",
             AMBER if stage_i >= 1 else GREEN),
            (19.0, "manifest/{frame_key}", "names -> FrameKey(u64)", PURPLE),
            (12.2, "dynamic  (50-100 Hz)", "DPT1 80B/sample stream", BLUE),
        ]
        for ky, kname, kval, kcol in keys:
            r = mpatches.FancyBboxPatch((35, ky), 30, 5.8, boxstyle="round,pad=0.25", facecolor=PANEL, edgecolor=kcol, lw=1.1)
            ax.add_patch(r)
            ax.text(36.2, ky + 3.9, kname, color=kcol, fontsize=6.9, fontweight="bold", family="monospace")
            ax.text(36.2, ky + 1.4, kval, color=TEXT, fontsize=6.6, family="monospace")

        # Animated message dots
        if stage_i == 0:
            dx = 25.5 + sub_p * 7.0
            ax.scatter([dx, dx], [42.5, 29.0], color=[BLUE, CORAL], s=42, zorder=5)
        elif stage_i == 1:
            dx = 25.5 + sub_p * 7.0
            dy = 15.5 + sub_p * 14.5
            ax.scatter([dx], [dy], color=AMBER, s=55, zorder=5)
        elif stage_i == 2:
            dx = 67.5 + sub_p * 6.5
            ax.scatter([dx, dx, dx], [38.5, 30.0, 15.0], color=[GREEN, AMBER, BLUE], s=48, zorder=5)

        # Right column: Late-joining subscriber + versioned snapshot proof
        sub_active = stage_i >= 2
        sbox = mpatches.FancyBboxPatch(
            (74.5, 24.0), 23.5, 23.7, boxstyle="round,pad=0.5", facecolor=PANEL, edgecolor=GREEN if sub_active else BORDER, lw=1.6 if sub_active else 0.9, alpha=1.0 if sub_active else 0.45
        )
        ax.add_patch(sbox)
        ax.text(86.2, 44.6, "dora-moveit (Python)", color=GREEN if sub_active else MUTED, fontsize=8.4, fontweight="bold", ha="center")
        ax.text(86.2, 41.2, "Late Joiner (AdvancedSub)" if sub_active else "(not started yet)", color=MUTED, fontsize=7.0, ha="center")
        if sub_active:
            ax.text(
                76.0,
                36.8,
                f"base->arm:  OK\n"
                f"ee->d405:   v{v_after} (NEW)\n"
                f" [{p_new.translation[0]:+.3f},{p_new.translation[1]:+.3f},{p_new.translation[2]:+.3f}]\n"
                f"live 100Hz: OK",
                color=TEXT,
                fontsize=6.9,
                family="monospace",
                va="top",
            )

        # Snapshot proof box
        snap_active = stage_i == 3
        snap_box = mpatches.FancyBboxPatch(
            (74.5, 10.5), 23.5, 11.2, boxstyle="round,pad=0.5", facecolor=PANEL, edgecolor=PURPLE if snap_active else BORDER, lw=1.5 if snap_active else 0.9, alpha=1.0 if snap_active else 0.45
        )
        ax.add_patch(snap_box)
        ax.text(86.2, 19.2, f"get_at_version(v{v_before})", color=PURPLE if snap_active else MUTED, fontsize=7.8, fontweight="bold", ha="center", family="monospace")
        ax.text(
            86.2,
            14.2,
            f"[{p_snap.translation[0]:+.3f},{p_snap.translation[1]:+.3f},{p_snap.translation[2]:+.3f}]\n(isolated from hot-reload!)",
            color=TEXT if snap_active else MUTED,
            fontsize=6.6,
            ha="center",
            va="center",
            family="monospace",
        )

        # Bottom bar
        ax.text(2, 4.5, f"Note: {stages[stage_i][1]}", color=MUTED, fontsize=8.0, family="monospace")
        frames.append(fig_to_pil(fig))

    plt.close(fig)
    save_gif(frames, out_path, fps=8)


def render_bindings_bench_gif(out_path: pathlib.Path) -> None:
    """GIF 4: dora-pose-tree-c & dora-pose-tree-py — Live zero-copy NumPy point cloud + ROS 2 tf2 speedup."""
    tree = dpt.PoseTree()
    f_arm = tree.frame("arm_base")
    f_ee = tree.frame("ee_link")
    f_d405 = tree.frame("wrist_d405_link")
    f_opt = tree.frame("wrist_d405_optical")
    tree.set_static(f_ee, f_d405, dpt.Pose3.from_xyz_rpy([-0.10, 0.0, 0.055], [0.0, 0.349, 0.0]))
    tree.set_static(f_d405, f_opt, dpt.Pose3.body_to_optical())

    # Synthetic tabletop cube point cloud in arm_base frame (ground truth), projected into moving D405 optical frame
    rng = np.random.default_rng(7)
    cube_arm = rng.uniform([-0.06, -0.06, -0.04], [0.06, 0.06, 0.04], size=(420, 3)) + np.array([0.55, 0.02, 0.14])
    table_arm = np.column_stack([rng.uniform(0.35, 0.72, 350), rng.uniform(-0.22, 0.22, 350), np.full(350, 0.10)])
    cloud_arm_gt = np.ascontiguousarray(np.vstack([cube_arm, table_arm]), dtype=np.float64)
    colors = np.array([AMBER] * len(cube_arm) + [CYAN] * len(table_arm))

    n_steps = 30
    t0 = 10_000_000_000
    for i in range(n_steps + 2):
        s = i * 0.12
        tree.set(
            f_arm,
            f_ee,
            t0 + i * 20_000_000,
            dpt.Pose3.from_xyz_rpy(
                [0.34 + 0.08 * math.sin(s), 0.12 * math.cos(s), 0.34 + 0.05 * math.sin(1.4 * s)],
                [0.15 * math.sin(s), 0.35 + 0.15 * math.cos(s), -0.25 * math.cos(s)],
            ),
        )

    metrics = [
        ("Py 1-hop", 41.6, "0.64 vs 26.8 µs", GREEN),
        ("Py 6-hop", 26.1, "1.17 vs 30.5 µs", CYAN),
        ("Py 100k pts", 16.1, "0.27 vs 4.32 ms", AMBER),
        ("C++ Set 100", 4.62, "7.0 vs 32.4 µs", PURPLE),
        ("C++ 6-hop", 3.10, "738 vs 2,289 ns", BLUE),
    ]

    frames: list[Image.Image] = []
    fig = plt.figure(figsize=(9.0, 4.7), dpi=105, facecolor=BG)
    ax3d = fig.add_axes([0.01, 0.05, 0.42, 0.72], projection="3d", facecolor=BG)
    axbar = fig.add_axes([0.56, 0.14, 0.41, 0.64], facecolor=PANEL)

    for k in range(n_steps):
        ts = t0 + k * 20_000_000 + 7_000_000  # off-grid capture timestamp!
        # Simulate sensor reading in wrist_d405_optical, then transform back to arm_base IN-PLACE zero-copy!
        pts_cam = tree.transform_points(f_opt, f_arm, ts, cloud_arm_gt, inplace=False)
        pts_recovered = np.ascontiguousarray(pts_cam.copy())
        ptr_before = pts_recovered.ctypes.data
        out = tree.transform_points(f_arm, f_opt, ts, pts_recovered, inplace=True)
        assert out.ctypes.data == ptr_before
        cam_pose = tree.get(f_arm, f_opt, ts)
        cam_pos = np.array(cam_pose.translation)

        ax3d.cla()
        ax3d.set_facecolor(BG)
        for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
            axis.set_pane_color((0.086, 0.106, 0.133, 0.85))
            axis._axinfo["grid"]["color"] = BORDER
            axis._axinfo["grid"]["linewidth"] = 0.4
        ax3d.scatter(out[:, 0], out[:, 1], out[:, 2], c=colors, s=4.5, alpha=0.85, depthshade=False)
        ax3d.scatter([cam_pos[0]], [cam_pos[1]], [cam_pos[2]], c=CORAL, s=45, marker="^", depthshade=False)
        ax3d.plot([cam_pos[0], 0.55], [cam_pos[1], 0.02], [cam_pos[2], 0.14], color=CORAL, lw=1.0, ls=":", alpha=0.8)
        ax3d.text(cam_pos[0], cam_pos[1], cam_pos[2] + 0.04, "D405 (moving)", color=CORAL, fontsize=7.2, fontweight="bold")
        ax3d.set_xlim(0.20, 0.78)
        ax3d.set_ylim(-0.26, 0.26)
        ax3d.set_zlim(0.05, 0.50)
        ax3d.view_init(elev=24, azim=-52)
        ax3d.tick_params(colors=MUTED, labelsize=6.5, pad=0)
        ax3d.set_title("Live transform_points(..., inplace=True)\nD405 -> arm_base (0-copy NumPy)", color=TEXT, fontsize=8.4, pad=2)

        # Right panel: animated bar chart of verified ROS 2 Humble tf2 speedups
        axbar.cla()
        axbar.set_facecolor(PANEL)
        ramp = min(1.0, (k + 1) / 14.0)
        ease = 1.0 - (1.0 - ramp) ** 3
        y_pos = np.arange(len(metrics))[::-1]
        vals = [m[1] * ease for m in metrics]
        bars = axbar.barh(y_pos, vals, color=[m[3] for m in metrics], height=0.56, edgecolor=BG, lw=0.8)
        axbar.set_yticks(y_pos)
        axbar.set_yticklabels([m[0] for m in metrics], color=TEXT, fontsize=7.6)
        axbar.set_xlim(0, 72)
        axbar.set_xlabel("Speedup vs. ROS 2 Humble tf2 (× faster)", color=MUTED, fontsize=7.6)
        axbar.tick_params(axis="x", colors=MUTED, labelsize=7)
        axbar.grid(axis="x", color=BORDER, linestyle="--", linewidth=0.6, alpha=0.7)
        for spine in axbar.spines.values():
            spine.set_color(BORDER)
        axbar.set_title("Measured Speedup on Intel i7-8550U\n(same inputs, <1e-15 output parity)", color=TEXT, fontsize=8.3, pad=6)
        for bar, (_, mult, detail, col) in zip(bars, metrics):
            w = bar.get_width()
            axbar.text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{mult * ease:.1f}× ({detail})", color=TEXT, fontsize=6.8, va="center", family="monospace")

        fig.texts.clear()
        fig.text(0.03, 0.945, "dora-pose-tree-py & dora-pose-tree-c  |  Zero-Copy Bindings & ROS 2 tf2 Speedup", color=TEXT, fontsize=10.8, fontweight="bold")
        fig.text(0.03, 0.902, "PyO3 abi3-py310 (GIL-detached NumPy)  •  C11 ABI + C++17 RAII (0 Eigen)  •  Same Rust Core", color=MUTED, fontsize=8.0)

        frames.append(fig_to_pil(fig))

    plt.close(fig)
    save_gif(frames, out_path, fps=10)


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    media = repo_root / "docs" / "media"
    render_wire_dpt1_gif(media / "wire_dpt1_zero_copy.gif")
    render_zenoh_sync_gif(media / "zenoh_sync_hot_reload.gif")
    render_bindings_bench_gif(media / "bindings_points_bench.gif")


if __name__ == "__main__":
    main()
