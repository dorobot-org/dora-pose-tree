#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Animate 3D coordinate frames with glowing trails directly from dora-pose-tree.

Zero ROS 2 dependency. Supports three input modes:
  1. --demo          Built-in Tracer Mini + B601 + D415 + D405 scenario
  2. --dpt1-log PATH Replay length-prefixed (u32 LE) DPT1 binary packets
  3. --zenoh         Record live Zenoh 1.x dora/tf/<robot_id>/** (needs eclipse-zenoh)

Examples:
  python3 tools/tf_animator.py --demo -f map -o docs/media/tracer_b601_tf.gif --fps 20
  python3 tools/tf_animator.py --dpt1-log run.dpt1 -f odom --keep base_footprint arm_base ee_link -o tf.gif
  python3 tools/tf_animator.py --zenoh --robot-id tracer_b601 -d 10 -f map -o live.mp4 --fps 30
"""

from __future__ import annotations

import argparse
import io
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
import time
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image

import dora_pose_tree as dpt


BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
AXIS_COLORS = ("#ff5f56", "#3fb950", "#58a6ff")  # X=Red, Y=Green, Z=Blue
TRAIL_PALETTE = {
    "base_footprint": "#39c5cf",
    "arm_base": "#d2a8ff",
    "ee_link": "#f78166",
    "wrist_d405_optical": "#f0c674",
    "front_d415_optical": "#58a6ff",
}
DEFAULT_TRAIL_COLORS = ("#39c5cf", "#f0c674", "#f78166", "#d2a8ff", "#58a6ff", "#56d364")


def quat_to_rot(q: list[float] | tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def build_tracer_b601_demo(repo_root: pathlib.Path, duration_s: float) -> tuple[dpt.PoseTree, list[str], list[int]]:
    tree = dpt.PoseTree(max_frames=64, max_static_edges=64, max_dynamic_edges=16, max_samples_per_edge=1024)
    robot_yaml = repo_root / "examples" / "tracer_b601" / "robot.yaml"
    frames_yaml = repo_root / "examples" / "tracer_b601" / "frames.yaml"
    tree.load_dora_nav_robot_yaml(str(robot_yaml))
    tree.load_frames_yaml(str(frames_yaml))

    f_map = tree.frame("map")
    f_odom = tree.frame("odom")
    f_bf = tree.frame("base_footprint")
    f_arm = tree.frame("arm_base")
    f_ee = tree.frame("ee_link")

    t0_ns = 10_000_000_000
    # 50 Hz base + 100 Hz arm over duration_s
    n_base = int(duration_s * 50) + 2
    for i in range(n_base):
        s = i * 0.02
        t_ns = t0_ns + i * 20_000_000
        # Gentle arc driving toward a tabletop grasp point
        theta = 0.55 * math.sin(0.55 * s)
        x = 0.28 * s
        y = 0.22 * math.sin(0.85 * s)
        tree.set(f_map, f_odom, t_ns, dpt.Pose3.from_xyz_rpy([0.02 * math.sin(s), 0.01 * math.cos(s), 0.0], [0.0, 0.0, 0.02 * math.sin(0.5 * s)]))
        tree.set(f_odom, f_bf, t_ns, dpt.Pose3.from_xyz_rpy([x, y, 0.0], [0.0, 0.0, theta]))

    n_arm = int(duration_s * 100) + 2
    for i in range(n_arm):
        s = i * 0.01
        t_ns = t0_ns + i * 10_000_000
        # B601 reaching sweep + wrist pitch/roll
        ax = 0.34 + 0.14 * math.sin(1.25 * s)
        ay = 0.16 * math.cos(1.1 * s)
        az = 0.30 + 0.12 * math.sin(1.6 * s + 0.5)
        roll = 0.25 * math.sin(1.5 * s)
        pitch = 0.35 + 0.25 * math.cos(1.1 * s)
        yaw = 0.45 * math.sin(0.9 * s)
        tree.set(f_arm, f_ee, t_ns, dpt.Pose3.from_xyz_rpy([ax, ay, az], [roll, pitch, yaw]))

    frames = [
        "map",
        "odom",
        "base_footprint",
        "front_d415_optical",
        "arm_base",
        "ee_link",
        "wrist_d405_optical",
    ]
    return tree, frames, [t0_ns, t0_ns + int(duration_s * 1_000_000_000)]


def load_dpt1_log(path: pathlib.Path) -> tuple[dpt.PoseTree, list[str], list[int]]:
    data = path.read_bytes()
    tree = dpt.PoseTree()
    offset = 0
    min_ts: int | None = None
    max_ts: int | None = None
    frame_names: list[str] = []
    seen: set[str] = set()

    while offset + 4 <= len(data):
        (pkt_len,) = struct.unpack_from("<I", data, offset)
        offset += 4
        pkt = data[offset : offset + pkt_len]
        offset += pkt_len
        if len(pkt) < 16 or pkt[:4] != b"DPT1":
            continue
        _magic, _ver, kind, count, _res = struct.unpack_from("<4sHHII", pkt, 0)
        if kind == 1:  # DynamicBatch
            for idx in range(count):
                rec_off = 16 + idx * 80
                _pk, _ck, stamp_ns = struct.unpack_from("<QQq", pkt, rec_off)
                min_ts = stamp_ns if min_ts is None else min(min_ts, stamp_ns)
                max_ts = stamp_ns if max_ts is None else max(max_ts, stamp_ns)
        elif kind == 3:  # FrameManifest
            for idx in range(count):
                rec_off = 16 + idx * 80
                _k, nlen, _r = struct.unpack_from("<QII", pkt, rec_off)
                name = pkt[rec_off + 16 : rec_off + 16 + nlen].decode("utf-8", errors="ignore")
                if name and name not in seen:
                    seen.add(name)
                    frame_names.append(name)
        tree.apply_wire_bytes(pkt)

    if min_ts is None or max_ts is None:
        raise SystemExit(f"No dynamic samples found in DPT1 log: {path}")
    return tree, frame_names, [min_ts, max_ts]


def record_zenoh(robot_id: str, duration_s: float, connect: list[str]) -> tuple[dpt.PoseTree, list[str], list[int]]:
    try:
        import zenoh  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "Live --zenoh recording requires the optional 'eclipse-zenoh' Python package "
            "(pip install eclipse-zenoh)."
        ) from exc

    cfg = zenoh.Config()
    if connect:
        import json

        cfg.insert_json5("connect/endpoints", json.dumps(connect))
    session = zenoh.open(cfg)
    tree = dpt.PoseTree()
    frame_names: list[str] = []
    seen: set[str] = set()
    ts_bounds: list[int | None] = [None, None]

    def on_sample(sample) -> None:
        pkt = bytes(sample.payload)
        if len(pkt) < 16 or pkt[:4] != b"DPT1":
            return
        _magic, _ver, kind, count, _res = struct.unpack_from("<4sHHII", pkt, 0)
        if kind == 1:
            for idx in range(count):
                _pk, _ck, stamp_ns = struct.unpack_from("<QQq", pkt, 16 + idx * 80)
                ts_bounds[0] = stamp_ns if ts_bounds[0] is None else min(ts_bounds[0], stamp_ns)
                ts_bounds[1] = stamp_ns if ts_bounds[1] is None else max(ts_bounds[1], stamp_ns)
        elif kind == 3:
            for idx in range(count):
                rec_off = 16 + idx * 80
                _k, nlen, _r = struct.unpack_from("<QII", pkt, rec_off)
                name = pkt[rec_off + 16 : rec_off + 16 + nlen].decode("utf-8", errors="ignore")
                if name and name not in seen:
                    seen.add(name)
                    frame_names.append(name)
        try:
            tree.apply_wire_bytes(pkt)
        except ValueError:
            pass

    sub = session.declare_subscriber(f"dora/tf/{robot_id}/**", on_sample)
    time.sleep(duration_s)
    sub.undeclare()
    session.close()
    if ts_bounds[0] is None or ts_bounds[1] is None:
        raise SystemExit(f"No dynamic TF samples received on dora/tf/{robot_id}/** within {duration_s}s.")
    return tree, frame_names, [ts_bounds[0], ts_bounds[1]]


def draw_frustum(ax, origin: np.ndarray, rot: np.ndarray, depth: float, fov_x: float, fov_y: float, color: str) -> None:
    dx = depth * math.tan(fov_x * 0.5)
    dy = depth * math.tan(fov_y * 0.5)
    # Optical frame: +Z forward, +X right, +Y down
    corners_local = np.array(
        [
            [-dx, -dy, depth],
            [dx, -dy, depth],
            [dx, dy, depth],
            [-dx, dy, depth],
        ],
        dtype=np.float64,
    )
    corners = (corners_local @ rot.T) + origin
    segs = [
        [origin, corners[0]],
        [origin, corners[1]],
        [origin, corners[2]],
        [origin, corners[3]],
        [corners[0], corners[1]],
        [corners[1], corners[2]],
        [corners[2], corners[3]],
        [corners[3], corners[0]],
    ]
    ax.add_collection3d(Line3DCollection(segs, colors=color, linewidths=0.9, alpha=0.65))


def render_animation(
    tree: dpt.PoseTree,
    fixed_frame: str,
    frames: list[str],
    t_range_ns: list[int],
    output_path: pathlib.Path,
    fps: int,
    duration_override: float | None = None,
    trail_steps: int = 32,
) -> None:
    fixed_id = tree.find_frame(fixed_frame)
    if fixed_id is None:
        raise SystemExit(f"Fixed frame '{fixed_frame}' not found in PoseTree.")

    keep_pairs: list[tuple[str, dpt.FrameId]] = []
    for name in frames:
        fid = tree.find_frame(name)
        if fid is not None:
            keep_pairs.append((name, fid))

    t_start, t_end = t_range_ns
    span_s = max((t_end - t_start) / 1e9, 0.1)
    play_s = duration_override if duration_override is not None else span_s
    n_frames = max(int(round(play_s * fps)), 2)
    sample_times = [
        t_start + int((t_end - t_start) * (k / (n_frames - 1)))
        for k in range(n_frames)
    ]

    # Pre-sample all poses via dora_pose_tree.PoseTree.get (SLERP interpolated)
    trajs: dict[str, list[tuple[np.ndarray, np.ndarray] | None]] = {name: [] for name, _ in keep_pairs}
    all_pts: list[np.ndarray] = []
    for ts in sample_times:
        for name, fid in keep_pairs:
            try:
                p = tree.get(fixed_id, fid, ts, mode="interpolate", max_extrapolation_ns=25_000_000)
                pos = np.array(p.translation, dtype=np.float64)
                rot = quat_to_rot(p.rotation)
                trajs[name].append((pos, rot))
                all_pts.append(pos)
            except ValueError:
                trajs[name].append(None)

    pts_arr = np.vstack(all_pts) if all_pts else np.zeros((1, 3))
    mins = pts_arr.min(axis=0) - np.array([0.22, 0.28, 0.05])
    maxs = pts_arr.max(axis=0) + np.array([0.32, 0.28, 0.25])
    mins[2] = min(mins[2], 0.0)
    span = float(np.max(maxs - mins))
    mid = 0.5 * (mins + maxs)

    # Known kinematic links for subtle skeleton lines
    skeleton_pairs = [
        ("map", "odom"),
        ("odom", "base_footprint"),
        ("base_footprint", "arm_base"),
        ("base_footprint", "front_d415_optical"),
        ("arm_base", "ee_link"),
        ("ee_link", "wrist_d405_optical"),
    ]
    present = {name for name, _ in keep_pairs}
    active_links = [(a, b) for a, b in skeleton_pairs if a in present and b in present]

    fig = plt.figure(figsize=(8.4, 4.9), dpi=96, facecolor=BG)
    ax = fig.add_axes([0.02, 0.06, 0.68, 0.84], projection="3d", facecolor=BG)

    pil_frames: list[Image.Image] = []
    for k, ts in enumerate(sample_times):
        ax.cla()
        ax.set_facecolor(BG)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((0.086, 0.106, 0.133, 0.85))
            axis._axinfo["grid"]["color"] = GRID
            axis._axinfo["grid"]["linewidth"] = 0.5

        ax.set_xlim(mid[0] - 0.52 * span, mid[0] + 0.52 * span)
        ax.set_ylim(mid[1] - 0.52 * span, mid[1] + 0.52 * span)
        ax.set_zlim(0.0, max(maxs[2], 1.05))
        ax.view_init(elev=24, azim=-52)
        ax.tick_params(colors=MUTED, labelsize=7.5, pad=1)
        ax.set_xlabel("X (m)", color=MUTED, fontsize=8, labelpad=2)
        ax.set_ylabel("Y (m)", color=MUTED, fontsize=8, labelpad=2)
        ax.set_zlabel("Z (m)", color=MUTED, fontsize=8, labelpad=2)

        # Draw floor grid accent
        gx = np.linspace(mid[0] - 0.5 * span, mid[0] + 0.5 * span, 7)
        gy = np.linspace(mid[1] - 0.5 * span, mid[1] + 0.5 * span, 7)
        for x in gx:
            ax.plot([x, x], [gy[0], gy[-1]], [0.0, 0.0], color=GRID, lw=0.45, alpha=0.45)
        for y in gy:
            ax.plot([gx[0], gx[-1]], [y, y], [0.0, 0.0], color=GRID, lw=0.45, alpha=0.45)

        # Draw skeleton connections
        for a, b in active_links:
            pa = trajs[a][k]
            pb = trajs[b][k]
            if pa is not None and pb is not None:
                ax.plot(
                    [pa[0][0], pb[0][0]],
                    [pa[0][1], pb[0][1]],
                    [pa[0][2], pb[0][2]],
                    color="#6e7681",
                    lw=1.3,
                    ls="--",
                    alpha=0.75,
                )

        # Draw trails + RGB XYZ triads + camera frustums
        for idx, (name, _fid) in enumerate(keep_pairs):
            cur = trajs[name][k]
            if cur is None:
                continue
            pos, rot = cur
            tcolor = TRAIL_PALETTE.get(name, DEFAULT_TRAIL_COLORS[idx % len(DEFAULT_TRAIL_COLORS)])

            # Fading trail for moving frames
            if name != fixed_frame and k > 1:
                start_k = max(0, k - trail_steps)
                pts = [trajs[name][j][0] for j in range(start_k, k + 1) if trajs[name][j] is not None]
                if len(pts) >= 2:
                    arr = np.array(pts)
                    segs = [[arr[j], arr[j + 1]] for j in range(len(arr) - 1)]
                    alphas = np.linspace(0.12, 0.92, len(segs))
                    rgba = [matplotlib.colors.to_rgba(tcolor, a) for a in alphas]
                    ax.add_collection3d(Line3DCollection(segs, colors=rgba, linewidths=2.0))

            # Triad length scaled by frame role
            axis_len = 0.14 if name in ("map", "base_footprint", "arm_base") else 0.095
            for a_i in range(3):
                tip = pos + rot[:, a_i] * axis_len
                ax.plot(
                    [pos[0], tip[0]],
                    [pos[1], tip[1]],
                    [pos[2], tip[2]],
                    color=AXIS_COLORS[a_i],
                    lw=2.1 if name != "odom" else 1.4,
                )
            ax.scatter([pos[0]], [pos[1]], [pos[2]], color=tcolor, s=18, depthshade=False)

            if name == "wrist_d405_optical":
                draw_frustum(ax, pos, rot, depth=0.18, fov_x=math.radians(65), fov_y=math.radians(45), color="#f0c674")
            elif name == "front_d415_optical":
                draw_frustum(ax, pos, rot, depth=0.38, fov_x=math.radians(58), fov_y=math.radians(38), color="#58a6ff")

            short_lbl = name.replace("_optical", "_opt").replace("base_footprint", "base_fp")
            if name in ("map", "base_footprint", "arm_base", "ee_link", "wrist_d405_optical", "front_d415_optical"):
                z_off = -0.065 if name == "ee_link" else 0.052
                ax.text(pos[0], pos[1], pos[2] + z_off, short_lbl, color=tcolor, fontsize=7.5, fontweight="bold")

        # Title + Right-side live telemetry HUD
        fig.texts.clear()
        fig.text(
            0.03,
            0.94,
            "dora-pose-tree  |  Tracer Mini + ReBot B601 Live SE(3) Transform Tree",
            color=TEXT,
            fontsize=11.5,
            fontweight="bold",
        )
        fig.text(
            0.03,
            0.90,
            f"Fixed frame: {fixed_frame}   |   SLERP + Linear   |   0 heap allocs on hot path",
            color=MUTED,
            fontsize=8.3,
        )

        # Right telemetry panel
        rel_s = (ts - t_start) / 1e9
        hud_lines = [
            f"t = {rel_s:5.2f} s  ({ts} ns)",
            f"version = {tree.current_version()}",
            f"frames  = {len(keep_pairs)} active",
            "",
            "Live Queries (map -> *):",
        ]
        for qname in ("base_footprint", "ee_link", "wrist_d405_optical", "front_d415_optical"):
            if qname in trajs and trajs[qname][k] is not None:
                p = trajs[qname][k][0]
                lbl = qname.replace("_optical", "_opt").replace("base_footprint", "base_fp")
                hud_lines.append(f"  {lbl:<14}")
                hud_lines.append(f"   [{p[0]:+.2f}, {p[1]:+.2f}, {p[2]:+.2f}] m")
        hud_lines += [
            "",
            "Triad Axes:",
            "  R=+X  G=+Y  B=+Z",
            "Cameras:",
            "  D415: mast eye-to-hand",
            "  D405: dorsal wrist",
        ]
        fig.text(
            0.715,
            0.84,
            "\n".join(hud_lines),
            color=TEXT,
            fontsize=8.0,
            family="monospace",
            va="top",
            bbox=dict(boxstyle="round,pad=0.6", facecolor=PANEL, edgecolor=GRID, linewidth=1.0),
        )

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG)
        buf.seek(0)
        pil_frames.append(Image.open(buf).convert("RGB").copy())
        buf.close()

    plt.close(fig)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".gif":
        # Quantize with adaptive palette for crisp small GitHub-friendly GIF
        quantized = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in pil_frames]
        quantized[0].save(
            output_path,
            save_all=True,
            append_images=quantized[1:],
            duration=int(round(1000 / fps)),
            loop=0,
            optimize=True,
        )
    elif output_path.suffix.lower() == ".mp4":
        with tempfile.TemporaryDirectory() as tmpd:
            tmp = pathlib.Path(tmpd)
            for i, im in enumerate(pil_frames):
                im.save(tmp / f"frame_{i:04d}.png")
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-framerate",
                    str(fps),
                    "-i",
                    str(tmp / "frame_%04d.png"),
                    "-pix_fmt",
                    "yuv420p",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "20",
                    str(output_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    else:
        raise SystemExit(f"Unsupported output extension '{output_path.suffix}' (use .gif or .mp4)")

    size_kb = output_path.stat().st_size / 1024.0
    print(f"Wrote {output_path} ({len(pil_frames)} frames @ {fps} fps, {size_kb:.1f} KiB)")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render 3D TF triad + trail animations from dora-pose-tree.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", action="store_true", help="Run built-in Tracer Mini + B601 + D415 + D405 demo")
    src.add_argument("--dpt1-log", type=pathlib.Path, help="Replay length-prefixed (u32 LE) DPT1 binary file")
    src.add_argument("--zenoh", action="store_true", help="Record live Zenoh 1.x dora/tf/<robot_id>/** stream")
    parser.add_argument("-d", "--duration", type=float, default=4.0, help="Duration in seconds (default: 4.0)")
    parser.add_argument("-f", "--fixed-frame", default="map", help="Fixed root frame for rendering (default: map)")
    parser.add_argument("--keep", nargs="+", default=None, help="Subset of frame names to render")
    parser.add_argument("--fps", type=int, default=16, help="Output frame rate (default: 16)")
    parser.add_argument("--robot-id", default="tracer_b601", help="Robot ID for --zenoh mode")
    parser.add_argument("--connect", action="append", default=[], help="Zenoh connect endpoint(s)")
    parser.add_argument("-o", "--output", type=pathlib.Path, required=True, help="Output .gif or .mp4 path")
    args = parser.parse_args(list(argv) if argv is not None else None)

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    if args.demo:
        tree, frames, t_range = build_tracer_b601_demo(repo_root, args.duration)
    elif args.dpt1_log is not None:
        tree, frames, t_range = load_dpt1_log(args.dpt1_log)
    else:
        tree, frames, t_range = record_zenoh(args.robot_id, args.duration, args.connect)

    if args.keep:
        frames = [args.fixed_frame] + [f for f in args.keep if f != args.fixed_frame]

    render_animation(tree, args.fixed_frame, frames, t_range, args.output, fps=args.fps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
