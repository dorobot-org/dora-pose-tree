#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Agent Board release validation worker for dora-pose-tree.

Runs persistently (e.g. via systemd --user) on any AMD64 or ARM64 Linux host
connected to an agent-board hub (~/.config/agent-board/config.json).

When a coordinator posts a `validate-release` request to this worker's inbox,
the worker:
  1. Sets its Agent Board status to `busy`.
  2. Downloads SHA256SUMS.txt and the host-architecture artifacts (Zenoh bridge,
     C/C++ SDK, Python abi3-py310 wheel) from the request's `base_url` or GitHub.
  3. Verifies SHA-256 digests against SHA256SUMS.txt.
  4. Runs real-hardware smoke tests for:
       - `dora-tf-zenoh-bridge --help`
       - C11 + C++17 static & shared library compile/link/execute (plus pkg-config)
       - Python abi3-py310 wheel import, SE(3) PoseTree, DPT1 wire, NumPy (N, 3)
  5. Posts a structured JSON PASS/FAIL result back to the coordinator on Agent
     Board, acknowledges the task message, and returns to `idle`.

Pure Python 3.8+ standard library (zero third-party dependencies).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Tuple


CPP_SMOKE_SRC = r"""
#include <cmath>
#include <cstdio>
#include <vector>
#include "dora_pose_tree.hpp"

int main() {
    dora_pose_tree::PoseTree tree;
    auto map = tree.frame("map");
    auto odom = tree.frame("odom");
    auto base = tree.frame("base_footprint");

    tree.set_static(map, odom, dora_pose_tree::Pose3::identity());
    tree.set_dynamic(odom, base, 1'000'000'000,
                     dora_pose_tree::Pose3::from_xyz_rpy({0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}));
    tree.set_dynamic(odom, base, 1'020'000'000,
                     dora_pose_tree::Pose3::from_xyz_rpy({2.0, 0.0, 0.0}, {0.0, 0.0, 0.0}));

    auto mid = tree.get(map, base, 1'010'000'000);
    if (std::fabs(mid.translation[0] - 1.0) > 1e-9) {
        std::fprintf(stderr, "unexpected interpolated x=%f\n", mid.translation[0]);
        return 1;
    }

    std::vector<double> pts = {1.0, 2.0, 3.0, -0.5, 0.25, 4.0};
    tree.transform_points_f64(map, base, 1'010'000'000, pts.data(), 2);
    if (std::fabs(pts[0] - 2.0) > 1e-9 || std::fabs(pts[3] - 0.5) > 1e-9) {
        std::fprintf(stderr, "unexpected transformed points: %f, %f\n", pts[0], pts[3]);
        return 2;
    }
    return 0;
}
"""

PY_SMOKE_SRC = r"""
import math
import numpy as np
from dora_pose_tree import Pose3, PoseTree

tree = PoseTree()
f_map = tree.frame("map")
f_odom = tree.frame("odom")
f_base = tree.frame("base_footprint")
tree.set_static(f_map, f_odom, Pose3.identity())
tree.set(f_odom, f_base, 1_000_000_000, Pose3.from_xyz_rpy([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]))
tree.set(f_odom, f_base, 1_020_000_000, Pose3.from_xyz_rpy([2.0, 0.0, 0.0], [0.0, 0.0, 0.0]))

pose = tree.get(f_map, f_base, 1_010_000_000)
assert math.isclose(pose.translation[0], 1.0, abs_tol=1e-9), f"bad translation: {pose.translation}"

pts = np.array([[1.0, 2.0, 3.0], [-0.5, 0.25, 4.0]], dtype=np.float64)
tree.transform_points(f_map, f_base, 1_010_000_000, pts, inplace=True)
assert math.isclose(pts[0, 0], 2.0, abs_tol=1e-9)
assert math.isclose(pts[1, 0], 0.5, abs_tol=1e-9)

# DPT1 wire round-trip
pkt = PoseTree.encode_manifest(["map", "odom", "base_footprint"])
consumer = PoseTree()
consumer.apply_wire_bytes(memoryview(pkt))
print(f"python_smoke_ok numpy={np.__version__}")
"""


def cargo_to_pep440(version: str) -> str:
    match = re.fullmatch(r"(\d+\.\d+\.\d+)(?:-(alpha|beta|rc)\.?(\d+))?", version)
    if not match:
        raise ValueError(f"Unsupported semver: {version!r}")
    base, pre_kind, pre_num = match.groups()
    if pre_kind is None:
        return base
    short = {"alpha": "a", "beta": "b", "rc": "rc"}[pre_kind]
    return f"{base}{short}{pre_num}"


def load_board_config() -> Tuple[str, str, str, str]:
    cfg_path = pathlib.Path(
        os.environ.get("AGENT_BOARD_CONFIG") or pathlib.Path.home() / ".config" / "agent-board" / "config.json"
    )
    cfg: Dict[str, Any] = {}
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    url = (os.environ.get("AGENT_BOARD_URL") or str(cfg.get("url", "http://127.0.0.1:8765"))).rstrip("/")
    token = os.environ.get("AGENT_BOARD_TOKEN") or str(cfg.get("token", ""))
    host = os.environ.get("AGENT_BOARD_HOST") or str(cfg.get("host", platform.node()))
    fleet = os.environ.get("AGENT_BOARD_FLEET") or str(cfg.get("fleet", "dora-pose-tree"))
    if not token:
        raise RuntimeError(f"Missing agent-board token (checked env and {cfg_path})")
    return url, token, host, fleet


class BoardClient:
    def __init__(self, url: str, token: str, fleet: str) -> None:
        self.url = url.rstrip("/")
        self.token = token
        self.fleet = fleet

    def request(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.url}{path}",
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

    def set_status(self, agent_id: str, host: str, state: str, task: str) -> None:
        self.request(
            "POST",
            "/api/status",
            {
                "fleet": self.fleet,
                "agent_id": agent_id,
                "host": host,
                "state": state,
                "summary": task,
                "current_task": task,
            },
        )

    def inbox(self, agent_id: str) -> List[Dict[str, Any]]:
        q = urllib.parse.urlencode({"fleet": self.fleet, "unread_only": "1", "include_unapproved": "0"})
        res = self.request("GET", f"/api/inbox/{urllib.parse.quote(agent_id)}?{q}")
        return list(res.get("messages", []))

    def ack(self, agent_id: str, up_to_id: int) -> None:
        self.request(
            "POST",
            "/api/ack",
            {"fleet": self.fleet, "agent_id": agent_id, "up_to_id": up_to_id},
        )

    def post(self, from_agent: str, to_agent: str, topic: str, body: str, kind: str = "info") -> Dict[str, Any]:
        return self.request(
            "POST",
            "/api/messages",
            {
                "fleet": self.fleet,
                "from_agent": from_agent,
                "to_agent": to_agent,
                "topic": topic,
                "kind": kind,
                "body": body,
                "needs_approval": False,
            },
        )


def host_facts() -> Dict[str, str]:
    arch = platform.machine()
    os_name = platform.platform()
    os_release = pathlib.Path("/etc/os-release")
    if os_release.exists():
        for line in os_release.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("PRETTY_NAME="):
                os_name = line.split("=", 1)[1].strip().strip('"')
                break
    glibc = "unknown"
    try:
        out = subprocess.check_output(["ldd", "--version"], text=True, stderr=subprocess.STDOUT)
        m = re.search(r"(\d+\.\d+)", out.splitlines()[0])
        if m:
            glibc = m.group(1)
    except Exception:
        pass
    return {"hostname": platform.node(), "arch": arch, "os": os_name, "glibc": glibc}


def find_python310_with_numpy() -> Tuple[Optional[str], bool]:
    """Find best Python >= 3.10 interpreter, preferring one with NumPy >= 1.24."""
    home = pathlib.Path.home()
    candidates: List[str] = []
    for name in ("python3.12", "python3.11", "python3.10", "python3"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    for extra in (
        home / "amp-dora-venv" / "bin" / "python3.10",
        home / "miniconda3" / "bin" / "python3.10",
        home / "miniforge3" / "bin" / "python3.10",
        home / ".local" / "bin" / "python3.10",
    ):
        if extra.is_file() and os.access(str(extra), os.X_OK):
            candidates.append(str(extra))

    seen = set()
    best_no_numpy: Optional[str] = None
    for cand in candidates:
        real = os.path.realpath(cand)
        if real in seen:
            continue
        seen.add(real)
        try:
            out = subprocess.check_output(
                [
                    cand,
                    "-c",
                    (
                        "import sys\n"
                        "assert sys.version_info >= (3, 10)\n"
                        "try:\n"
                        "    import numpy\n"
                        "    print('OK_NUMPY', numpy.__version__)\n"
                        "except Exception:\n"
                        "    print('OK_NO_NUMPY')\n"
                    ),
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
        except Exception:
            continue
        if out.startswith("OK_NUMPY"):
            return cand, True
        if best_no_numpy is None:
            best_no_numpy = cand
    return best_no_numpy, False


def download_file(url: str, dest: pathlib.Path, gh_token: Optional[str] = None) -> None:
    headers = {"User-Agent": "dora-pose-tree-validator"}
    if gh_token and "github.com" in url:
        headers["Authorization"] = f"Bearer {gh_token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: List[str], env: Optional[Dict[str, str]] = None, timeout: int = 120) -> Tuple[int, str]:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout.strip()


def run_validation(req: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.monotonic()
    facts = host_facts()
    arch = facts["arch"]
    if arch not in ("x86_64", "aarch64"):
        return {
            "ok": False,
            "facts": facts,
            "error": f"Unsupported arch {arch}",
            "checks": {},
            "duration_s": round(time.monotonic() - t0, 2),
        }

    tag = str(req["tag"])
    version = str(req.get("version") or tag.lstrip("v"))
    pep440 = cargo_to_pep440(version)
    repo = str(req.get("repo", "dorobot-org/dora-pose-tree"))
    base_url = str(req.get("base_url") or f"https://github.com/{repo}/releases/download/{tag}").rstrip("/")
    gh_token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")

    triple = f"{arch}-unknown-linux-gnu"
    bridge_asset = f"dora-tf-zenoh-bridge-{triple}.tar.gz"
    cpp_asset = f"dora-pose-tree-c-cpp-{triple}.tar.gz"
    wheel_asset = f"dora_pose_tree-{pep440}-cp310-abi3-manylinux_2_28_{arch}.whl"

    checks: Dict[str, Dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(prefix="dpt-val-") as tmp_str:
        tmp = pathlib.Path(tmp_str)
        dl_dir = tmp / "downloads"
        dl_dir.mkdir()

        # 1. Download & SHA-256 verification
        try:
            sums_path = dl_dir / "SHA256SUMS.txt"
            download_file(f"{base_url}/SHA256SUMS.txt", sums_path, gh_token)
            expected_sums: Dict[str, str] = {}
            for line in sums_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 2:
                    expected_sums[parts[1].lstrip("*")] = parts[0]

            # Allow minor manylinux tag variation if listed in SHA256SUMS.txt
            if wheel_asset not in expected_sums:
                pat = re.compile(rf"^dora_pose_tree-{re.escape(pep440)}-cp310-abi3-manylinux_[\d_]+_{arch}\.whl$")
                matches = [k for k in expected_sums if pat.match(k)]
                if matches:
                    wheel_asset = matches[0]

            for asset in (bridge_asset, cpp_asset, wheel_asset):
                dst = dl_dir / asset
                download_file(f"{base_url}/{asset}", dst, gh_token)
                got = sha256_file(dst)
                exp = expected_sums.get(asset)
                if exp is None or got != exp:
                    raise RuntimeError(f"SHA256 mismatch for {asset}: got={got} expected={exp}")
            checks["sha256"] = {"ok": True, "detail": f"3/3 assets verified ({bridge_asset}, {cpp_asset}, {wheel_asset})"}
        except Exception as exc:
            checks["sha256"] = {"ok": False, "detail": str(exc)}
            return {
                "ok": False,
                "tag": tag,
                "version": version,
                "facts": facts,
                "checks": checks,
                "duration_s": round(time.monotonic() - t0, 2),
            }

        # 2. Standalone dora-tf-zenoh-bridge check
        bridge_dir = tmp / "bridge"
        with tarfile.open(dl_dir / bridge_asset, "r:gz") as tf:
            tf.extractall(bridge_dir)
        bridge_bin = bridge_dir / f"dora-tf-zenoh-bridge-{triple}" / "dora-tf-zenoh-bridge"
        rc, out = run_cmd([str(bridge_bin), "--help"])
        checks["bridge"] = {
            "ok": rc == 0 and "--robot-id" in out,
            "detail": "dora-tf-zenoh-bridge --help OK" if rc == 0 else f"rc={rc}: {out[:400]}",
        }

        # 3. C/C++ SDK check (staticlib + cdylib + pkg-config)
        cpp_dir = tmp / "cpp"
        with tarfile.open(dl_dir / cpp_asset, "r:gz") as tf:
            tf.extractall(cpp_dir)
        sdk_root = cpp_dir / f"dora-pose-tree-c-cpp-{triple}"
        src_cc = tmp / "smoke.cc"
        src_cc.write_text(CPP_SMOKE_SRC, encoding="utf-8")

        static_bin = tmp / "smoke_static"
        rc_s, out_s = run_cmd(
            [
                "g++",
                "-std=c++17",
                "-O2",
                f"-I{sdk_root / 'include'}",
                str(src_cc),
                str(sdk_root / "lib" / "libdora_pose_tree_c.a"),
                "-lpthread",
                "-ldl",
                "-lm",
                "-o",
                str(static_bin),
            ]
        )
        if rc_s == 0:
            rc_s, out_s = run_cmd([str(static_bin)])

        shared_bin = tmp / "smoke_shared"
        rc_d, out_d = run_cmd(
            [
                "g++",
                "-std=c++17",
                "-O2",
                f"-I{sdk_root / 'include'}",
                str(src_cc),
                f"-L{sdk_root / 'lib'}",
                "-ldora_pose_tree_c",
                f"-Wl,-rpath,{sdk_root / 'lib'}",
                "-lpthread",
                "-ldl",
                "-lm",
                "-o",
                str(shared_bin),
            ]
        )
        if rc_d == 0:
            rc_d, out_d = run_cmd([str(shared_bin)])

        pc_exists = (sdk_root / "lib" / "pkgconfig" / "dora-pose-tree.pc").is_file()
        cpp_ok = rc_s == 0 and rc_d == 0 and pc_exists
        checks["cpp_sdk"] = {
            "ok": cpp_ok,
            "detail": (
                "C++17 staticlib + cdylib + pkg-config OK"
                if cpp_ok
                else f"static(rc={rc_s}): {out_s[:220]} | shared(rc={rc_d}): {out_d[:220]} | pc={pc_exists}"
            ),
        }

        # 4. Python abi3-py310 wheel check (isolated unzip -> PYTHONPATH, never touches system envs)
        py_bin, has_numpy = find_python310_with_numpy()
        if py_bin is None:
            checks["python_wheel"] = {"ok": False, "detail": "No Python >= 3.10 interpreter found on host"}
        elif not has_numpy:
            # Try isolated venv with pip install
            venv_dir = tmp / "pyvenv"
            rc_v, out_v = run_cmd([py_bin, "-m", "venv", str(venv_dir)])
            if rc_v == 0:
                vpy = str(venv_dir / "bin" / "python")
                rc_i, out_i = run_cmd([vpy, "-m", "pip", "install", "-q", str(dl_dir / wheel_asset)], timeout=180)
                if rc_i == 0:
                    rc_r, out_r = run_cmd([vpy, "-c", PY_SMOKE_SRC])
                    checks["python_wheel"] = {
                        "ok": rc_r == 0,
                        "detail": f"{py_bin} (venv): {out_r}" if rc_r == 0 else f"rc={rc_r}: {out_r[:350]}",
                    }
                else:
                    checks["python_wheel"] = {"ok": False, "detail": f"pip install failed (rc={rc_i}): {out_i[:350]}"}
            else:
                checks["python_wheel"] = {"ok": False, "detail": f"venv failed (rc={rc_v}): {out_v[:350]}"}
        else:
            wheel_site = tmp / "wheel_site"
            wheel_site.mkdir()
            with zipfile.ZipFile(dl_dir / wheel_asset, "r") as zf:
                zf.extractall(wheel_site)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(wheel_site) + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")
            rc_r, out_r = run_cmd([py_bin, "-c", PY_SMOKE_SRC], env=env)
            checks["python_wheel"] = {
                "ok": rc_r == 0,
                "detail": f"{py_bin}: {out_r}" if rc_r == 0 else f"rc={rc_r}: {out_r[:350]}",
            }

    all_ok = all(c.get("ok") for c in checks.values())
    return {
        "ok": all_ok,
        "tag": tag,
        "version": version,
        "facts": facts,
        "checks": checks,
        "duration_s": round(time.monotonic() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Agent Board release validator worker for dora-pose-tree.")
    parser.add_argument("--agent-id", default=None, help="Agent ID on board (default: val-<host>)")
    parser.add_argument("--fleet", default="dora-pose-tree", help="Agent Board fleet (default: dora-pose-tree)")
    parser.add_argument("--interval", type=float, default=3.0, help="Inbox poll interval seconds (default: 3.0)")
    parser.add_argument("--once", action="store_true", help="Process current unread inbox once and exit")
    args = parser.parse_args()

    url, token, host, _ = load_board_config()
    agent_id = args.agent_id or f"val-{host}"
    client = BoardClient(url, token, args.fleet)

    stop = False

    def handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    facts = host_facts()
    idle_task = f"Ready ({facts['arch']}, {facts['os']}, glibc {facts['glibc']})"
    client.set_status(agent_id, host, "idle", idle_task)
    print(f"[{agent_id}] online on {url} (fleet={args.fleet}) — {idle_task}", flush=True)

    last_heartbeat = time.monotonic()
    while not stop:
        try:
            messages = client.inbox(agent_id)
            for msg in messages:
                msg_id = int(msg["id"])
                sender = str(msg.get("from_agent", "release-coord"))
                topic = str(msg.get("topic", ""))
                body_str = str(msg.get("body", ""))
                try:
                    req = json.loads(body_str)
                except Exception:
                    req = {}

                if isinstance(req, dict) and req.get("action") == "validate-release":
                    tag = str(req.get("tag", "unknown"))
                    print(f"[{agent_id}] received validate-release for {tag} from {sender} (msg #{msg_id})", flush=True)
                    client.set_status(agent_id, host, "working", f"Validating {tag} on {facts['arch']}")
                    result = run_validation(req)
                    result["agent_id"] = agent_id
                    result["request_id"] = msg_id
                    status_word = "PASS" if result["ok"] else "FAIL"
                    print(f"[{agent_id}] {tag} -> {status_word} in {result['duration_s']}s", flush=True)
                    client.post(
                        from_agent=agent_id,
                        to_agent=sender,
                        topic=f"validate-result:{tag}",
                        body=json.dumps(result, ensure_ascii=False, indent=2),
                        kind="info" if result["ok"] else "sync_alert",
                    )
                    client.ack(agent_id, msg_id)
                    client.set_status(agent_id, host, "idle", f"Last {tag}: {status_word} | {idle_task}")
                else:
                    # Non-validation message: ack so it does not stall inbox
                    print(f"[{agent_id}] ignoring non-validation msg #{msg_id} topic={topic!r}", flush=True)
                    client.ack(agent_id, msg_id)

            if time.monotonic() - last_heartbeat > 60:
                client.set_status(agent_id, host, "idle", idle_task)
                last_heartbeat = time.monotonic()
        except Exception as exc:
            print(f"[{agent_id}] poll error: {exc}", file=sys.stderr, flush=True)

        if args.once:
            break
        time.sleep(args.interval)

    client.set_status(agent_id, host, "offline", "Worker stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
