#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Agent Board release validation & 3-step promotion coordinator for dora-pose-tree.

Coordinates multi-host hardware validation over agent-board (AMD64 + ARM64)
for a pre-release tag (e.g. `v0.1.0-rc.1`), and—once every required validator
reports PASS—optionally automates the 3-step promotion to a stable release
(e.g. `v0.1.0`):

  Step 1: Bump `[workspace.package].version` in Cargo.toml, verify `cargo check`,
          commit `chore(release): prepare v<target>`, and push `origin main`.
  Step 2: Create annotated tag `v<target>` and push `origin v<target>`.
  Step 3: Watch `.github/workflows/release.yml` via `gh run watch --exit-status`,
          verify all published assets with `scripts/release/verify-release.py`,
          and record the promoted version on Agent Board.

Examples:
  # Validate v0.1.0-rc.1 across three Agent Board validators (no promotion):
  python3 scripts/release/ab_release_pipeline.py \\
    --tag v0.1.0-rc.1 \\
    --validators val-amd64,val-arm64-a,val-arm64-b

  # Validate v0.1.0-rc.1 and auto-promote to v0.1.0 when all required validators pass:
  python3 scripts/release/ab_release_pipeline.py \\
    --tag v0.1.0-rc.1 \\
    --validators val-amd64,val-arm64-a \\
    --advisory-validators val-arm64-b \\
    --promote-to 0.1.0
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import pathlib
import platform
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def load_board_config() -> Tuple[str, str, str]:
    cfg_path = pathlib.Path(
        os.environ.get("AGENT_BOARD_CONFIG") or pathlib.Path.home() / ".config" / "agent-board" / "config.json"
    )
    cfg: Dict[str, Any] = {}
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    url = (os.environ.get("AGENT_BOARD_URL") or str(cfg.get("url", "http://127.0.0.1:8765"))).rstrip("/")
    token = os.environ.get("AGENT_BOARD_TOKEN") or str(cfg.get("token", ""))
    host = os.environ.get("AGENT_BOARD_HOST") or str(cfg.get("host", platform.node()))
    if not token:
        raise RuntimeError(f"Missing agent-board token (checked env and {cfg_path})")
    return url, token, host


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

    def update_project(self, project_id: str, branch: str, sha: str, contracts: Dict[str, Any]) -> None:
        self.request(
            "POST",
            "/api/projects",
            {
                "fleet": self.fleet,
                "project_id": project_id,
                "branch": branch,
                "head_sha": sha,
                "contracts": contracts,
                "clear_sync_needed": True,
            },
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


def detect_outbound_ip(target_url: str) -> str:
    parsed = urllib.parse.urlparse(target_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect((host, port))
        return s.getsockname()[0]


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def start_staging_server(serve_dir: pathlib.Path, bind_ip: str) -> Tuple[http.server.ThreadingHTTPServer, str]:
    handler = functools.partial(_QuietHandler, directory=str(serve_dir))
    httpd = http.server.ThreadingHTTPServer(("0.0.0.0", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://{bind_ip}:{port}"


def run_checked(cmd: List[str], cwd: pathlib.Path = REPO_ROOT) -> str:
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n{proc.stdout}")
    return proc.stdout.strip()


def promote_three_steps(target_version: str, repo: str, client: BoardClient, coord_id: str, host: str) -> str:
    clean_ver = target_version.lstrip("v")
    target_tag = f"v{clean_ver}"

    # Guard against dirty working tree before bumping
    dirty = run_checked(["git", "status", "--porcelain"])
    if dirty:
        raise RuntimeError(f"Refusing to promote with dirty working tree:\n{dirty}")

    # Step 1: Bump Cargo.toml version, cargo check, commit & push main
    print(f"\n=== [Step 1/3] Bump workspace version to {clean_ver} and push main ===", flush=True)
    client.set_status(coord_id, host, "working", f"Step 1/3: bumping Cargo.toml to {clean_ver}")
    cargo_toml = REPO_ROOT / "Cargo.toml"
    original = cargo_toml.read_text(encoding="utf-8")
    updated, count = re.subn(
        r'(?m)^(\[workspace\.package\]\nversion\s*=\s*")[^"]+(")',
        rf"\g<1>{clean_ver}\g<2>",
        original,
        count=1,
    )
    if count != 1:
        raise RuntimeError("Failed to locate [workspace.package].version in Cargo.toml")
    cargo_toml.write_text(updated, encoding="utf-8")

    run_checked(["cargo", "check", "--workspace", "--quiet"])
    run_checked(["git", "add", "Cargo.toml"])
    run_checked(["git", "commit", "-m", f"chore(release): prepare {target_tag}"])
    run_checked(["git", "push", "origin", "main"])
    sha = run_checked(["git", "rev-parse", "--short", "HEAD"])

    # Step 2: Create annotated tag & push
    print(f"\n=== [Step 2/3] Tag {target_tag} and push to origin ===", flush=True)
    client.set_status(coord_id, host, "working", f"Step 2/3: tagging and pushing {target_tag}")
    run_checked(["git", "tag", "-a", target_tag, "-m", f"Release {target_tag}"])
    run_checked(["git", "push", "origin", target_tag])

    # Step 3: Watch release.yml workflow & verify all published assets
    print(f"\n=== [Step 3/3] Watch release.yml and verify {target_tag} ===", flush=True)
    client.set_status(coord_id, host, "working", f"Step 3/3: watching release.yml for {target_tag}")
    run_id = ""
    for _ in range(30):
        out = run_checked(
            [
                "gh",
                "run",
                "list",
                "--repo",
                repo,
                "--workflow=release.yml",
                "--limit",
                "5",
                "--json",
                "databaseId,headBranch",
                "--jq",
                f'.[] | select(.headBranch == "{target_tag}") | .databaseId',
            ]
        )
        if out.splitlines():
            run_id = out.splitlines()[0].strip()
            break
        time.sleep(2)
    if not run_id:
        raise RuntimeError(f"Timed out waiting for release.yml run for {target_tag}")

    print(f"Watching GitHub Actions run {run_id}...", flush=True)
    subprocess.run(["gh", "run", "watch", run_id, "--repo", repo, "--exit-status"], check=True)

    run_checked(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "release" / "verify-release.py"),
            "--version",
            clean_ver,
            "--repo",
            repo,
        ]
    )

    client.update_project(
        "dora-pose-tree",
        branch="main",
        sha=sha,
        contracts={
            "latest_release": target_tag,
            "release_run_id": run_id,
            "status": "promoted",
        },
    )
    return run_id


def parse_csv(raw: str) -> List[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Coordinate multi-host release validation & promotion via Agent Board.")
    parser.add_argument("--tag", required=True, help="Pre-release or release tag to validate (e.g. v0.1.0-rc.1)")
    parser.add_argument("--repo", default="dorobot-org/dora-pose-tree", help="GitHub owner/repo")
    parser.add_argument("--fleet", default="dora-pose-tree", help="Agent Board fleet (default: dora-pose-tree)")
    parser.add_argument("--coord-id", default="release-coord", help="Coordinator Agent ID on board")
    parser.add_argument(
        "--validators",
        required=True,
        help="Comma-separated required validator Agent IDs (all must PASS to promote)",
    )
    parser.add_argument(
        "--advisory-validators",
        default="",
        help="Comma-separated advisory validator Agent IDs (reported, non-blocking for promotion)",
    )
    parser.add_argument("--timeout", type=int, default=300, help="Seconds to wait for validators (default: 300)")
    parser.add_argument(
        "--use-github-urls",
        action="store_true",
        help="Have validators download directly from GitHub Releases (for public repos)",
    )
    parser.add_argument(
        "--promote-to",
        default=None,
        help="If set (e.g. 0.1.0), run the 3-step release promotion once all required validators PASS",
    )
    args = parser.parse_args()

    url, token, host = load_board_config()
    client = BoardClient(url, token, args.fleet)
    required = parse_csv(args.validators)
    advisory = [v for v in parse_csv(args.advisory_validators) if v not in required]
    all_validators = required + advisory
    if not required:
        raise SystemExit("At least one required validator must be provided via --validators")

    tag = args.tag if args.tag.startswith("v") else f"v{args.tag}"
    version = tag.lstrip("v")
    sha = run_checked(["git", "rev-parse", "--short", "HEAD"])

    client.set_status(args.coord_id, host, "working", f"Staging & validating {tag} across {', '.join(all_validators)}")
    client.update_project(
        "dora-pose-tree",
        branch="main",
        sha=sha,
        contracts={"candidate_tag": tag, "validators": all_validators, "status": "validating"},
    )

    httpd: Optional[http.server.ThreadingHTTPServer] = None
    results: Dict[str, Dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(prefix="dpt-stage-") as tmp_str:
        tmp = pathlib.Path(tmp_str)
        base_url: Optional[str] = None
        if not args.use_github_urls:
            nonce = secrets.token_hex(12)
            asset_dir = tmp / nonce
            asset_dir.mkdir()
            print(f"Downloading {tag} assets via gh for ephemeral LAN staging...", flush=True)
            run_checked(["gh", "release", "download", tag, "--repo", args.repo, "--dir", str(asset_dir)])
            bind_ip = detect_outbound_ip(url)
            httpd, server_url = start_staging_server(tmp, bind_ip)
            base_url = f"{server_url}/{nonce}"
            print(f"Ephemeral staging server active at {base_url}", flush=True)

        try:
            # Drain any stale unread messages before dispatching
            stale = client.inbox(args.coord_id)
            if stale:
                client.ack(args.coord_id, max(int(m["id"]) for m in stale))

            payload: Dict[str, Any] = {
                "action": "validate-release",
                "repo": args.repo,
                "tag": tag,
                "version": version,
            }
            if base_url:
                payload["base_url"] = base_url

            for v_id in all_validators:
                msg = client.post(
                    from_agent=args.coord_id,
                    to_agent=v_id,
                    topic=f"validate-release:{tag}",
                    body=json.dumps(payload, ensure_ascii=False),
                    kind="info",
                )
                print(f"Dispatched validate-release:{tag} -> {v_id} (msg #{msg.get('id')})", flush=True)

            deadline = time.monotonic() + args.timeout
            expected_topic = f"validate-result:{tag}"
            while len(results) < len(all_validators) and time.monotonic() < deadline:
                for msg in client.inbox(args.coord_id):
                    msg_id = int(msg["id"])
                    if msg.get("topic") == expected_topic:
                        sender = str(msg.get("from_agent", ""))
                        if sender in all_validators:
                            res = json.loads(msg["body"])
                            results[sender] = res
                            word = "PASS" if res.get("ok") else "FAIL"
                            facts = res.get("facts", {})
                            print(
                                f"\n[{sender}] {word} ({facts.get('arch')}, {facts.get('os')}, "
                                f"glibc {facts.get('glibc')}) in {res.get('duration_s')}s:",
                                flush=True,
                            )
                            for ck_name, ck in res.get("checks", {}).items():
                                mark = "OK" if ck.get("ok") else "FAIL"
                                print(f"  - {ck_name:14s} [{mark}] {ck.get('detail')}", flush=True)
                    client.ack(args.coord_id, msg_id)
                if len(results) < len(all_validators):
                    time.sleep(2.0)
        finally:
            if httpd is not None:
                httpd.shutdown()
                httpd.server_close()

    missing = [v for v in all_validators if v not in results]
    req_failed = [v for v in required if not results.get(v, {}).get("ok")]
    adv_failed = [v for v in advisory if not results.get(v, {}).get("ok")]

    summary_contracts = {
        "candidate_tag": tag,
        "required_pass": not req_failed and not any(v in missing for v in required),
        "results": {v: ("PASS" if results.get(v, {}).get("ok") else "FAIL/MISSING") for v in all_validators},
    }
    client.update_project("dora-pose-tree", branch="main", sha=sha, contracts=summary_contracts)

    print("\n=== Validation Matrix Summary ===", flush=True)
    for v in all_validators:
        role_tag = "required" if v in required else "advisory"
        if v in missing:
            print(f"  {v:14s} ({role_tag:8s}): TIMEOUT")
        else:
            r = results[v]
            f = r.get("facts", {})
            print(
                f"  {v:14s} ({role_tag:8s}): {'PASS' if r.get('ok') else 'FAIL'} "
                f"[{f.get('arch')}, {f.get('os')}, glibc {f.get('glibc')}]"
            )

    if req_failed or any(v in missing for v in required):
        client.set_status(args.coord_id, host, "idle", f"Validation FAILED for {tag}")
        print(f"\nRequired validation failed/timed out: {req_failed + [v for v in required if v in missing]}", file=sys.stderr)
        return 1

    if adv_failed:
        print(f"\nNote: advisory validator(s) reported issues: {adv_failed}", flush=True)

    if args.promote_to:
        run_id = promote_three_steps(args.promote_to, args.repo, client, args.coord_id, host)
        client.set_status(args.coord_id, host, "idle", f"Promoted {tag} -> v{args.promote_to.lstrip('v')} (run {run_id})")
        print(f"\nPromoted {tag} -> v{args.promote_to.lstrip('v')} successfully (GitHub Actions run {run_id}).", flush=True)
    else:
        client.set_status(args.coord_id, host, "idle", f"Validated {tag}: ALL REQUIRED PASS")

    return 0


if __name__ == "__main__":
    sys.exit(main())
