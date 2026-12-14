#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify that a dora-pose-tree GitHub Release shipped all Ubuntu 22.04 AMD64 & ARM64 assets.

Modeled on dora-rs/dora's `scripts/release/verify-release.py`. Reads back the
published GitHub Release via the REST API and fails loudly if any expected
binary archive, C/C++ SDK archive, Python manylinux wheel, sdist, checksum file,
or pre-release flag does not match the tagged version.

Usage:
    python3 scripts/release/verify-release.py --version 0.1.0-rc.1
    python3 scripts/release/verify-release.py --version 0.1.0 --repo dorobot-org/dora-pose-tree
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEFAULT_REPO = "dorobot-org/dora-pose-tree"
USER_AGENT = "dora-pose-tree-release-verifier"

REQUIRED_EXACT_ASSETS = (
    "dora-tf-zenoh-bridge-x86_64-unknown-linux-gnu.tar.gz",
    "dora-tf-zenoh-bridge-aarch64-unknown-linux-gnu.tar.gz",
    "dora-pose-tree-c-cpp-x86_64-unknown-linux-gnu.tar.gz",
    "dora-pose-tree-c-cpp-aarch64-unknown-linux-gnu.tar.gz",
    "SHA256SUMS.txt",
)

REQUIRED_WHEEL_PATTERNS = (
    r"^dora_pose_tree-{pep440}-cp310-abi3-manylinux_[\d_]+_x86_64\.whl$",
    r"^dora_pose_tree-{pep440}-cp310-abi3-manylinux_[\d_]+_aarch64\.whl$",
    r"^dora_pose_tree-{pep440}-cp310-abi3-macosx_[\d_]+_arm64\.whl$",
)


def cargo_to_pep440(version: str) -> str:
    """Convert Cargo semver (e.g. 0.1.0-rc.1) into PEP 440 (0.1.0rc1)."""
    match = re.fullmatch(
        r"(\d+\.\d+\.\d+)(?:-(alpha|beta|rc)\.?(\d+))?",
        version,
    )
    if not match:
        raise ValueError(f"Unsupported version format for PEP 440 conversion: {version!r}")
    base, pre_kind, pre_num = match.groups()
    if pre_kind is None:
        return base
    short = {"alpha": "a", "beta": "b", "rc": "rc"}[pre_kind]
    return f"{base}{short}{pre_num}"


def fetch_release(repo: str, tag: str, token: str | None, retries: int = 5) -> dict:
    url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": USER_AGENT,
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            last_err = err
            if err.code in (404, 500, 502, 503, 504) and attempt < retries:
                time.sleep(3 * attempt)
                continue
            raise
        except urllib.error.URLError as err:
            last_err = err
            if attempt < retries:
                time.sleep(3 * attempt)
                continue
            raise
    raise RuntimeError(f"Failed to fetch release {tag} from {repo}: {last_err}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify dora-pose-tree GitHub Release assets.")
    parser.add_argument("--version", required=True, help="Release version without leading 'v' (e.g. 0.1.0-rc.1)")
    parser.add_argument("--repo", default=DEFAULT_REPO, help=f"GitHub owner/repo (default: {DEFAULT_REPO})")
    args = parser.parse_args()

    version = args.version.lstrip("v")
    tag = f"v{version}"
    expected_prerelease = "-" in version
    pep440 = cargo_to_pep440(version)
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        try:
            token = subprocess.check_output(["gh", "auth", "token"], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            token = None

    print(f"Verifying GitHub Release {args.repo}@{tag} (PEP 440: {pep440}, prerelease={expected_prerelease})")
    release = fetch_release(args.repo, tag, token)

    failures: list[str] = []

    def check(ok: bool, label: str) -> None:
        if ok:
            print(f"  ok       {label}")
        else:
            print(f"  MISSING  {label}")
            failures.append(label)

    check(
        bool(release.get("prerelease")) == expected_prerelease,
        f"prerelease flag == {expected_prerelease} (got {release.get('prerelease')})",
    )
    check(not bool(release.get("draft")), "release is published (not draft)")

    assets = {a["name"]: int(a.get("size", 0)) for a in release.get("assets", [])}
    for name in REQUIRED_EXACT_ASSETS:
        size = assets.get(name, 0)
        check(name in assets and size > 0, f"{name} ({size} bytes)")

    escaped_pep440 = re.escape(pep440)
    for template in REQUIRED_WHEEL_PATTERNS:
        pattern = re.compile(template.format(pep440=escaped_pep440))
        matched = [n for n, s in assets.items() if pattern.match(n) and s > 0]
        check(len(matched) == 1, f"wheel matching {pattern.pattern} -> {matched or 'none'}")

    sdist_name = f"dora_pose_tree-{pep440}.tar.gz"
    sdist_size = assets.get(sdist_name, 0)
    check(sdist_name in assets and sdist_size > 0, f"{sdist_name} ({sdist_size} bytes)")

    if failures:
        print(f"\nRelease verification FAILED ({len(failures)} issue(s)):", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1

    print(f"\nAll {len(assets)} release assets verified for {tag}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
