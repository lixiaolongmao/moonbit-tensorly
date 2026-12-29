#!/usr/bin/env python3
"""Enforce minimum MoonBit compiler floor (moonc >= 1.0.0-rc1)."""

from __future__ import annotations

import re
import subprocess
import sys


MIN_VERSION = (1, 0, 0, 0, 1)  # 1.0.0-rc1 (prerelease_flag=0 < final=1)


def parse_moonc_version(text: str) -> tuple[int, int, int, int, int]:
    m = re.search(r"(\d+)\.(\d+)\.(\d+)(?:-(rc|alpha|beta)\.?(\d+))?", text)
    if not m:
        raise ValueError(f"Unable to parse moonc version from: {text!r}")
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    pre = m.group(4)
    pre_num = int(m.group(5)) if m.group(5) else 0
    if pre is None:
        return (major, minor, patch, 1, 0)
    pre_rank = {"alpha": -2, "beta": -1, "rc": 0}.get(pre, -3)
    return (major, minor, patch, pre_rank, pre_num)


def main() -> int:
    cp = subprocess.run(["moonc", "-v"], capture_output=True, text=True, check=False)
    out = (cp.stdout + "\n" + cp.stderr).strip()
    if cp.returncode != 0:
        print(f"ERROR: `moonc -v` failed (rc={cp.returncode}): {out}", file=sys.stderr)
        return 1
    try:
        ver = parse_moonc_version(out)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if ver < MIN_VERSION:
        print(
            f"FAIL: moonc version too old: {out} (requires >= 1.0.0-rc1)",
            file=sys.stderr,
        )
        return 1
    print(f"PASS: moonc version floor satisfied: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
