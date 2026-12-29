#!/usr/bin/env python3
"""Compile and run standalone `examples/public_consumer` against the packaged library across all 3 backends."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_cmd(cmd: list[str], cwd: Path) -> str:
    cp = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if cp.returncode != 0:
        print(f"CMD FAILED ({cp.returncode}): {' '.join(cmd)}", file=sys.stderr)
        print(cp.stdout)
        print(cp.stderr, file=sys.stderr)
        raise SystemExit(1)
    return cp.stdout.strip()


def main() -> int:
    run_cmd(["moon", "package"], REPO_ROOT)
    zips = sorted((REPO_ROOT / "_build" / "publish").glob("*.zip"))
    if not zips:
        print("ERROR: No packaged zip found in _build/publish", file=sys.stderr)
        return 1
    pkg_zip = zips[-1]

    with tempfile.TemporaryDirectory(prefix="tensorly_public_consumer_") as td:
        work = Path(td)
        pkg_dir = work / "tensorly_pkg"
        consumer_dir = work / "public_consumer"
        pkg_dir.mkdir(parents=True)
        with zipfile.ZipFile(pkg_zip, "r") as zf:
            zf.extractall(pkg_dir)

        shutil.copytree(
            REPO_ROOT / "examples" / "public_consumer",
            consumer_dir,
            ignore=shutil.ignore_patterns("_build", "target", ".mooncakes"),
        )
        # Point workspace to the freshly extracted packaged library
        (consumer_dir / "moon.work").write_text(
            'members = [\n  ".",\n  "../tensorly_pkg",\n]\n',
            encoding="utf-8",
        )

        outputs: dict[str, str] = {}
        for target in ("js", "wasm-gc", "native"):
            out = run_cmd(
                ["moon", "run", ".", "--target", target, "--deny-warn"],
                consumer_dir,
            )
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            ok_lines = [ln for ln in lines if ln.startswith("PUBLIC_CONSUMER_OK=true")]
            if not ok_lines:
                print(
                    f"FAIL: public_consumer ({target}) did not report PUBLIC_CONSUMER_OK=true:\n{out}",
                    file=sys.stderr,
                )
                return 1
            outputs[target] = ok_lines[-1]
            print(f"[PASS] public_consumer ({target}): {ok_lines[-1]}")

        if len(set(outputs.values())) != 1:
            print(f"FAIL: 3-backend drift in public_consumer: {outputs}", file=sys.stderr)
            return 1
        print("[PASS] public_consumer 3-backend output parity verified (js == wasm-gc == native)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
