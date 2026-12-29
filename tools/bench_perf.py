#!/usr/bin/env python3
"""5-run median Release benchmark across js, wasm-gc, and native targets for lixiaolongmao/tensorly."""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS = 5


def run_build_release(target: str) -> None:
    cp = subprocess.run(
        ["moon", "build", "--target", target, "--release", "--deny-warn"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if cp.returncode != 0:
        print(cp.stdout)
        print(cp.stderr, file=sys.stderr)
        raise SystemExit(f"Release build failed for target={target}")


def bench_command(cmd: list[str], runs: int) -> dict[str, float]:
    # 1 warmup run
    w = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    if w.returncode != 0:
        raise SystemExit(f"Warmup failed for {cmd}: {w.stderr}")
    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        cp = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        t1 = time.perf_counter()
        if cp.returncode != 0:
            raise SystemExit(f"Benchmark run failed for {cmd}: {cp.stderr}")
        samples_ms.append((t1 - t0) * 1000.0)
    return {
        "median_ms": round(statistics.median(samples_ms), 2),
        "min_ms": round(min(samples_ms), 2),
        "max_ms": round(max(samples_ms), 2),
    }


def main() -> int:
    for target in ("js", "wasm-gc", "native"):
        run_build_release(target)

    exe_ext = ".exe" if sys.platform.startswith("win") else ""
    workloads = {
        "cmd/main": {
            "js": ["node", str(REPO_ROOT / "_build/js/release/build/cmd/main/main.js")],
            "wasm-gc": [
                "moonrun",
                str(REPO_ROOT / "_build/wasm-gc/release/build/cmd/main/main.wasm"),
            ],
            "native": [
                str(REPO_ROOT / f"_build/native/release/build/cmd/main/main{exe_ext}")
            ],
        },
        "cmd/audit_suite": {
            "js": [
                "node",
                str(REPO_ROOT / "_build/js/release/build/cmd/audit_suite/audit_suite.js"),
            ],
            "wasm-gc": [
                "moonrun",
                str(REPO_ROOT / "_build/wasm-gc/release/build/cmd/audit_suite/audit_suite.wasm"),
            ],
            "native": [
                str(
                    REPO_ROOT
                    / f"_build/native/release/build/cmd/audit_suite/audit_suite{exe_ext}"
                )
            ],
        },
    }

    results: dict[str, dict[str, dict[str, float]]] = {}
    for wname, targets in workloads.items():
        results[wname] = {}
        for target, cmd in targets.items():
            results[wname][target] = bench_command(cmd, RUNS)

    print(json.dumps({"runs_per_cell": RUNS, "results": results}, indent=2))
    print("\n| Workload | Native (ms) | Wasm-GC (ms) | JS / Node (ms) |")
    print("|---|---:|---:|---:|")
    for wname, tmap in results.items():
        print(
            f"| `{wname}` | {tmap['native']['median_ms']:.2f} | "
            f"{tmap['wasm-gc']['median_ms']:.2f} | {tmap['js']['median_ms']:.2f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
