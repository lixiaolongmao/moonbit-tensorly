#!/usr/bin/env python3
"""Package integrity & 10-mutant adversarial ZIP rejection gate for `lixiaolongmao/tensorly`."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
_spec = importlib.util.spec_from_file_location("verify_package", SCRIPT_DIR / "verify-package.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Could not load tools/verify-package.py")
vp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vp)


def build_real_package() -> Path:
    cp = subprocess.run(
        ["moon", "package", "--list"],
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
        raise RuntimeError(f"`moon package --list` failed with rc={cp.returncode}")
    publish_dir = REPO_ROOT / "_build" / "publish"
    zips = sorted(publish_dir.glob("*.zip"))
    if not zips:
        raise RuntimeError(f"No .zip produced in {publish_dir}")
    return zips[-1]


def write_mutant_zip(src_zip: Path, dst_zip: Path, transform) -> None:
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(
        dst_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        items = [(info.filename, zin.read(info.filename)) for info in zin.infolist()]
        mutated = transform(items)
        for name, data in mutated:
            zout.writestr(name, data)


def main() -> int:
    real_zip = build_real_package()
    ok, errs = vp.verify_zip(real_zip)
    if not ok:
        print(f"FAIL: Real `moon package` archive rejected ({real_zip}):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"[PASS] Real package verified: {real_zip.name}")

    mutants = [
        ("1_missing_LICENSE", lambda xs: [(n, d) for n, d in xs if n != "LICENSE"]),
        (
            "2_altered_LICENSE_byte",
            lambda xs: [
                (n, (d[:-1] + b"X") if n == "LICENSE" else d) for n, d in xs
            ],
        ),
        ("3_missing_NOTICE", lambda xs: [(n, d) for n, d in xs if n != "NOTICE"]),
        ("4_missing_SOURCES", lambda xs: [(n, d) for n, d in xs if n != "SOURCES.md"]),
        (
            "5_missing_VALIDATION",
            lambda xs: [(n, d) for n, d in xs if n != "VALIDATION.md"],
        ),
        ("6_missing_PROPOSAL", lambda xs: [(n, d) for n, d in xs if n != "PROPOSAL.md"]),
        (
            "7_missing_bench_perf",
            lambda xs: [(n, d) for n, d in xs if n != "tools/bench_perf.py"],
        ),
        (
            "8_leaked_verification",
            lambda xs: xs + [("verification/verify_oracle.py", b"# leaked\n")],
        ),
        (
            "9_leaked_git_head",
            lambda xs: xs + [(".git/HEAD", b"ref: refs/heads/main\n")],
        ),
        (
            "10_stripped_NOTICE_upstream_clause",
            lambda xs: [
                (
                    n,
                    b"Copyright 2026 lixiaolongmao\nUpstream: TensorLy (BSD 3-Clause License)\n",
                )
                if n == "NOTICE"
                else (n, d)
                for n, d in xs
            ],
        ),
    ]

    rejected = 0
    with tempfile.TemporaryDirectory(prefix="tensorly_pkg_mutants_") as td:
        tmp_dir = Path(td)
        for label, fn in mutants:
            m_zip = tmp_dir / f"{label}.zip"
            write_mutant_zip(real_zip, m_zip, fn)
            m_ok, m_errs = vp.verify_zip(m_zip)
            if m_ok:
                print(
                    f"[FAIL] Adversarial mutant {label} was NOT rejected!",
                    file=sys.stderr,
                )
                return 1
            rejected += 1
            print(f"[PASS] Mutant rejected ({label}): {m_errs[0]}")

    print(f"PACKAGE_GATE_SUMMARY: real=PASS, mutants_rejected={rejected}/{len(mutants)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
