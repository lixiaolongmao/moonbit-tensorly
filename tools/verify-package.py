#!/usr/bin/env python3
"""Verify integrity, verbatim OSI Apache-2.0 LICENSE, and hygiene of a `moon package` zip archive."""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

APACHE2_LEN = 11358
APACHE2_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"

REQUIRED_ARTIFACTS = [
    "LICENSE",
    "NOTICE",
    "SOURCES.md",
    "VALIDATION.md",
    "PROPOSAL.md",
    "README.md",
    "README.mbt.md",
    "tools/bench_perf.py",
    "moon.mod",
    "moon.pkg",
    "pkg.generated.mbti",
]

FORBIDDEN_PREFIXES = (
    ".git/",
    ".github/",
    "_build/",
    "target/",
    ".mooncakes/",
    "verification/",
    "examples/public_consumer/",
    "node_modules/",
    "__pycache__/",
)


def verify_zip(zip_path: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not zip_path.is_file():
        return False, [f"Archive does not exist: {zip_path}"]
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            if not names:
                return False, ["Archive is empty"]

            # 1. Canonical POSIX paths & zero duplicates
            seen: set[str] = set()
            for name in names:
                if "\\" in name or name.startswith("/") or ".." in Path(name).parts:
                    errors.append(f"Non-canonical archive path: {name!r}")
                if name in seen:
                    errors.append(f"Duplicate archive entry: {name!r}")
                seen.add(name)
                for pref in FORBIDDEN_PREFIXES:
                    if name == pref.rstrip("/") or name.startswith(pref):
                        errors.append(f"Forbidden leaked path in archive: {name!r}")
                if "/_build/" in name or "/__pycache__/" in name or name.endswith(".pyc"):
                    errors.append(f"Forbidden build/cache artifact in archive: {name!r}")

            # 2. Required artifacts
            for req in REQUIRED_ARTIFACTS:
                if req not in seen:
                    errors.append(f"Missing required package artifact: {req!r}")

            # 3. Verbatim OSI Apache-2.0 LICENSE SHA-256 check
            if "LICENSE" in seen:
                lic_bytes = zf.read("LICENSE")
                if b"\r\n" in lic_bytes:
                    errors.append("LICENSE contains CRLF line endings (must be verbatim LF)")
                sha = hashlib.sha256(lic_bytes).hexdigest()
                if len(lic_bytes) != APACHE2_LEN or sha != APACHE2_SHA256:
                    errors.append(
                        f"LICENSE SHA-256 mismatch: len={len(lic_bytes)} sha256={sha} "
                        f"(expected len={APACHE2_LEN} sha256={APACHE2_SHA256})"
                    )

            # 4. NOTICE verbatim upstream BSD-3-Clause attribution & anti-placeholder check
            if "NOTICE" in seen:
                try:
                    notice_txt = zf.read("NOTICE").decode("utf-8")
                except UnicodeDecodeError as exc:
                    errors.append(f"NOTICE is not valid UTF-8: {exc}")
                else:
                    if "moonport" in notice_txt.lower():
                        errors.append("NOTICE still contains placeholder 'moonport' attribution")
                    required_notice_clauses = (
                        "Copyright (c) 2016 The tensorly Developers",
                        "Redistributions of source code",
                        "Neither the name of the tensorly Developers",
                        'THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"',
                    )
                    for clause in required_notice_clauses:
                        if clause not in notice_txt:
                            errors.append(
                                f"NOTICE missing required verbatim upstream BSD-3-Clause text: {clause!r}"
                            )
    except zipfile.BadZipFile as exc:
        return False, [f"Corrupt ZIP archive: {exc}"]
    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a MoonBit package archive.")
    parser.add_argument("zip_path", help="Path to packaged .zip archive")
    args = parser.parse_args()
    ok, errors = verify_zip(Path(args.zip_path))
    if ok:
        print(f"PASS: Package archive verified ({args.zip_path})")
        return 0
    for err in errors:
        print(f"FAIL: {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
