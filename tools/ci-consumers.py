#!/usr/bin/env python3
"""CLI subprocess contract test suite (34 tests) for `tools/tensorly.cjs`."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI = REPO_ROOT / "tools" / "tensorly.cjs"
EXAMPLES = REPO_ROOT / "examples"


def run_cli(
    args: list[str],
    *,
    stdin_bytes: bytes | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["node", str(CLI), *args],
        input=stdin_bytes,
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        check=False,
    )


def main() -> int:
    passed = 0
    failed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"[PASS] {passed:02d} {name}")
        else:
            failed += 1
            print(f"[FAIL] {name}: {detail}", file=sys.stderr)

    # Ensure JS bridge is built
    b = subprocess.run(
        ["moon", "build", "--target", "js", "--release", "--deny-warn"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if b.returncode != 0:
        print(f"FATAL: JS build failed: {b.stderr}", file=sys.stderr)
        return 1

    # 01. --help exits 0
    r = run_cli(["--help"])
    check("help_flag", r.returncode == 0 and b"moonbit-tensorly CLI" in r.stdout)

    # 02. --version exits 0 with versioned schema JSON
    r = run_cli(["--version"])
    ver_obj = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check(
        "version_flag_schema",
        r.returncode == 0 and ver_obj.get("schema") == "lixiaolongmao.tensorly.v1" and ver_obj.get("max_input_bytes") == 16777216,
    )

    # 03. info on JSON exact rank-2 fixture
    r = run_cli(["info", str(EXAMPLES / "rank2_3d_exact.json")])
    obj = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check(
        "info_json_rank2",
        r.returncode == 0 and obj.get("shape") == [4, 3, 3] and obj["mode_spectra"][0]["numerical_rank"] == 2,
    )

    # 04. info on TNS Volts fixture
    r = run_cli(["info", str(EXAMPLES / "fluorescence_eems_v.tns")])
    obj = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check(
        "info_tns_volts",
        r.returncode == 0 and obj.get("shape") == [6, 5, 4] and obj.get("units") == "V",
    )

    # 05. info on UTF-16 LE BOM + CRLF fixture
    r = run_cli(["info", str(EXAMPLES / "fluorescence_eems_utf16le.tns")])
    obj_u16 = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check(
        "info_utf16le_bom_crlf",
        r.returncode == 0 and abs(obj_u16.get("frobenius_norm", 0.0) - obj.get("frobenius_norm", -1.0)) < 1e-11,
    )

    # 06. info on 4-D spatiotemporal fixture
    r = run_cli(["info", str(EXAMPLES / "spatiotemporal_4d.json")])
    obj4 = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("info_4d_json", r.returncode == 0 and obj4.get("ndim") == 4 and obj4.get("shape") == [4, 3, 3, 4])

    # 07. info on sparse COO fixture
    r = run_cli(["info", str(EXAMPLES / "sparse_coo_3d.tns")])
    obj_coo = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("info_sparse_coo", r.returncode == 0 and obj_coo.get("source_format") == "tns-coo" and obj_coo.get("shape") == [5, 4, 3])

    # 08. info on Fortran ORDER: F fixture
    r = run_cli(["info", str(EXAMPLES / "fortran_order_3d.tns")])
    obj_f = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("info_fortran_order", r.returncode == 0 and obj_f.get("order") == "F" and obj_f.get("shape") == [3, 4, 2])

    # 09. unfold mode 1
    r = run_cli(["unfold", str(EXAMPLES / "rank2_3d_exact.json"), "--mode", "1"])
    obj_u = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("unfold_mode_1", r.returncode == 0 and obj_u.get("unfolded_shape") == [3, 12])

    # 10. unfold invalid mode fails closed with exit 2
    r = run_cli(["unfold", str(EXAMPLES / "rank2_3d_exact.json"), "--mode", "5"])
    check("unfold_invalid_mode_exit_2", r.returncode == 2 and b"INVALID_MODE" in r.stderr)

    # 11. cp exact rank-2 recovery (SVD init)
    r = run_cli(["cp", str(EXAMPLES / "rank2_3d_exact.json"), "--rank", "2", "--max-iter", "200", "--tol", "1e-12"])
    obj_cp = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("cp_svd_init_exact", r.returncode == 0 and obj_cp.get("final_error", 1.0) < 1e-10 and obj_cp["audit"]["certified"])

    # 12. cp deterministic init reproducibility
    r1 = run_cli(["cp", str(EXAMPLES / "rank2_3d_exact.json"), "--rank", "2", "--init", "det", "--seed", "77", "--tol", "1e-12"])
    r2 = run_cli(["cp", str(EXAMPLES / "rank2_3d_exact.json"), "--rank", "2", "--init", "det", "--seed", "77", "--tol", "1e-12"])
    check("cp_det_init_reproducible", r1.returncode == 0 and r1.stdout == r2.stdout)

    # 13. ncp on non-negative EEM fixture
    r = run_cli(["ncp", str(EXAMPLES / "fluorescence_eems_v.tns"), "--rank", "3", "--max-iter", "300", "--tol", "1e-9"])
    obj_ncp = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("ncp_fluorescence_eem", r.returncode == 0 and obj_ncp.get("final_error", 1.0) < 1e-5 and obj_ncp["audit"]["certified"])

    # 14. ncp rejects signed tensor fail-closed (exit 2)
    r = run_cli(["ncp", str(EXAMPLES / "rank2_3d_exact.json"), "--rank", "2"])
    check("ncp_rejects_negative_tensor_exit_2", r.returncode == 2 and b"INVALID_PARAMETER" in r.stderr)

    # 15. tucker --hosvd
    r = run_cli(["tucker", str(EXAMPLES / "rank2_3d_exact.json"), "--ranks", "2,2,2", "--hosvd"])
    obj_h = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("tucker_hosvd_exact", r.returncode == 0 and obj_h.get("algorithm") == "hosvd" and obj_h.get("final_error", 1.0) < 1e-13)

    # 16. tucker --hooi on 4-D tensor
    r = run_cli(["tucker", str(EXAMPLES / "spatiotemporal_4d.json"), "--ranks", "2,2,2,2", "--hooi"])
    obj_hooi = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("tucker_hooi_4d", r.returncode == 0 and obj_hooi.get("algorithm") == "hooi" and obj_hooi["audit"]["certified"])

    # 17. tt tolerance-bounded decomposition on 4-D tensor
    r = run_cli(["tt", str(EXAMPLES / "spatiotemporal_4d.json"), "--tol", "0.05"])
    obj_tt = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("tt_svd_4d_tol", r.returncode == 0 and obj_tt.get("final_error", 1.0) <= 0.05 + 1e-12 and obj_tt["audit"]["certified"])

    # 18. tt-round core-space compression
    r = run_cli(["tt-round", str(EXAMPLES / "fluorescence_eems_v.tns"), "--ranks", "1,3,3,1", "--tol", "1e-12"])
    obj_ttr = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("tt_round_eem", r.returncode == 0 and obj_ttr.get("ranks") == [1, 3, 3, 1] and obj_ttr.get("final_error", 1.0) < 1e-13)

    # 19. audit --method all passes with exit 0
    r = run_cli(["audit", str(EXAMPLES / "fluorescence_eems_v.tns"), "--method", "all", "--rank", "3", "--max-error", "1e-6"])
    obj_aud = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("audit_all_pass_exit_0", r.returncode == 0 and obj_aud.get("certified") is True)

    # 20. audit strict error threshold fails gate with exit 3
    r = run_cli(["audit", str(EXAMPLES / "fluorescence_eems_v.tns"), "--method", "cp", "--rank", "1", "--max-error", "1e-6"])
    obj_aud_fail = json.loads(r.stdout.decode("utf-8")) if r.stdout else {}
    check("audit_gate_fail_exit_3", r.returncode == 3 and obj_aud_fail.get("certified") is False)

    # 21. diff unit-scaling invariance twin (V vs mV) passes exit 0
    r = run_cli(["diff", str(EXAMPLES / "fluorescence_eems_v.tns"), str(EXAMPLES / "fluorescence_eems_mv.tns"), "--tol", "1e-13"])
    obj_diff = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
    check("diff_unit_invariance_v_vs_mv", r.returncode == 0 and obj_diff.get("passed") is True and obj_diff.get("relative_frobenius_diff", 1.0) < 1e-14)

    # 22. diff UTF-8 vs UTF-16 LE BOM twin passes exit 0 with 0 drift
    r = run_cli(["diff", str(EXAMPLES / "fluorescence_eems_v.tns"), str(EXAMPLES / "fluorescence_eems_utf16le.tns"), "--tol", "1e-15"])
    check("diff_utf8_vs_utf16le_zero_drift", r.returncode == 0)

    # 23. diff distinct tensors exceeds tolerance -> exit 3
    with tempfile.TemporaryDirectory(prefix="tensorly_cli_tests_") as td:
        tmp = Path(td)
        p_a = tmp / "a.tns"
        p_b = tmp / "b.tns"
        p_a.write_text("# SHAPE: 2, 2\n1, 2\n3, 4\n", encoding="utf-8")
        p_b.write_text("# SHAPE: 2, 2\n1, 2\n3, 4.5\n", encoding="utf-8")
        r = run_cli(["diff", str(p_a), str(p_b), "--tol", "1e-6"])
        check("diff_mismatch_exit_3", r.returncode == 3 and b'"passed": false' in r.stdout)

        # 24. --stdin with UTF-8 BOM
        bom_payload = b"\xef\xbb\xbf# SHAPE: 2, 2\n1, 2\n3, 4\n"
        r = run_cli(["info", "--stdin"], stdin_bytes=bom_payload)
        check("stdin_utf8_bom", r.returncode == 0 and b'"shape": [2, 2]' in r.stdout)

        # 25. --stdin with UTF-16 BE BOM
        u16be_payload = b"\xfe\xff" + "# SHAPE: 2, 2\n1, 2\n3, 4\n".encode("utf-16-be")
        r = run_cli(["info", "--stdin"], stdin_bytes=u16be_payload)
        check("stdin_utf16be_bom", r.returncode == 0 and b'"shape": [2, 2]' in r.stdout)

        # 26. render-svg with --out and --exclusive (first create succeeds exit 0)
        svg_out = tmp / "report.svg"
        r = run_cli(["render-svg", str(EXAMPLES / "fluorescence_eems_v.tns"), "--rank", "3", "--out", str(svg_out), "--exclusive"])
        svg_txt = svg_out.read_text(encoding="utf-8") if svg_out.exists() else ""
        check("render_svg_out_exclusive_create", r.returncode == 0 and svg_txt.startswith("<svg ") and "</svg>" in svg_txt)

        # 27. --exclusive collision fails closed with exit 2 and preserves original file
        orig_bytes = svg_out.read_bytes()
        r = run_cli(["render-svg", str(EXAMPLES / "fluorescence_eems_v.tns"), "--rank", "3", "--out", str(svg_out), "--exclusive"])
        check("out_exclusive_collision_exit_2", r.returncode == 2 and b"OUTPUT_EXISTS" in r.stderr and svg_out.read_bytes() == orig_bytes)

        # 28. render-html to path containing spaces and non-ASCII Unicode characters
        sub_uni = tmp / "目录 with spaces"
        sub_uni.mkdir()
        html_out = sub_uni / "审计报告 report.html"
        r = run_cli(["render-html", str(EXAMPLES / "fluorescence_eems_v.tns"), "--rank", "3", "--out", str(html_out)])
        html_txt = html_out.read_text(encoding="utf-8") if html_out.exists() else ""
        check("render_html_non_ascii_space_path", r.returncode == 0 and html_txt.startswith("<!DOCTYPE html>") and "</html>" in html_txt)

        # 29. Cross-CWD invocation from temporary directory
        r = run_cli(["info", str(EXAMPLES / "rank2_3d_exact.json")], cwd=sub_uni)
        check("cross_cwd_invocation", r.returncode == 0 and b'"name": "rank2_3d_exact"' in r.stdout)

        # 30. Reject invalid UTF-8 bytes (0xC0 0xAF overlong) fail-closed exit 2
        r = run_cli(["info", "--stdin"], stdin_bytes=b"\xc0\xaf")
        check("reject_overlong_utf8_exit_2", r.returncode == 2 and b"ENCODING_ERROR" in r.stderr)

        # 31. Reject NUL byte in input fail-closed exit 2
        r = run_cli(["info", "--stdin"], stdin_bytes=b"# SHAPE: 2\n1, 2\x00\n")
        check("reject_nul_byte_exit_2", r.returncode == 2 and b"ENCODING_ERROR" in r.stderr)

        # 32. Reject odd-length UTF-16 LE BOM fail-closed exit 2
        r = run_cli(["info", "--stdin"], stdin_bytes=b"\xff\xfeA")
        check("reject_odd_utf16_exit_2", r.returncode == 2 and b"ENCODING_ERROR" in r.stderr)

        # 33. Reject > 16 MiB oversized payload fail-closed exit 2
        big_file = tmp / "oversized.tns"
        with open(big_file, "wb") as fh:
            fh.seek(16 * 1024 * 1024)
            fh.write(b"0")
        r = run_cli(["info", str(big_file)])
        check("reject_over_16mib_exit_2", r.returncode == 2 and b"SIZE_LIMIT_EXCEEDED" in r.stderr)

        # 34. Reject unknown directive & unknown CLI option fail-closed exit 2
        r_dir = run_cli(["info", "--stdin"], stdin_bytes=b"# SHAPE: 2\n# ENDIAN: big\n1, 2\n")
        r_opt = run_cli(["info", str(p_a), "--bogus-flag"])
        check(
            "reject_unknown_directive_and_flag_exit_2",
            r_dir.returncode == 2 and b"PARSE_ERROR" in r_dir.stderr and r_opt.returncode == 2 and b"INVALID_ARGUMENT" in r_opt.stderr,
        )

        # 35. ntucker on fluorescence EEM passes with non-negative audit certified
        r = run_cli(["ntucker", str(EXAMPLES / "fluorescence_eems_v.tns"), "--ranks", "3,3,3", "--max-iter", "350", "--tol", "1e-8"])
        obj = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
        check(
            "ntucker_fluorescence_eem",
            r.returncode == 0
            and obj.get("command") == "ntucker"
            and obj.get("final_error", 1.0) < 1e-3
            and obj.get("audit", {}).get("certified") is True,
        )

        # 36. ntucker rejects negative input tensor fail-closed exit 2
        r = run_cli(["ntucker", str(EXAMPLES / "rank2_3d_exact.json"), "--ranks", "2,2,2"])
        check("ntucker_rejects_negative_tensor_exit_2", r.returncode == 2 and b"INVALID_PARAMETER" in r.stderr)

        # 37. complete (masked CP-ALS) recovers 20%-missing sensor_masked_3d tensor
        r = run_cli([
            "complete",
            str(EXAMPLES / "sensor_masked_3d.json"),
            "--mask",
            str(EXAMPLES / "sensor_mask_3d.json"),
            "--rank",
            "2",
            "--max-iter",
            "400",
            "--tol",
            "1e-11",
        ])
        obj = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
        check(
            "complete_masked_sensor_3d",
            r.returncode == 0
            and obj.get("command") == "complete"
            and obj.get("observed_count") == 64
            and obj.get("total_count") == 80
            and obj.get("observed_rel_error", 1.0) < 1e-8
            and obj.get("audit", {}).get("certified") is True,
        )

        # 38. complete rejects missing --mask flag exit 2
        r = run_cli(["complete", str(EXAMPLES / "sensor_masked_3d.json"), "--rank", "2"])
        check("complete_missing_mask_flag_exit_2", r.returncode == 2 and b"INVALID_ARGUMENT" in r.stderr)

        # 39. complete rejects non-binary mask fail-closed exit 2
        bad_mask_file = tmp / "bad_mask.json"
        bad_mask_data = json.loads((EXAMPLES / "sensor_mask_3d.json").read_text(encoding="utf-8"))
        bad_mask_data["data"][0] = 0.5
        bad_mask_file.write_text(json.dumps(bad_mask_data), encoding="utf-8")
        r = run_cli(["complete", str(EXAMPLES / "sensor_masked_3d.json"), "--mask", str(bad_mask_file), "--rank", "2"])
        check("complete_non_binary_mask_exit_2", r.returncode == 2 and b"INVALID_PARAMETER" in r.stderr)

        # 40. audit --method ntucker passes exit 0 and fails tight threshold exit 3
        r_ok = run_cli(["audit", str(EXAMPLES / "fluorescence_eems_v.tns"), "--method", "ntucker", "--ranks", "3,3,3", "--max-error", "1e-2"])
        r_fail = run_cli(["audit", str(EXAMPLES / "fluorescence_eems_v.tns"), "--method", "ntucker", "--ranks", "2,2,2", "--max-error", "1e-9"])
        check("audit_ntucker_exit_0_and_3", r_ok.returncode == 0 and r_fail.returncode == 3)

        # 41. hyperspectral_cube_3d.tns (12x10x8 = 960 elements, mV) info & >8x compression
        r = run_cli(["tucker", str(EXAMPLES / "hyperspectral_cube_3d.tns"), "--ranks", "3,3,3", "--hooi", "--tol", "1e-12"])
        obj = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {}
        check(
            "hyperspectral_cube_tucker_compression",
            r.returncode == 0
            and obj.get("shape") == [12, 10, 8]
            and obj.get("compression_ratio", 0.0) > 8.0
            and obj.get("final_error", 1.0) < 1e-10
            and obj.get("audit", {}).get("certified") is True,
        )

        # 42. Reject duplicate .tns directive fail-closed exit 2
        r = run_cli(["info", "--stdin"], stdin_bytes=b"# SHAPE: 2\n# UNITS: V\n# UNITS: mV\n1, 2\n")
        check("reject_duplicate_tns_directive_exit_2", r.returncode == 2 and b"PARSE_ERROR" in r.stderr)

        # 43. Reject duplicate JSON object key fail-closed exit 2
        r = run_cli(["info", "--stdin"], stdin_bytes=b'{"scale": 1.0, "scale": 2.0, "data": [1, 2]}')
        check("reject_duplicate_json_key_exit_2", r.returncode == 2 and b"PARSE_ERROR" in r.stderr)

        # 44. Reject conflicting JSON explicit shape vs nested data shape exit 2
        r = run_cli(["info", "--stdin"], stdin_bytes=b'{"shape": [2, 3], "data": [[1, 2], [3, 4], [5, 6]]}')
        check("reject_json_shape_conflict_exit_2", r.returncode == 2 and b"SHAPE_MISMATCH" in r.stderr)

    print(f"CLI_CONTRACT_SUMMARY: {passed}/{passed + failed} passed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
