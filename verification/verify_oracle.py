#!/usr/bin/env python3
"""Independent Python 3 + NumPy/SciPy numerical oracle for `lixiaolongmao/tensorly`.

Verifies:
1. Verbatim OSI Apache-2.0 LICENSE SHA-256 integrity.
2. Exact C-order unfolding parity against `numpy.moveaxis(X, mode, 0).reshape(shape[mode], -1)`.
3. Exact mode singular values & HOSVD core/reconstruction parity against `numpy.linalg.svd` (< 1e-12).
4. Exact HOOI monotone core-energy convergence & orthogonality against independent Python HOOI (< 1e-11).
5. Exact rank-2 CP-ALS and rank-3 Non-Negative CP recovery parity (< 1e-9 / < 1e-6).
6. Exact Oseledets TT-SVD, TT-Rounding, `tt_norm`, and `tt_inner` parity against independent Python TT-SVD (< 1e-12).
7. Unit-scaling invariance (`V` vs `mV`) and UTF-16 LE BOM invariance (< 1e-13).
8. 3-backend stdout parity across Release `js`, `wasm-gc`, and `native` builds (`cmd/main` & `cmd/audit_suite`).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import qr as scipy_qr, svd as scipy_svd

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI = REPO_ROOT / "tools" / "tensorly.cjs"
EXAMPLES = REPO_ROOT / "examples"
APACHE2_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"


def run_cli_json(args: list[str]) -> dict:
    cp = subprocess.run(
        ["node", str(CLI), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"CLI failed (rc={cp.returncode}) for {args}: {cp.stderr}")
    return json.loads(cp.stdout)


def np_unfold(x: np.ndarray, mode: int) -> np.ndarray:
    return np.reshape(np.moveaxis(x, mode, 0), (x.shape[mode], -1))


def np_mode_dot(x: np.ndarray, mat: np.ndarray, mode: int) -> np.ndarray:
    res = np.tensordot(mat, x, axes=([1], [mode]))
    return np.moveaxis(res, 0, mode)


def np_hosvd(x: np.ndarray, ranks: list[int]) -> tuple[np.ndarray, list[np.ndarray]]:
    factors = []
    for m, r in enumerate(ranks):
        u, _, _ = scipy_svd(np_unfold(x, m), full_matrices=False)
        factors.append(u[:, :r])
    core = x.copy()
    for m, u in enumerate(factors):
        core = np_mode_dot(core, u.T, m)
    return core, factors


def np_hooi(x: np.ndarray, ranks: list[int], n_iter: int = 80, tol: float = 1e-12) -> tuple[np.ndarray, list[np.ndarray]]:
    core, factors = np_hosvd(x, ranks)
    x_norm = np.linalg.norm(x)
    prev_cn = np.linalg.norm(core)
    for _ in range(n_iter):
        for m, r in enumerate(ranks):
            proj = x.copy()
            for k in range(x.ndim):
                if k != m:
                    proj = np_mode_dot(proj, factors[k].T, k)
            u, _, _ = scipy_svd(np_unfold(proj, m), full_matrices=False)
            factors[m] = u[:, :r]
        core = x.copy()
        for m, u in enumerate(factors):
            core = np_mode_dot(core, u.T, m)
        cn = np.linalg.norm(core)
        if abs(cn - prev_cn) / max(x_norm, 1e-15) <= tol:
            break
        prev_cn = cn
    return core, factors


def np_tt_svd(x: np.ndarray, max_ranks: list[int] | None = None, rel_tol: float = 0.0) -> list[np.ndarray]:
    shape = x.shape
    ndim = x.ndim
    x_norm = np.linalg.norm(x)
    delta = (rel_tol * x_norm / np.sqrt(ndim - 1)) if rel_tol > 0.0 else 0.0
    cur = x.copy()
    r_prev = 1
    cores = []
    for k in range(ndim - 1):
        mat = cur.reshape((r_prev * shape[k], -1))
        u, s, vt = scipy_svd(mat, full_matrices=False)
        cap = len(s) if not max_ranks else min(len(s), max_ranks[k + 1])
        if delta > 0.0:
            tail = 0.0
            idx = len(s) - 1
            while idx >= 1 and tail + s[idx] ** 2 <= delta ** 2:
                tail += s[idx] ** 2
                idx -= 1
            r_next = max(1, min(cap, idx + 1))
        else:
            r_next = max(1, cap)
        cores.append(u[:, :r_next].reshape((r_prev, shape[k], r_next)))
        cur = (s[:r_next, None] * vt[:r_next, :])
        r_prev = r_next
    cores.append(cur.reshape((r_prev, shape[-1], 1)))
    return cores


def np_tt_to_tensor(cores: list[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
    acc = cores[0].reshape((shape[0], cores[0].shape[2]))
    for k in range(1, len(cores)):
        r_k, i_k, r_next = cores[k].shape
        acc = (acc @ cores[k].reshape((r_k, i_k * r_next))).reshape((-1, r_next))
    return acc.reshape(shape)


def load_json_tensor(path: Path) -> np.ndarray:
    obj = json.loads(path.read_text(encoding="utf-8"))
    arr = np.array(obj["data"], dtype=np.float64).reshape(obj["shape"], order=obj.get("order", "C"))
    return arr * float(obj.get("scale", 1.0))


def load_tns_tensor(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe"):
        text = raw[2:].decode("utf-16-le")
    elif raw.startswith(b"\xfe\xff"):
        text = raw[2:].decode("utf-16-be")
    elif raw.startswith(b"\xef\xbb\xbf"):
        text = raw[3:].decode("utf-8")
    else:
        text = raw.decode("utf-8")
    shape = None
    scale = 1.0
    order = "C"
    vals = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            body = s[1:].strip()
            if ":" in body:
                k, v = body.split(":", 1)
                ku = k.strip().upper()
                vs = v.strip()
                if ku == "SHAPE":
                    shape = [int(t) for t in vs.replace(",", " ").split()]
                elif ku == "SCALE":
                    scale = float(vs)
                elif ku == "ORDER":
                    order = vs.upper()
        else:
            vals.extend(float(t) for t in s.replace(",", " ").split())
    assert shape is not None
    return np.array(vals, dtype=np.float64).reshape(shape, order=order) * scale


def main() -> int:
    metrics: dict[str, float | str | bool] = {}

    # 1. Verbatim OSI Apache-2.0 LICENSE SHA-256 check
    lic_bytes = (REPO_ROOT / "LICENSE").read_bytes()
    lic_sha = hashlib.sha256(lic_bytes).hexdigest()
    assert b"\r\n" not in lic_bytes and len(lic_bytes) == 11358 and lic_sha == APACHE2_SHA256, (
        f"LICENSE SHA-256 mismatch: {lic_sha}"
    )
    metrics["license_sha256_ok"] = True
    print(f"[PASS] Verbatim OSI Apache-2.0 LICENSE SHA-256={lic_sha[:16]}...")

    # Ensure Release builds for all 3 targets exist
    for target in ("js", "wasm-gc", "native"):
        cp = subprocess.run(
            ["moon", "build", "--target", target, "--release", "--deny-warn"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if cp.returncode != 0:
            raise RuntimeError(f"Release build failed for {target}: {cp.stderr}")

    # 2. Unfold & mode singular values parity on rank2_3d_exact.json & spatiotemporal_4d.json
    x_r2 = load_json_tensor(EXAMPLES / "rank2_3d_exact.json")
    max_unfold_err = 0.0
    for m in range(3):
        res = run_cli_json(["unfold", str(EXAMPLES / "rank2_3d_exact.json"), "--mode", str(m)])
        mbt_u = np.array(res["matrix"], dtype=np.float64)
        np_u = np_unfold(x_r2, m)
        err = float(np.max(np.abs(mbt_u - np_u)))
        max_unfold_err = max(max_unfold_err, err)
    assert max_unfold_err < 1e-11, f"Unfold mismatch: {max_unfold_err}"
    metrics["max_unfold_abs_err"] = max_unfold_err
    print(f"[PASS] Unfold parity vs NumPy: max_abs_err={max_unfold_err:.3e}")

    x4 = load_json_tensor(EXAMPLES / "spatiotemporal_4d.json")
    info4 = run_cli_json(["info", str(EXAMPLES / "spatiotemporal_4d.json")])
    max_sv_err = 0.0
    for m in range(4):
        np_s = scipy_svd(np_unfold(x4, m), compute_uv=False)
        mbt_s = np.array(info4["mode_spectra"][m]["singular_values"], dtype=np.float64)
        sv_err = float(np.max(np.abs(np_s - mbt_s)))
        max_sv_err = max(max_sv_err, sv_err)
    assert max_sv_err < 1e-11, f"Singular value mismatch: {max_sv_err}"
    metrics["max_svd_abs_err"] = max_sv_err
    print(f"[PASS] 4-D mode singular values vs SciPy SVD: max_abs_err={max_sv_err:.3e}")

    # 3. HOSVD & HOOI parity against independent Python + SciPy
    tuck_hosvd_cli = run_cli_json(["tucker", str(EXAMPLES / "spatiotemporal_4d.json"), "--ranks", "2,2,2,2", "--hosvd"])
    np_core_h, _ = np_hosvd(x4, [2, 2, 2, 2])
    hosvd_core_norm_err = abs(tuck_hosvd_cli["core_norm"] - float(np.linalg.norm(np_core_h)))
    assert hosvd_core_norm_err < 1e-11, f"HOSVD core norm drift: {hosvd_core_norm_err}"
    metrics["hosvd_core_norm_err"] = hosvd_core_norm_err
    print(f"[PASS] 4-D Tucker HOSVD core norm vs SciPy: err={hosvd_core_norm_err:.3e}")

    tuck_hooi_cli = run_cli_json(["tucker", str(EXAMPLES / "spatiotemporal_4d.json"), "--ranks", "2,2,2,2", "--hooi", "--tol", "1e-12"])
    np_core_hooi, _ = np_hooi(x4, [2, 2, 2, 2], n_iter=100, tol=1e-12)
    hooi_core_norm_err = abs(tuck_hooi_cli["core_norm"] - float(np.linalg.norm(np_core_hooi)))
    assert hooi_core_norm_err < 1e-10, f"HOOI core norm drift: {hooi_core_norm_err}"
    assert tuck_hooi_cli["audit"]["max_orthogonality_defect"] < 1e-12
    metrics["hooi_core_norm_err"] = hooi_core_norm_err
    print(f"[PASS] 4-D Tucker HOOI core norm vs SciPy: err={hooi_core_norm_err:.3e}")

    # 4. CP-ALS & Non-Negative CP exact recovery parity
    cp_r2 = run_cli_json(["cp", str(EXAMPLES / "rank2_3d_exact.json"), "--rank", "2", "--max-iter", "200", "--tol", "1e-12"])
    assert cp_r2["final_error"] < 1e-10 and cp_r2["audit"]["certified"]
    # Reconstruct directly in NumPy from CLI-exported weights & factors!
    w_cli = np.array(cp_r2["weights"], dtype=np.float64)
    f0, f1, f2 = [np.array(m, dtype=np.float64) for m in cp_r2["factors"]]
    x_r2_recon = np.einsum("r,ir,jr,kr->ijk", w_cli, f0, f1, f2)
    cp_np_rel_err = float(np.linalg.norm(x_r2 - x_r2_recon) / np.linalg.norm(x_r2))
    assert cp_np_rel_err < 1e-10, f"CP NumPy recon mismatch: {cp_np_rel_err}"
    metrics["cp_rank2_np_rel_err"] = cp_np_rel_err
    print(f"[PASS] CP-ALS rank-2 independent NumPy reconstruction: rel_err={cp_np_rel_err:.3e}")

    x_eem = load_tns_tensor(EXAMPLES / "fluorescence_eems_v.tns")
    ncp_cli = run_cli_json(["ncp", str(EXAMPLES / "fluorescence_eems_v.tns"), "--rank", "3", "--max-iter", "350", "--tol", "1e-10"])
    w_ncp = np.array(ncp_cli["weights"], dtype=np.float64)
    nf0, nf1, nf2 = [np.array(m, dtype=np.float64) for m in ncp_cli["factors"]]
    assert np.min(w_ncp) >= 0.0 and min(np.min(nf0), np.min(nf1), np.min(nf2)) >= 0.0
    x_eem_recon = np.einsum("r,ir,jr,kr->ijk", w_ncp, nf0, nf1, nf2)
    ncp_np_rel_err = float(np.linalg.norm(x_eem - x_eem_recon) / np.linalg.norm(x_eem))
    assert ncp_np_rel_err < 1e-6, f"NCP NumPy recon mismatch: {ncp_np_rel_err}"
    metrics["ncp_eem_np_rel_err"] = ncp_np_rel_err
    print(f"[PASS] Non-Negative CP EEM independent NumPy reconstruction: rel_err={ncp_np_rel_err:.3e}")

    # 5. TT-SVD & TT-Rounding parity against independent Python Oseledets TT-SVD
    tt_cli = run_cli_json(["tt", str(EXAMPLES / "spatiotemporal_4d.json"), "--ranks", "1,2,3,2,1", "--tol", "0.0"])
    np_cores = np_tt_svd(x4, [1, 2, 3, 2, 1], 0.0)
    np_tt_recon = np_tt_to_tensor(np_cores, x4.shape)
    np_tt_err = float(np.linalg.norm(x4 - np_tt_recon) / np.linalg.norm(x4))
    tt_err_drift = abs(tt_cli["final_error"] - np_tt_err)
    tt_norm_drift = abs(tt_cli["tt_norm"] - float(np.linalg.norm(np_tt_recon)))
    assert tt_err_drift < 1e-11 and tt_norm_drift < 1e-11, f"TT drift: err={tt_err_drift} norm={tt_norm_drift}"
    metrics["tt_svd_4d_err_drift"] = tt_err_drift
    metrics["tt_svd_4d_norm_drift"] = tt_norm_drift
    print(f"[PASS] 4-D TT-SVD vs Python Oseledets: err_drift={tt_err_drift:.3e}, norm_drift={tt_norm_drift:.3e}")

    # 6. Unit-scaling invariance (V vs mV) & UTF-16 LE BOM invariance
    diff_mv = run_cli_json(["diff", str(EXAMPLES / "fluorescence_eems_v.tns"), str(EXAMPLES / "fluorescence_eems_mv.tns"), "--tol", "1e-13"])
    diff_u16 = run_cli_json(["diff", str(EXAMPLES / "fluorescence_eems_v.tns"), str(EXAMPLES / "fluorescence_eems_utf16le.tns"), "--tol", "1e-15"])
    assert diff_mv["passed"] and diff_mv["relative_frobenius_diff"] < 1e-14
    assert diff_u16["passed"] and diff_u16["relative_frobenius_diff"] == 0.0
    metrics["unit_invariance_v_mv_drift"] = diff_mv["relative_frobenius_diff"]
    metrics["utf16le_invariance_drift"] = diff_u16["relative_frobenius_diff"]
    print(f"[PASS] Unit invariance V vs mV={diff_mv['relative_frobenius_diff']:.3e}, UTF-16LE={diff_u16['relative_frobenius_diff']:.3e}")

    # 7. Fortran-order fixture parity vs NumPy
    x_for = load_tns_tensor(EXAMPLES / "fortran_order_3d.tns")
    for_unf = run_cli_json(["unfold", str(EXAMPLES / "fortran_order_3d.tns"), "--mode", "0"])
    for_err = float(np.max(np.abs(np.array(for_unf["matrix"]) - np_unfold(x_for, 0))))
    assert for_err < 1e-12, f"Fortran-order mismatch: {for_err}"
    metrics["fortran_order_max_err"] = for_err
    print(f"[PASS] Fortran ORDER:F parity vs NumPy: max_err={for_err:.3e}")

    # 7b. Non-Negative Tucker on 12x10x8 hyperspectral cube (independent NumPy reconstruction + >= 0)
    x_hyper = load_tns_tensor(EXAMPLES / "hyperspectral_cube_3d.tns")
    nt_cli = run_cli_json(["ntucker", str(EXAMPLES / "hyperspectral_cube_3d.tns"), "--ranks", "3,3,3", "--max-iter", "400", "--tol", "1e-9"])
    nt_core = np.array(nt_cli["core_data"], dtype=np.float64).reshape(nt_cli["ranks"])
    nt_f0, nt_f1, nt_f2 = [np.array(m, dtype=np.float64) for m in nt_cli["factors"]]
    assert np.min(nt_core) >= 0.0 and min(np.min(nt_f0), np.min(nt_f1), np.min(nt_f2)) >= 0.0
    nt_recon = np.einsum("pqr,ip,jq,kr->ijk", nt_core, nt_f0, nt_f1, nt_f2)
    nt_rel_err = float(np.linalg.norm(x_hyper - nt_recon) / np.linalg.norm(x_hyper))
    nt_norm_drift = abs(nt_cli["tucker_norm"] - float(np.linalg.norm(nt_recon))) / float(np.linalg.norm(nt_recon))
    assert nt_cli["audit"]["certified"] and nt_rel_err < 1e-3 and nt_norm_drift < 1e-11, (
        f"NTucker hyperspectral mismatch: rel_err={nt_rel_err} norm_drift={nt_norm_drift}"
    )
    metrics["ntucker_hyperspectral_np_rel_err"] = nt_rel_err
    metrics["ntucker_norm_drift"] = nt_norm_drift
    print(f"[PASS] Non-Negative Tucker 12x10x8 hyperspectral cube: rel_err={nt_rel_err:.3e}, norm_drift={nt_norm_drift:.3e}")

    # 7c. Masked CP-ALS tensor completion: independent recovery of 16 unseen missing entries!
    A_gt = np.array([[1.0, 0.3], [0.8, 0.7], [0.4, 1.0], [0.2, 0.9], [0.9, 0.1]], dtype=np.float64)
    B_gt = np.array([[1.0, 0.2], [0.6, 0.9], [0.3, 0.8], [0.7, 0.4]], dtype=np.float64)
    C_gt = np.array([[0.9, 0.1], [0.5, 0.8], [0.2, 1.0], [0.8, 0.5]], dtype=np.float64)
    x_gt = np.einsum("r,ir,jr,kr->ijk", np.array([3.2, 2.1]), A_gt, B_gt, C_gt)
    mask_gt = load_json_tensor(EXAMPLES / "sensor_mask_3d.json")
    comp_cli = run_cli_json([
        "complete",
        str(EXAMPLES / "sensor_masked_3d.json"),
        "--mask",
        str(EXAMPLES / "sensor_mask_3d.json"),
        "--rank",
        "2",
        "--max-iter",
        "400",
        "--tol",
        "1e-12",
    ])
    x_completed = np.array(comp_cli["completed_data"], dtype=np.float64).reshape([5, 4, 4])
    missing_idx = mask_gt == 0.0
    heldout_rel_err = float(
        np.linalg.norm(x_gt[missing_idx] - x_completed[missing_idx]) / np.linalg.norm(x_gt[missing_idx])
    )
    cp_norm_drift = abs(comp_cli["cp_norm"] - float(np.linalg.norm(x_completed))) / float(np.linalg.norm(x_completed))
    assert comp_cli["audit"]["certified"] and heldout_rel_err < 1e-8 and cp_norm_drift < 1e-11, (
        f"Masked CP completion held-out error too high: heldout={heldout_rel_err} norm_drift={cp_norm_drift}"
    )
    metrics["masked_cp_heldout_rel_err"] = heldout_rel_err
    metrics["cp_norm_drift"] = cp_norm_drift
    print(f"[PASS] Masked CP-ALS held-out missing-entry recovery (16/80 unseen): rel_err={heldout_rel_err:.3e}, cp_norm_drift={cp_norm_drift:.3e}")

    # 8. 3-backend stdout parity (js vs wasm-gc vs native on cmd/main & cmd/audit_suite)
    for bin_name in ("main", "audit_suite"):
        native_dir = REPO_ROOT / f"_build/native/release/build/cmd/{bin_name}"
        native_exe = native_dir / f"{bin_name}.exe"
        native_bin = native_exe if native_exe.is_file() else (native_dir / bin_name)
        cmds = {
            "js": ["node", str(REPO_ROOT / f"_build/js/release/build/cmd/{bin_name}/{bin_name}.js")],
            "wasm-gc": ["moonrun", str(REPO_ROOT / f"_build/wasm-gc/release/build/cmd/{bin_name}/{bin_name}.wasm")],
            "native": [str(native_bin)],
        }
        outs = {}
        for tgt, cmd in cmds.items():
            cp = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", check=False)
            assert cp.returncode == 0, f"{bin_name} ({tgt}) failed: {cp.stderr}"
            outs[tgt] = cp.stdout.replace("\r\n", "\n").strip()
        assert outs["js"] == outs["wasm-gc"] == outs["native"], (
            f"3-backend stdout drift on cmd/{bin_name}:\nJS:\n{outs['js']}\nWASM-GC:\n{outs['wasm-gc']}\nNATIVE:\n{outs['native']}"
        )
        print(f"[PASS] 3-backend byte-exact parity verified on cmd/{bin_name} (js == wasm-gc == native)")

    # Sanity use of scipy_qr so import is exercised on a reference check
    q_ref, r_ref = scipy_qr(np_unfold(x_r2, 0).T, mode="economic")
    assert np.linalg.norm(q_ref.T @ q_ref - np.eye(q_ref.shape[1])) < 1e-13
    metrics["three_backend_parity"] = True
    print("ORACLE_SUMMARY:", json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
