#!/usr/bin/env python3
"""Optional upstream TensorLy cross-verification oracle (runs in CI when `tensorly` is installed).

Cross-checks `lixiaolongmao/tensorly` CLI outputs directly against upstream `tensorly`
(https://github.com/tensorly/tensorly, BSD-3-Clause) for:
  - `tensorly.unfold` across all modes
  - `tensorly.decomposition.tucker` (HOSVD & HOOI core norm & reconstruction error)
  - `tensorly.decomposition.non_negative_tucker` (12x10x8 hyperspectral cube)
  - `tensorly.decomposition.parafac` (rank-2 exact recovery & masked tensor completion)
  - `tensorly.decomposition.tensor_train` (TT-SVD reconstruction error & norm)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI = REPO_ROOT / "tools" / "tensorly.cjs"
EXAMPLES = REPO_ROOT / "examples"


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


def load_json_tensor(path: Path) -> np.ndarray:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return np.array(obj["data"], dtype=np.float64).reshape(obj["shape"], order=obj.get("order", "C"))


def load_tns_tensor(path: Path) -> np.ndarray:
    shape: list[int] = []
    scale = 1.0
    vals: list[float] = []
    for raw_ln in path.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith("#"):
            body = ln[1:].strip()
            if ":" in body:
                k, v = [p.strip() for p in body.split(":", 1)]
                ku = k.upper()
                if ku == "SHAPE":
                    shape = [int(x) for x in v.replace(",", " ").split()]
                elif ku == "SCALE":
                    scale = float(v)
        else:
            vals.extend(float(x) for x in ln.replace(",", " ").split())
    return np.array(vals, dtype=np.float64).reshape(shape) * scale


def main() -> int:
    try:
        import tensorly as tl
        from tensorly.cp_tensor import cp_norm as tl_cp_norm
        from tensorly.decomposition import (
            non_negative_parafac,
            non_negative_tucker_hals,
            parafac,
            tensor_train,
            tucker,
        )
        from tensorly.metrics.factors import congruence_coefficient as tl_congruence
        from tensorly.tucker_tensor import tucker_norm as tl_tucker_norm
    except ImportError as exc:
        print(f"ERROR: upstream `tensorly` package not installed: {exc}", file=sys.stderr)
        return 1

    tl.set_backend("numpy")
    x_r2 = load_json_tensor(EXAMPLES / "rank2_3d_exact.json")
    x4 = load_json_tensor(EXAMPLES / "spatiotemporal_4d.json")

    # 1. Unfold parity vs tensorly.unfold
    for m in range(3):
        cli_u = np.array(
            run_cli_json(["unfold", str(EXAMPLES / "rank2_3d_exact.json"), "--mode", str(m)])["matrix"],
            dtype=np.float64,
        )
        tl_u = tl.unfold(x_r2, mode=m)
        diff = float(np.max(np.abs(cli_u - tl_u)))
        assert diff < 1e-11, f"tensorly.unfold mode {m} diff={diff}"
    print("[PASS] unfold matches upstream tensorly.unfold (< 1e-11)")

    # 2. Tucker HOOI parity vs tensorly.decomposition.tucker
    cli_tuck = run_cli_json(
        ["tucker", str(EXAMPLES / "spatiotemporal_4d.json"), "--ranks", "2,2,2,2", "--hooi", "--tol", "1e-12"]
    )
    tl_core, tl_factors = tucker(x4, rank=[2, 2, 2, 2], n_iter_max=100, tol=1e-12)
    tl_recon = tl.tucker_to_tensor((tl_core, tl_factors))
    tl_err = float(np.linalg.norm(x4 - tl_recon) / np.linalg.norm(x4))
    err_diff = abs(cli_tuck["final_error"] - tl_err)
    assert err_diff < 1e-9, f"Tucker HOOI error drift vs tensorly: {err_diff}"
    print(f"[PASS] tucker_hooi matches upstream tensorly.decomposition.tucker (err_diff={err_diff:.3e})")

    # 3. CP / PARAFAC parity + factor congruence vs tensorly.decomposition.parafac
    cli_cp = run_cli_json(
        ["cp", str(EXAMPLES / "rank2_3d_exact.json"), "--rank", "2", "--max-iter", "200", "--tol", "1e-12"]
    )
    # Disable TensorLy's fast-norm early-stop (`tol=0`) which can plateau around
    # sqrt(eps) ~ 1e-8 due to ||X||^2 + ||X_hat||^2 - 2<X, X_hat> cancellation.
    tl_cp = parafac(x_r2, rank=2, n_iter_max=200, init="svd", tol=0)
    tl_cp_recon = tl.cp_to_tensor(tl_cp)
    tl_cp_err = float(np.linalg.norm(x_r2 - tl_cp_recon) / np.linalg.norm(x_r2))
    cli_cp_factors = [np.array(m, dtype=np.float64) for m in cli_cp["factors"]]
    cp_cong, _ = tl_congruence(cli_cp_factors, tl_cp[1], absolute_value=True)
    cli_cp_w = np.array(cli_cp["weights"], dtype=np.float64)
    cp_norm_ref = float(tl_cp_norm((cli_cp_w, cli_cp_factors)))
    assert cli_cp["final_error"] < 1e-10 and tl_cp_err < 1e-8 and cp_cong > 0.99999, (
        f"CP parity check failed: moonbit={cli_cp['final_error']:.3e}, tensorly={tl_cp_err:.3e}, cong={cp_cong:.6f}"
    )
    print(
        f"[PASS] parafac_als matches upstream tensorly.decomposition.parafac "
        f"(moonbit={cli_cp['final_error']:.3e}, tensorly={tl_cp_err:.3e}, congruence={cp_cong:.6f}, cp_norm={cp_norm_ref:.6f})"
    )

    # 3b. Non-Negative CP parity + physical factor congruence vs tensorly.decomposition.non_negative_parafac
    x_eem = load_tns_tensor(EXAMPLES / "fluorescence_eems_v.tns")
    cli_ncp = run_cli_json(
        ["ncp", str(EXAMPLES / "fluorescence_eems_v.tns"), "--rank", "3", "--max-iter", "350", "--tol", "1e-10"]
    )
    tl_ncp = non_negative_parafac(x_eem, rank=3, n_iter_max=350, init="svd", tol=1e-10)
    tl_ncp_recon = tl.cp_to_tensor(tl_ncp)
    tl_ncp_err = float(np.linalg.norm(x_eem - tl_ncp_recon) / np.linalg.norm(x_eem))
    cli_ncp_factors = [np.array(m, dtype=np.float64) for m in cli_ncp["factors"]]
    ncp_cong, _ = tl_congruence(cli_ncp_factors, tl_ncp[1], absolute_value=True)
    assert cli_ncp["final_error"] < 1e-6 and tl_ncp_err < 1e-3 and ncp_cong > 0.999, (
        f"NCP parity failed: moonbit={cli_ncp['final_error']:.3e}, tensorly={tl_ncp_err:.3e}, cong={ncp_cong:.6f}"
    )
    print(
        f"[PASS] non_negative_parafac matches upstream tensorly.decomposition.non_negative_parafac "
        f"(moonbit={cli_ncp['final_error']:.3e}, tensorly={tl_ncp_err:.3e}, factor_congruence={ncp_cong:.6f})"
    )

    # 4. Tensor-Train parity vs tensorly.decomposition.tensor_train
    cli_tt = run_cli_json(
        ["tt", str(EXAMPLES / "spatiotemporal_4d.json"), "--ranks", "1,2,3,2,1", "--tol", "0.0"]
    )
    tl_tt = tensor_train(x4, rank=[1, 2, 3, 2, 1])
    tl_tt_recon = tl.tt_to_tensor(tl_tt)
    tl_tt_err = float(np.linalg.norm(x4 - tl_tt_recon) / np.linalg.norm(x4))
    tt_diff = abs(cli_tt["final_error"] - tl_tt_err)
    assert tt_diff < 1e-11, f"TT-SVD drift vs tensorly: {tt_diff}"
    print(f"[PASS] tt_svd matches upstream tensorly.decomposition.tensor_train (err_diff={tt_diff:.3e})")

    # 5. Non-Negative Tucker parity vs tensorly.decomposition.non_negative_tucker_hals (12x10x8 hyperspectral cube)
    x_hyper = load_tns_tensor(EXAMPLES / "hyperspectral_cube_3d.tns")
    cli_nt = run_cli_json([
        "ntucker",
        str(EXAMPLES / "hyperspectral_cube_3d.tns"),
        "--ranks",
        "3,3,3",
        "--max-iter",
        "400",
        "--tol",
        "1e-9",
    ])
    tl_nt = non_negative_tucker_hals(x_hyper, rank=[3, 3, 3], n_iter_max=400, init="svd", tol=1e-9)
    tl_nt_recon = tl.tucker_to_tensor(tl_nt)
    tl_nt_err = float(np.linalg.norm(x_hyper - tl_nt_recon) / np.linalg.norm(x_hyper))
    cli_nt_core = np.array(cli_nt["core_data"], dtype=np.float64).reshape(cli_nt["ranks"])
    cli_nt_factors = [np.array(m, dtype=np.float64) for m in cli_nt["factors"]]
    tnorm_drift = abs(cli_nt["tucker_norm"] - float(tl_tucker_norm((cli_nt_core, cli_nt_factors)))) / float(np.linalg.norm(x_hyper))
    assert cli_nt["final_error"] < 1e-3 and tl_nt_err < 1e-2 and tnorm_drift < 1e-11, (
        f"Non-Negative Tucker HALS check failed: moonbit={cli_nt['final_error']:.3e}, tensorly_hals={tl_nt_err:.3e}, tnorm_drift={tnorm_drift:.3e}"
    )
    print(
        f"[PASS] non_negative_tucker matches upstream tensorly.decomposition.non_negative_tucker_hals "
        f"(moonbit={cli_nt['final_error']:.3e}, tensorly_hals={tl_nt_err:.3e}, tucker_norm_drift={tnorm_drift:.3e})"
    )

    # 6. Masked CP-ALS Tensor Completion parity vs tensorly.decomposition.parafac(..., mask=mask)
    x_masked = load_json_tensor(EXAMPLES / "sensor_masked_3d.json")
    mask_arr = load_json_tensor(EXAMPLES / "sensor_mask_3d.json")
    cli_comp = run_cli_json([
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
    tl_comp = parafac(x_masked, rank=2, mask=mask_arr, n_iter_max=400, init="svd", tol=0)
    tl_comp_recon = tl.cp_to_tensor(tl_comp)
    cli_comp_arr = np.array(cli_comp["completed_data"], dtype=np.float64).reshape(x_masked.shape)
    missing_diff = float(
        np.linalg.norm((cli_comp_arr - tl_comp_recon)[mask_arr == 0.0])
        / np.linalg.norm(tl_comp_recon[mask_arr == 0.0])
    )
    assert cli_comp["observed_rel_error"] < 1e-8 and missing_diff < 1e-6, (
        f"Masked CP completion drift vs tensorly: obs={cli_comp['observed_rel_error']:.3e}, missing_diff={missing_diff:.3e}"
    )
    print(
        f"[PASS] parafac_als_masked matches upstream tensorly.decomposition.parafac(mask=...) "
        f"(obs_err={cli_comp['observed_rel_error']:.3e}, missing_diff={missing_diff:.3e})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
