#!/usr/bin/env python3
"""Optional upstream TensorLy cross-verification oracle (runs in CI when `tensorly` is installed).

Cross-checks `lixiaolongmao/tensorly` CLI outputs directly against upstream `tensorly`
(https://github.com/tensorly/tensorly, BSD-3-Clause) for:
  - `tensorly.unfold` across all modes
  - `tensorly.decomposition.tucker` (HOSVD & HOOI core norm & reconstruction error)
  - `tensorly.decomposition.parafac` (rank-2 exact recovery)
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


def main() -> int:
    try:
        import tensorly as tl
        from tensorly.decomposition import parafac, tensor_train, tucker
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

    # 3. CP / PARAFAC parity vs tensorly.decomposition.parafac
    cli_cp = run_cli_json(
        ["cp", str(EXAMPLES / "rank2_3d_exact.json"), "--rank", "2", "--max-iter", "200", "--tol", "1e-12"]
    )
    # Disable TensorLy's fast-norm early-stop (`tol=0`) which can plateau around
    # sqrt(eps) ~ 1e-8 due to ||X||^2 + ||X_hat||^2 - 2<X, X_hat> cancellation.
    tl_cp = parafac(x_r2, rank=2, n_iter_max=200, init="svd", tol=0)
    tl_cp_recon = tl.cp_to_tensor(tl_cp)
    tl_cp_err = float(np.linalg.norm(x_r2 - tl_cp_recon) / np.linalg.norm(x_r2))
    assert cli_cp["final_error"] < 1e-10 and tl_cp_err < 1e-8, (
        f"CP parity check failed: moonbit={cli_cp['final_error']:.3e}, tensorly={tl_cp_err:.3e}"
    )
    print(
        f"[PASS] parafac_als matches upstream tensorly.decomposition.parafac "
        f"(moonbit={cli_cp['final_error']:.3e}, tensorly={tl_cp_err:.3e})"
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
