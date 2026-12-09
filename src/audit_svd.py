"""Step 2: Complex POD/SVD spectral compression audit on fold_0."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.reference import case01_reference as ref  # noqa: E402

RANKS = [80, 120, 160, 200, 250]


def pack_s3(s: np.ndarray) -> np.ndarray:
    """Pack (N, 2001, 2, 2) into (N, 6003) complex vector [S11, S21, S22]."""
    n, n_freq = s.shape[0], s.shape[1]
    out = np.empty((n, 3 * n_freq), dtype=np.complex128)
    out[:, :n_freq] = s[:, :, 0, 0]
    out[:, n_freq : 2 * n_freq] = s[:, :, 1, 0]
    out[:, 2 * n_freq :] = s[:, :, 1, 1]
    return out


def unpack_s3(y: np.ndarray, n_freq: int = ref.N_FREQUENCIES) -> np.ndarray:
    """Unpack (N, 6003) complex vector back into (N, 2001, 2, 2) via ref.assemble_sparams."""
    s11 = y[:, :n_freq]
    s21 = y[:, n_freq : 2 * n_freq]
    s22 = y[:, 2 * n_freq :]
    return ref.assemble_sparams(s11, s21, s22)


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    artifacts_dir = PROJECT_ROOT / "artifacts"
    fold0_dir = artifacts_dir / "fold0"
    fold0_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads((artifacts_dir / "splits.json").read_text(encoding="utf-8"))
    fold0 = splits["folds"]["fold_0"]
    train_idx = np.asarray(fold0["train"], dtype=np.int64)
    val_idx = np.asarray(fold0["val"], dtype=np.int64)
    assert len(set(train_idx) & set(splits["internal_test"])) == 0
    assert len(set(val_idx) & set(splits["internal_test"])) == 0

    with np.load(artifacts_dir / "dataset.npz") as ds:
        S_train = ds["S"][train_idx]
        S_val = ds["S"][val_idx]

    t0 = time.perf_counter()
    Y_train = pack_s3(S_train)
    Y_val = pack_s3(S_val)

    mu = Y_train.mean(axis=0)
    Y_train_centered = Y_train - mu

    # Exact full-precision complex128 SVD on CPU (21.7s on 28 cores; ortho_err ~ 2.4e-15)
    max_rank = max(RANKS)
    _, singular_values, Vh_full = np.linalg.svd(Y_train_centered, full_matrices=False)
    total_energy = float(np.sum(singular_values**2))

    gram = Vh_full[:max_rank] @ Vh_full[:max_rank].conj().T
    ortho_err = float(np.max(np.abs(gram - np.eye(max_rank, dtype=np.complex128))))
    assert ortho_err < 1e-11, f"Orthonormality check failed: {ortho_err}"
    Y_val_centered = Y_val - mu
    s21_true = S_val[:, :, 1, 0]
    abs_s21_true = np.abs(s21_true)
    pass_mask = abs_s21_true > 0.1
    stop_mask = abs_s21_true < 0.01

    audit_rows = []
    for r_c in RANKS:
        basis = Vh_full[:r_c]
        coeffs_val = Y_val_centered @ basis.conj().T
        Y_val_rec = mu + coeffs_val @ basis
        S_val_rec = unpack_s3(Y_val_rec)
        metrics = ref.response_metrics(S_val, S_val_rec)

        s21_rec = S_val_rec[:, :, 1, 0]
        mag_err_s21 = np.abs(np.abs(s21_rec) - abs_s21_true)
        mae_pass = float(np.mean(mag_err_s21[pass_mask])) if np.any(pass_mask) else 0.0
        mae_stop = float(np.mean(mag_err_s21[stop_mask])) if np.any(stop_mask) else 0.0
        explained_energy = float(np.sum(singular_values[:r_c] ** 2) / total_energy)

        row = {
            "r_c": r_c,
            "r2": float(metrics["r2"]),
            "magnitude_mae": float(metrics["magnitude_mae"]),
            "mae_s21_passband": mae_pass,
            "mae_s21_stopband": mae_stop,
            "explained_energy": explained_energy,
        }
        audit_rows.append(row)
        print(
            f"r_c={r_c:3d} | R2={row['r2']:.8f} | MagMAE={row['magnitude_mae']:.3e} | "
            f"PassMAE={mae_pass:.3e} | StopMAE={mae_stop:.3e} | Energy={explained_energy:.8f}"
        )

    selected = next(
        (row for row in audit_rows if row["magnitude_mae"] < 1e-4 and row["r2"] > 0.99999),
        None,
    )
    selected_rank = selected["r_c"] if selected is not None else 250
    selected_row = next(row for row in audit_rows if row["r_c"] == selected_rank)

    if selected_row["r2"] < 0.9999 or selected_row["magnitude_mae"] > 1e-3:
        raise RuntimeError(
            f"SVD audit failed quality threshold at r_c={selected_rank}: "
            f"R2={selected_row['r2']}, MagMAE={selected_row['magnitude_mae']}"
        )

    np.savez(
        fold0_dir / "svd.npz",
        mu=mu,
        Vh=Vh_full[:selected_rank],
        singular_values=singular_values[:selected_rank],
        r_c=np.int64(selected_rank),
    )

    audit_payload = {
        "fold": "fold_0",
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "ortho_error": ortho_err,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "selected_r_c": int(selected_rank),
        "selection_rule": "min r_c with magnitude_mae < 1e-4 and r2 > 0.99999 (fallback 250)",
        "ranks": audit_rows,
    }
    (fold0_dir / "svd_audit.json").write_text(
        json.dumps(audit_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Selected r_c={selected_rank} | saved artifacts/fold0/svd.npz & svd_audit.json")


if __name__ == "__main__":
    main()
