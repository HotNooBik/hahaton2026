"""Step 1: Environment check, .s2p dataset caching, and reproducible 5-fold + internal_test split."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.reference import case01_reference as ref  # noqa: E402

SEED = 42
_REF_GRID = ref.reference_grid()


def set_seed(seed: int = SEED) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_one_sample(path_str: str) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Read and validate one .s2p sample in a worker process."""
    path = Path(path_str)
    x, f_hz, s = ref.read_sample(path, reference_f_hz=_REF_GRID)
    if x.shape != (17,):
        raise ValueError(f"{path}: expected x shape (17,), got {x.shape}")
    if f_hz.shape != (ref.N_FREQUENCIES,):
        raise ValueError(f"{path}: expected f_hz shape ({ref.N_FREQUENCIES},), got {f_hz.shape}")
    if s.shape != (ref.N_FREQUENCIES, 2, 2):
        raise ValueError(f"{path}: expected s shape ({ref.N_FREQUENCIES}, 2, 2), got {s.shape}")
    if not np.allclose(f_hz, _REF_GRID, rtol=0.0, atol=1e-3):
        raise ValueError(f"{path}: frequency grid mismatch with atol=1e-3 Hz")
    if not (np.isfinite(x).all() and np.isfinite(f_hz).all() and np.isfinite(s).all()):
        raise ValueError(f"{path}: NaN/Inf detected")
    max_s12_s21 = float(np.max(np.abs(s[:, 0, 1] - s[:, 1, 0])))
    max_s11_s22 = float(np.max(np.abs(s[:, 0, 0] - s[:, 1, 1])))
    rel_path = str(path.resolve().relative_to(PROJECT_ROOT))
    return (
        rel_path,
        x.astype(np.float64, copy=False),
        f_hz.astype(np.float64, copy=False),
        s.astype(np.complex128, copy=False),
        max_s12_s21,
        max_s11_s22,
    )


def build_splits(n_samples: int, seed: int = SEED) -> dict:
    """Create disjoint internal_test (1000) and 5 CV folds (train=4000, val=1000)."""
    if n_samples != 6000:
        raise ValueError(f"Expected 6000 samples, got {n_samples}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    internal_test = np.sort(perm[:1000])
    dev = perm[1000:]

    folds = {}
    test_set = set(internal_test.tolist())
    for fold_idx in range(5):
        val_idx = np.sort(dev[fold_idx * 1000 : (fold_idx + 1) * 1000])
        val_set = set(val_idx.tolist())
        train_idx = np.sort(np.array([i for i in dev if i not in val_set], dtype=np.int64))
        train_set = set(train_idx.tolist())

        assert len(val_idx) == 1000
        assert len(train_idx) == 4000
        assert len(train_set & val_set) == 0
        assert len(train_set & test_set) == 0
        assert len(val_set & test_set) == 0
        assert len(train_set | val_set | test_set) == n_samples

        folds[f"fold_{fold_idx}"] = {
            "train": train_idx.tolist(),
            "val": val_idx.tolist(),
        }

    return {
        "seed": seed,
        "n_samples": n_samples,
        "internal_test": internal_test.tolist(),
        "folds": folds,
    }


def main() -> None:
    set_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    print("=== Environment Check ===")
    assert torch.cuda.is_available(), "CUDA must be available for Case 01 training."
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | GPU: {gpu_name}")

    print("=== Reference Self-Check ===")
    ref.self_check()

    data_dir = PROJECT_ROOT / "data"
    artifacts_dir = PROJECT_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(data_dir.rglob("*.s2p"))
    print(f"Found .s2p files: {len(files)}")
    if len(files) != 6000:
        raise RuntimeError(f"Expected 6000 .s2p files under {data_dir}, found {len(files)}")

    print("=== Reference Check on First .s2p ===")
    x0, f0, s0 = ref.read_sample(files[0], reference_f_hz=_REF_GRID)
    print(
        f"First file: {files[0].relative_to(PROJECT_ROOT)} | "
        f"x={x0.shape}, f={f0.shape}, s={s0.shape}, "
        f"max|S12-S21|={np.max(np.abs(s0[:, 0, 1] - s0[:, 1, 0])):.3e}"
    )

    t0 = time.perf_counter()
    n = len(files)
    X = np.empty((n, 17), dtype=np.float64)
    S = np.empty((n, ref.N_FREQUENCIES, 2, 2), dtype=np.complex128)
    filenames: list[str] = [""] * n
    f_ref: np.ndarray | None = None

    max_s12_s21 = 0.0
    max_s11_s22 = 0.0
    max_grid_diff = 0.0
    max_workers = min(16, os.cpu_count() or 8)

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for idx, (rel_path, x, f_hz, s, d12_21, d11_22) in enumerate(
            pool.map(_read_one_sample, (str(p) for p in files), chunksize=64)
        ):
            if f_ref is None:
                f_ref = f_hz.copy()
            else:
                diff = float(np.max(np.abs(f_hz - f_ref)))
                if diff > 1e-3:
                    raise ValueError(f"{rel_path}: grid diff {diff} > 1e-3 Hz")
                if diff > max_grid_diff:
                    max_grid_diff = diff
            X[idx] = x
            S[idx] = s
            filenames[idx] = rel_path
            if d12_21 > max_s12_s21:
                max_s12_s21 = d12_21
            if d11_22 > max_s11_s22:
                max_s11_s22 = d11_22

    assert f_ref is not None
    assert np.isfinite(X).all()
    assert np.isfinite(f_ref).all()
    assert np.isfinite(S).all()

    n_unique_x = int(np.unique(X, axis=0).shape[0])
    dataset_path = artifacts_dir / "dataset.npz"
    np.savez(
        dataset_path,
        X=X,
        f_hz=f_ref,
        S=S,
        filenames=np.asarray(filenames, dtype=str),
    )

    splits = build_splits(n_samples=n, seed=SEED)
    splits_path = artifacts_dir / "splits.json"
    splits_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")

    prep_time_sec = time.perf_counter() - t0
    meta = {
        "seed": SEED,
        "n_samples": n,
        "n_unique_x": n_unique_x,
        "n_frequencies": int(f_ref.shape[0]),
        "f_min_hz": float(f_ref[0]),
        "f_max_hz": float(f_ref[-1]),
        "max_grid_diff_hz": max_grid_diff,
        "max_reciprocity_diff_s12_s21": max_s12_s21,
        "max_symmetry_diff_s11_s22": max_s11_s22,
        "prep_time_sec": round(prep_time_sec, 3),
        "workers": max_workers,
        "hardware": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "numpy_version": np.__version__,
        },
    }
    meta_path = artifacts_dir / "prepare_metadata.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved {dataset_path} ({dataset_path.stat().st_size / 1024**2:.1f} MB)")
    print(f"Saved {splits_path} and {meta_path}")
    print(
        f"Unique X={n_unique_x}/{n} | max|S12-S21|={max_s12_s21:.3e} | "
        f"max|S11-S22|={max_s11_s22:.4f} | prep_time={prep_time_sec:.2f}s"
    )


if __name__ == "__main__":
    main()
