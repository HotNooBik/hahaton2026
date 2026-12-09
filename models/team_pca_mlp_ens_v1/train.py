"""Train the PCA-MLP ensemble for Case 01 strictly on fold_0 train.

Data:    artifacts/dataset.npz   (X, f_hz, S, filenames)
Splits:  artifacts/splits.json   (folds.fold_0.train = 4000, folds.fold_0.val = 1000)
internal_test is never read here.

Pipeline:
  1. Standardize the 17 geometry parameters on train.
  2. Complex PCA (randomized SVD) of [S11, S21, S22] on train, k = 128.
  3. Train 10 residual MLPs (configurable via --seeds) on train; monitor fold_0 val only.
  4. Average the last `--swa` epochs (SWA), save weights + preproc + metadata.

Usage:
    python models/team_pca_mlp_ens_v1/train.py
    python models/team_pca_mlp_ens_v1/train.py --epochs 2 --seeds 1 --swa 0 --out-dir /tmp/smoke
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from layers import ResMLP  # noqa: E402
from ml.reference import case01_reference as ref  # noqa: E402
from src.hw_utils import save_train_meta  # noqa: E402


def complex_pca(y_train: np.ndarray, k: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Randomized complex SVD: mean (D,), Vh (k, D), singular values (k,)."""
    mean = y_train.mean(axis=0)
    yc = y_train - mean
    rng = np.random.default_rng(seed)
    n, d = yc.shape
    omega = rng.standard_normal((d, k)) + 1j * rng.standard_normal((d, k))
    q, _ = np.linalg.qr(yc @ omega)
    for _ in range(4):
        q, _ = np.linalg.qr(yc.conj().T @ q)
        q, _ = np.linalg.qr(yc @ q)
    b = q.conj().T @ yc
    _, sv, vh = np.linalg.svd(b, full_matrices=False)
    return mean, vh[:k], sv[:k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--fourier", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--p", type=float, default=0.0, help="PCA coefficient scaling exponent (0 = whiten)")
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--swa", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=20)
    ap.add_argument("--out-dir", type=Path, default=MODEL_DIR)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    with np.load(PROJECT_ROOT / "artifacts" / "dataset.npz") as ds:
        X = ds["X"].astype(np.float64)
        S = ds["S"]
        f_hz = ds["f_hz"].astype(np.float64)
    splits = json.loads((PROJECT_ROOT / "artifacts" / "splits.json").read_text(encoding="utf-8"))
    train_idx = np.asarray(splits["folds"]["fold_0"]["train"], dtype=np.int64)
    val_idx = np.asarray(splits["folds"]["fold_0"]["val"], dtype=np.int64)
    internal_test = set(int(i) for i in splits["internal_test"])
    assert not (set(train_idx.tolist()) & internal_test), "train/internal_test leakage"
    assert not (set(val_idx.tolist()) & internal_test), "val/internal_test leakage"
    assert len(train_idx) == 4000 and len(val_idx) == 1000

    y_train = S[train_idx][:, :, [0, 1, 1], [0, 0, 1]].reshape(len(train_idx), -1)
    y_val = S[val_idx][:, :, [0, 1, 1], [0, 0, 1]].reshape(len(val_idx), -1)
    S_val = S[val_idx].copy()

    x_mean = X[train_idx].mean(axis=0)
    x_std = X[train_idx].std(axis=0)
    xs = ((X - x_mean) / x_std).astype(np.float32)

    t_pca = time.perf_counter()
    pca_mean, pca_vh, pca_sv = complex_pca(y_train, args.k, seed=0)
    pca_seconds = time.perf_counter() - t_pca

    target_scale = (pca_sv / pca_sv[0]) ** args.p
    z_train = (y_train - pca_mean) @ pca_vh.conj().T / target_scale
    z_val = (y_val - pca_mean) @ pca_vh.conj().T / target_scale

    # PCA ceiling on val (how much error comes from compression alone).
    yc = y_val - pca_mean
    denom = np.sum(np.abs(yc - yc.mean(axis=0)) ** 2)
    trunc = (yc @ pca_vh.conj().T) @ pca_vh + pca_mean
    ceiling_val = float(1.0 - np.sum(np.abs(y_val - trunc) ** 2) / denom)

    def to_xy(z: np.ndarray) -> np.ndarray:
        z = z.astype(np.complex128)
        return np.concatenate([z.real, z.imag], axis=1).astype(np.float32)

    def decode(scaled: np.ndarray) -> np.ndarray:
        coef = (scaled[:, : args.k] + 1j * scaled[:, args.k :]) * target_scale
        return coef @ pca_vh + pca_mean

    def to_s(y: np.ndarray) -> np.ndarray:
        y3 = y.reshape(len(y), ref.N_FREQUENCIES, 3)
        return ref.assemble_sparams(y3[:, :, 0], y3[:, :, 1], y3[:, :, 2])

    xt = torch.tensor(xs[train_idx])
    ct = torch.tensor(to_xy(z_train))
    xv = torch.tensor(xs[val_idx])
    cv = torch.tensor(to_xy(z_val))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"device={device} | train={len(train_idx)} val={len(val_idx)} | "
        f"k={args.k} ceiling_val={ceiling_val:.8f} | pca={pca_seconds:.1f}s",
        flush=True,
    )

    history: list[dict] = []
    member_metrics: list[dict] = []
    state_files: list[str] = []
    n_params_per_member = 0
    t_train = time.perf_counter()

    for seed in range(args.seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = ResMLP(
            17, 2 * args.k, args.hidden, args.blocks, args.fourier, args.scale, args.dropout
        ).to(device)
        n_params_per_member = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.epochs, eta_min=args.lr * 1e-2
        )
        loss_fn = nn.MSELoss()
        xt_d, ct_d = xt.to(device), ct.to(device)
        xv_d, cv_d = xv.to(device), cv.to(device)
        avg: dict[str, torch.Tensor] | None = None
        t_seed = time.perf_counter()

        for epoch in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(len(xt_d), device=device)
            for i in range(0, len(perm), args.batch):
                idx = perm[i : i + args.batch]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(xt_d[idx]), ct_d[idx])
                loss.backward()
                opt.step()
            sched.step()

            if seed == 0 and (epoch % args.val_every == 0 or epoch == args.epochs):
                model.eval()
                with torch.no_grad():
                    out = model(xv_d)
                    val_loss = float(torch.mean((out - cv_d) ** 2).item())
                    val_pred = decode(out.cpu().numpy().astype(np.float64))
                m = ref.response_metrics(S_val, to_s(val_pred))
                history.append(
                    {
                        "epoch": epoch,
                        "train_loss": float(loss.item()),
                        "val_loss": val_loss,
                        "val_r2": float(m["r2"]),
                        "val_mag_mae": float(m["magnitude_mae"]),
                        "lr": float(sched.get_last_lr()[0]),
                    }
                )
                model.train()

            if args.swa and epoch > args.epochs - args.swa:
                now = {key: value.detach().clone() for key, value in model.state_dict().items()}
                if avg is None:
                    avg = now
                else:
                    for key in avg:
                        avg[key] += now[key]

        if avg is not None:
            for key in avg:
                avg[key] /= args.swa
            final_state = {key: value.detach().cpu() for key, value in avg.items()}
        else:
            final_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

        state_file = f"model_s{seed}.pt"
        torch.save(final_state, out_dir / state_file)
        state_files.append(state_file)

        model.load_state_dict(final_state)
        model.eval()
        with torch.no_grad():
            pred = decode(model(xv_d).cpu().numpy().astype(np.float64))
        m = ref.response_metrics(S_val, to_s(pred))
        member_metrics.append({"seed": seed, "r2": float(m["r2"]), "magnitude_mae": float(m["magnitude_mae"])})
        print(
            f"seed {seed}: {time.perf_counter() - t_seed:.0f}s | "
            f"val R2={m['r2']:.6f} MAE={m['magnitude_mae']:.6f}",
            flush=True,
        )
        del model, opt, sched, avg, final_state
        if device == "cuda":
            torch.cuda.empty_cache()

    train_seconds = time.perf_counter() - t_train

    # Ensemble = mean of member predictions.
    acc = torch.zeros(len(val_idx), 2 * args.k, device=device)
    for state_file in state_files:
        net = ResMLP(
            17, 2 * args.k, args.hidden, args.blocks, args.fourier, args.scale, args.dropout
        ).to(device)
        net.load_state_dict(torch.load(out_dir / state_file, map_location="cpu", weights_only=True))
        net.eval()
        with torch.no_grad():
            acc += net(xv_d)
    ensemble_scaled = (acc / len(state_files)).cpu().numpy().astype(np.float64)
    ensemble_metrics = ref.response_metrics(S_val, to_s(decode(ensemble_scaled)))
    print(
        f"ensemble: val R2={ensemble_metrics['r2']:.6f} "
        f"MAE={ensemble_metrics['magnitude_mae']:.6f}",
        flush=True,
    )

    np.savez(
        out_dir / "preproc.npz",
        x_mean=x_mean,
        x_std=x_std,
        pca_mean=pca_mean,
        pca_vh=pca_vh,
        pca_sv=pca_sv,
        target_scale=target_scale,
    )
    config = {
        "model_id": "team_pca_mlp_ens_v1",
        "k": args.k,
        "hidden": args.hidden,
        "blocks": args.blocks,
        "fourier": args.fourier,
        "scale": args.scale,
        "dropout": args.dropout,
        "p": args.p,
        "batch": args.batch,
        "lr": args.lr,
        "weight_decay": args.wd,
        "epochs": args.epochs,
        "seeds": args.seeds,
        "swa": args.swa,
        "state_files": state_files,
        "target_scale": target_scale.tolist(),
        "pca_seconds": pca_seconds,
        "train_seconds": train_seconds,
        "ceiling_val_r2": ceiling_val,
        "member_val_metrics": member_metrics,
        "ensemble_val_metrics": {
            "r2": float(ensemble_metrics["r2"]),
            "magnitude_mae": float(ensemble_metrics["magnitude_mae"]),
        },
        "n_params_per_member": n_params_per_member,
        "split": {
            "fold": "fold_0",
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "seed": 42,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    save_train_meta(
        out_dir,
        model_id="team_pca_mlp_ens_v1",
        display_name="PCA-MLP Ensemble v1",
        author="team",
        model_type="neural",
        architecture="PCA(128) + ResMLP ensemble (10)",
        description=(
            "Ensemble of 10 residual MLPs (384 hidden, 4 blocks, dropout 0.1) predicting 128 "
            "complex PCA coefficients of S11/S21/S22; PCA and scalers fit on fold_0 train."
        ),
        fold="fold_0",
        seed=42,
        train_time_sec=train_seconds,
        n_params=n_params_per_member,
        extra={
            "n_members": len(state_files),
            "n_params_total": n_params_per_member * len(state_files),
            "k": args.k,
            "epochs": args.epochs,
            "swa": args.swa,
            "pca_seconds": round(pca_seconds, 3),
            "ceiling_val_r2": ceiling_val,
        },
    )
    print(f"saved {out_dir} in {time.perf_counter() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
