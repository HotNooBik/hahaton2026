"""Step 3: Train PLR-ResNet-MLP baselines (MSE vs Composite loss) on fold_0."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.reference import case01_reference as ref  # noqa: E402
from src.losses import compute_loss, decode_coeffs_to_s3, max_sigma_max_np  # noqa: E402
from src.models import ModelEMA, PLRResNetMLP  # noqa: E402

SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pack_s3_re_im(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract (N, 3, 2001) real and imaginary parts in FP32 for [S11, S21, S22]."""
    s3 = np.stack([s[:, :, 0, 0], s[:, :, 1, 0], s[:, :, 1, 1]], axis=1)
    return s3.real.astype(np.float32), s3.imag.astype(np.float32)


def decode_to_complex128(s_re: np.ndarray, s_im: np.ndarray) -> np.ndarray:
    """Assemble (N, 3, 2001) float arrays into (N, 2001, 2, 2) complex128."""
    s11 = s_re[:, 0, :].astype(np.float64) + 1j * s_im[:, 0, :].astype(np.float64)
    s21 = s_re[:, 1, :].astype(np.float64) + 1j * s_im[:, 1, :].astype(np.float64)
    s22 = s_re[:, 2, :].astype(np.float64) + 1j * s_im[:, 2, :].astype(np.float64)
    return ref.assemble_sparams(s11, s21, s22)


def load_fold0_tensors(device: torch.device) -> dict:
    """Load fold_0 train/val (never internal_test), fit StandardScaler on train, move to VRAM."""
    artifacts_dir = PROJECT_ROOT / "artifacts"
    fold0_dir = artifacts_dir / "fold0"

    splits = json.loads((artifacts_dir / "splits.json").read_text(encoding="utf-8"))
    fold0 = splits["folds"]["fold_0"]
    train_idx = np.asarray(fold0["train"], dtype=np.int64)
    val_idx = np.asarray(fold0["val"], dtype=np.int64)
    test_set = set(splits["internal_test"])
    assert len(set(train_idx.tolist()) & test_set) == 0
    assert len(set(val_idx.tolist()) & test_set) == 0

    with np.load(artifacts_dir / "dataset.npz") as ds:
        X_train_raw = ds["X"][train_idx].astype(np.float64)
        X_val_raw = ds["X"][val_idx].astype(np.float64)
        S_train = ds["S"][train_idx]
        S_val = ds["S"][val_idx]
        val_filenames = ds["filenames"][val_idx]

    scaler_mean = X_train_raw.mean(axis=0)
    scaler_std = X_train_raw.std(axis=0)
    scaler_std = np.where(scaler_std < 1e-12, 1.0, scaler_std)
    np.savez(fold0_dir / "scaler.npz", mean=scaler_mean, std=scaler_std)

    X_train_scaled = ((X_train_raw - scaler_mean) / scaler_std).astype(np.float32)
    X_val_scaled = ((X_val_raw - scaler_mean) / scaler_std).astype(np.float32)

    y_train_re, y_train_im = pack_s3_re_im(S_train)
    y_val_re, y_val_im = pack_s3_re_im(S_val)

    with np.load(fold0_dir / "svd.npz") as svd:
        mu = svd["mu"]
        Vh = svd["Vh"]
        sv = svd["singular_values"].astype(np.float32)
        r_c = int(svd["r_c"])

    c_scale = np.concatenate([sv, sv]) / math.sqrt(2.0 * len(train_idx))

    return {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "val_filenames": val_filenames,
        "X_val_raw": X_val_raw,
        "S_val": S_val,
        "X_train_t": torch.from_numpy(X_train_scaled).to(device),
        "X_val_t": torch.from_numpy(X_val_scaled).to(device),
        "y_train_re_t": torch.from_numpy(y_train_re).to(device),
        "y_train_im_t": torch.from_numpy(y_train_im).to(device),
        "y_val_re_t": torch.from_numpy(y_val_re).to(device),
        "y_val_im_t": torch.from_numpy(y_val_im).to(device),
        "mu_re_t": torch.from_numpy(mu.real.astype(np.float32)).to(device),
        "mu_im_t": torch.from_numpy(mu.imag.astype(np.float32)).to(device),
        "v_re_t": torch.from_numpy(Vh.real.astype(np.float32)).to(device),
        "v_im_t": torch.from_numpy(Vh.imag.astype(np.float32)).to(device),
        "c_scale_t": torch.from_numpy(c_scale.astype(np.float32)).to(device),
        "r_c": r_c,
    }


def _gpu_val_metrics(
    pred_re: torch.Tensor,
    pred_im: torch.Tensor,
    targ_re: torch.Tensor,
    targ_im: torch.Tensor,
) -> tuple[float, float]:
    """Fast GPU approximation of complex R^2 and magnitude MAE (verified in complex128 at end)."""
    num = ((pred_re - targ_re) ** 2 + (pred_im - targ_im) ** 2).sum()
    mean_re = targ_re.mean(dim=0, keepdim=True)
    mean_im = targ_im.mean(dim=0, keepdim=True)
    den = ((targ_re - mean_re) ** 2 + (targ_im - mean_im) ** 2).sum()
    r2 = float((1.0 - num / den).item())
    mag_pred = torch.sqrt(pred_re * pred_re + pred_im * pred_im + 1e-12)
    mag_targ = torch.sqrt(targ_re * targ_re + targ_im * targ_im + 1e-12)
    mae = float(torch.abs(mag_pred - mag_targ).mean().item())
    return r2, mae


def train_single_baseline(
    exp_name: str,
    loss_mode: str,
    data: dict,
    device: torch.device,
    epochs: int = 250,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 3e-3,
    patience: int = 50,
    sigma: float = 0.05,
) -> dict:
    set_seed(SEED)
    out_dir = PROJECT_ROOT / "artifacts" / "fold0" / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    r_c = data["r_c"]
    model = PLRResNetMLP(
        n_features=17,
        d_emb=16,
        hidden_dim=512,
        n_blocks=4,
        out_dim=2 * r_c,
        sigma=sigma,
        c_scale=data["c_scale_t"],
    ).to(device)
    ema = ModelEMA(model, decay=0.999)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    n_train = data["X_train_t"].shape[0]
    best_r2 = -1e9
    best_epoch = -1
    best_state = None
    no_improve = 0
    history = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = data["X_train_t"][idx]
            tre = data["y_train_re_t"][idx]
            tim = data["y_train_im_t"][idx]

            optimizer.zero_grad(set_to_none=True)
            c_pred = model(xb)
            pre, pim = decode_coeffs_to_s3(
                c_pred, data["mu_re_t"], data["mu_im_t"], data["v_re_t"], data["v_im_t"]
            )
            loss, _ = compute_loss(pre, pim, tre, tim, mode=loss_mode)
            if not torch.isfinite(loss):
                raise RuntimeError(f"{exp_name}: non-finite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            ema.update(model)

            epoch_loss += float(loss.detach())
            n_batches += 1

        scheduler.step()
        train_loss = epoch_loss / n_batches

        model.eval()
        with ema.applied_to(model), torch.no_grad():
            c_val = model(data["X_val_t"])
            vre, vim = decode_coeffs_to_s3(
                c_val, data["mu_re_t"], data["mu_im_t"], data["v_re_t"], data["v_im_t"]
            )
            val_loss_t, _ = compute_loss(
                vre, vim, data["y_val_re_t"], data["y_val_im_t"], mode=loss_mode
            )
            val_loss = float(val_loss_t.item())
            val_r2, val_mae = _gpu_val_metrics(vre, vim, data["y_val_re_t"], data["y_val_im_t"])

        cur_lr = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_r2": val_r2,
                "val_mag_mae": val_mae,
                "lr": cur_lr,
            }
        )

        if val_r2 > best_r2:
            best_r2 = val_r2
            best_epoch = epoch
            with ema.applied_to(model):
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            print(
                f"[{exp_name}] Ep {epoch:3d}/{epochs} | tr_loss={train_loss:.3e} | "
                f"val_loss={val_loss:.3e} | val_R2={val_r2:.6f} | MagMAE={val_mae:.3e} | best={best_r2:.6f}@{best_epoch}"
            )

        if epoch >= 200 and no_improve >= patience:
            print(f"[{exp_name}] Early stopping at epoch {epoch} (best={best_r2:.6f}@{best_epoch})")
            break

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_time_sec = time.perf_counter() - t0

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        c_val = model(data["X_val_t"])
        vre, vim = decode_coeffs_to_s3(
            c_val, data["mu_re_t"], data["mu_im_t"], data["v_re_t"], data["v_im_t"]
        )
        s_pred = decode_to_complex128(vre.cpu().numpy(), vim.cpu().numpy())

    assert np.isfinite(s_pred).all(), f"{exp_name}: NaN/Inf in val predictions"
    ref_metrics = ref.response_metrics(data["S_val"], s_pred)
    sse = ref.per_sample_squared_error(data["S_val"], s_pred)
    max_smax = max_sigma_max_np(s_pred)

    torch.save(
        {
            "arch": "PLRResNetMLP",
            "loss_mode": loss_mode,
            "r_c": r_c,
            "n_features": 17,
            "d_emb": 16,
            "hidden_dim": 512,
            "n_blocks": 4,
            "sigma": sigma,
            "state_dict": best_state,
        },
        out_dir / "best_model.pt",
    )
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    np.savez(
        out_dir / "val_predictions.npz",
        S_pred=s_pred,
        val_idx=data["val_idx"],
    )

    summary = {
        "name": exp_name,
        "arch": "PLRResNetMLP",
        "loss_mode": loss_mode,
        "r_c": r_c,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": int(best_epoch),
        "epochs_ran": int(len(history)),
        "train_time_sec": round(train_time_sec, 3),
        "val_r2": float(ref_metrics["r2"]),
        "val_magnitude_mae": float(ref_metrics["magnitude_mae"]),
        "val_sse_median": float(np.median(sse)),
        "val_sse_p95": float(np.percentile(sse, 95)),
        "val_sse_max": float(np.max(sse)),
        "max_sigma_max": max_smax,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[{exp_name}] DONE | R2={summary['val_r2']:.6f} | "
        f"MagMAE={summary['val_magnitude_mae']:.5f} | max_smax={max_smax:.5f} | "
        f"time={train_time_sec:.1f}s"
    )
    return summary


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda")

    data = load_fold0_tensors(device)
    print(f"Loaded fold_0 to VRAM | r_c={data['r_c']} | GPU={torch.cuda.get_device_name(0)}")

    s1 = train_single_baseline("baseline_mse", "mse", data, device)
    s2 = train_single_baseline("baseline_composite", "composite", data, device)
    print("Baseline comparison:")
    print(f"  baseline_mse       -> R2={s1['val_r2']:.6f}, MagMAE={s1['val_magnitude_mae']:.5f}")
    print(f"  baseline_composite -> R2={s2['val_r2']:.6f}, MagMAE={s2['val_magnitude_mae']:.5f}")


if __name__ == "__main__":
    main()
