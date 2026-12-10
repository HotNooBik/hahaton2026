"""Reproducible training script for the 72-parameter guarded cross-coupling TZ head on fold_0 train."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hw_utils import save_train_meta  # noqa: E402
from src.inference import TARGET_F0_HZ, extract_transmission_zeros  # noqa: E402
from models.alexander_neurocm_guarded_podref_v1.calibration import CrossCouplingOffset, db  # noqa: E402
from models.alexander_neurocm_guarded_podref_v1.layers import FastNeuroCM, NOMINAL_CROSS, compute_omega_np  # noqa: E402


def _pack(s: np.ndarray) -> np.ndarray:
    return np.stack((s[..., 0, 0], s[..., 1, 0], s[..., 1, 1]), axis=1)


def _db_torch(s: torch.Tensor) -> torch.Tensor:
    return 20.0 * torch.log10(s.abs().clamp_min(1e-5))


def _raw_cm(cm: FastNeuroCM, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    re, im = cm(x, omega)
    return torch.complex(re, im)


def _focus_mask(freq: np.ndarray, truth_db: np.ndarray, base_db: np.ndarray) -> np.ndarray:
    mask = np.zeros(truth_db.shape, dtype=np.float32)
    for i, (actual, predicted) in enumerate(zip(truth_db, base_db)):
        tz_true = extract_transmission_zeros(freq, actual, prominence=1.0)
        tz_pred = extract_transmission_zeros(freq, predicted)
        indices = {
            rec["index"]
            for group in (tz_true, tz_pred)
            for side in group.values()
            for rec in side
        }
        for idx in indices:
            mask[i, np.abs(freq - freq[idx]) <= 0.8e6] = 1.0
    return mask


def _loss_terms(pred: torch.Tensor, truth: torch.Tensor, mask: torch.Tensor, f0: int) -> torch.Tensor:
    complex_mse = (pred - truth).abs().square().mean()
    residual_db = (_db_torch(pred[:, 1]) - _db_torch(truth[:, 1])).square()
    target_mse = residual_db[:, f0].mean()
    local_mse = (residual_db * mask).sum() / mask.sum().clamp_min(1.0)
    return torch.stack((complex_mse, target_mse, local_mse))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--local-weight", type=float, default=0.6)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    torch.manual_seed(2026)

    splits = json.loads((PROJECT_ROOT / "artifacts" / "splits.json").read_text(encoding="utf-8"))
    train_idx = np.asarray(splits["folds"]["fold_0"]["train"], dtype=np.int64)
    val_idx = np.asarray(splits["folds"]["fold_0"]["val"], dtype=np.int64)
    test_idx = np.asarray(splits["internal_test"], dtype=np.int64)
    assert len(set(train_idx.tolist()) & set(val_idx.tolist())) == 0
    assert len(set(train_idx.tolist()) & set(test_idx.tolist())) == 0

    with np.load(PROJECT_ROOT / "artifacts" / "dataset.npz") as ds:
        freq = ds["f_hz"].astype(np.float64)
        x_train = ds["X"][train_idx].astype(np.float64)
        s_train = _pack(ds["S"][train_idx]).astype(np.complex64)

    with np.load(MODEL_DIR / "scaler.npz") as scaler:
        mean = scaler["mean"].astype(np.float64)
        std = scaler["std"].astype(np.float64)

    base = torch.load(MODEL_DIR / "weights.pt", map_location="cpu", weights_only=True)
    cm_cfg = base["cm_config"]
    cm = FastNeuroCM(n_features=cm_cfg["n_features"], hidden_dim=cm_cfg["hidden_dim"])
    cm.load_state_dict(base["cm_state_dict"])
    cm.to(device).eval()
    for param in cm.parameters():
        param.requires_grad_(False)

    omega = torch.as_tensor(compute_omega_np(freq), dtype=torch.float32, device=device)
    f0 = int(np.argmin(np.abs(freq - TARGET_F0_HZ)))
    x_t = torch.as_tensor((x_train - mean) / std, dtype=torch.float32, device=device)
    s_t = torch.as_tensor(s_train, device=device)

    t0 = time.perf_counter()
    with torch.no_grad():
        cm_train = torch.cat([_raw_cm(cm, block, omega) for block in x_t.split(160)])
        mask_np = _focus_mask(freq, db(np.abs(s_train[:, 1])), db(np.abs(cm_train[:, 1].cpu().numpy())))
        mask_t = torch.as_tensor(mask_np, device=device)
        baseline = _loss_terms(cm_train, s_t, mask_t, f0).clamp_min(1e-9)

    offset = CrossCouplingOffset(cm.net, NOMINAL_CROSS).to(device)
    cm.net = offset
    optimizer = torch.optim.AdamW(offset.adjustment.parameters(), lr=6e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=5e-4)
    gen = torch.Generator(device=device).manual_seed(2026)

    history = []
    for epoch in range(1, args.epochs + 1):
        accum = torch.zeros(4, device=device)
        for batch in torch.randperm(len(x_t), device=device, generator=gen).split(64):
            optimizer.zero_grad(set_to_none=True)
            losses = _loss_terms(_raw_cm(cm, x_t[batch], omega), s_t[batch], mask_t[batch], f0)
            scaled = losses / baseline
            variation = offset.delta_fraction(x_t[batch]).square().mean()
            objective = scaled[0] + 0.15 * scaled[1] + args.local_weight * scaled[2] + 0.1 * variation
            objective.backward()
            torch.nn.utils.clip_grad_norm_(offset.adjustment.parameters(), 1.0)
            optimizer.step()
            accum += len(batch) * torch.cat((objective.detach().reshape(1), losses.detach()))
        schedule.step()
        obj_v, cmse_v, f0_v, notch_v = (accum / len(x_t)).cpu().tolist()
        history.append({
            "epoch": epoch,
            "train_loss": obj_v,
            "train_complex_mse": cmse_v,
            "train_f0_mse_db2": f0_v,
            "train_notch_mse_db2": notch_v,
        })

    elapsed = time.perf_counter() - t0
    torch.save(offset.adjustment.cpu().state_dict(), MODEL_DIR / "notch_couplings.pt")
    (MODEL_DIR / "notch_training_history.json").write_text(
        json.dumps(history, indent=2) + "\n",
        encoding="utf-8",
    )
    save_train_meta(
        MODEL_DIR,
        model_id=MODEL_DIR.name,
        display_name="FastNeuroCM + Guarded TZ & POD Reflections v1",
        author="alexander",
        model_type="hybrid",
        architecture="Fast Neuro-CM + guarded cross-coupling TZ head + POD reflections + tail calibration",
        description=(
            "Frozen FastNeuroCM/POD-TabM and tail calibration extended with a bounded 72-parameter "
            "cross-coupling TZ head (guarded inside TZ windows) and passive POD reflection merge in 12.68-12.78 GHz."
        ),
        fold="fold_0",
        seed=2026,
        train_time_sec=round(elapsed, 2),
        n_params=6685405,
        extra={
            "parent_model_id": "alexander_neurocm_tailcal_v1",
            "notch_head_parameters": 72,
            "notch_epochs": args.epochs,
            "notch_local_weight": args.local_weight,
            "notch_training_history": "notch_training_history.json",
        },
    )
    print(f"Saved notch_couplings.pt and train_meta.json in {elapsed:.1f}s on {device}")


if __name__ == "__main__":
    main()
