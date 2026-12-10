"""3-stage training script for server_neurocm_tz_v2 on fold_0."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.reference import case01_reference as ref  # noqa: E402
from models.server_neurocm_tz_v2.calibration import (  # noqa: E402
    TailRegions,
    apply_tail_calibrator,
    build_amp_mlp_from_state,
    fit_tail_calibrator,
)
from models.server_neurocm_tz_v2.layers import (  # noqa: E402
    CompactResidualPOD,
    DispersiveNeuroCM,
    ModelEMA,
    PriorityFreqMasks,
    compute_omega_np,
    compute_priority_loss,
    decode_s11_s22_coeffs,
    project_passivity_np,
)
from models.server_neurocm_tz_v2.metrics import compute_val_selection_metrics  # noqa: E402
from src.hw_utils import save_train_meta  # noqa: E402

MODEL_ID = "server_neurocm_tz_v2"
SEEDS = [42, 137, 2026]
CM_EPOCHS = 280
R_S11 = 64


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _pack_s3_re_im(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s3 = np.stack([s[:, :, 0, 0], s[:, :, 1, 0], s[:, :, 1, 1]], axis=1)
    return s3.real.astype(np.float32), s3.imag.astype(np.float32)


def _assemble_complex128(s_c: np.ndarray) -> np.ndarray:
    return ref.assemble_sparams(s_c[:, 0, :], s_c[:, 1, :], s_c[:, 2, :])


def _gpu_val_metrics(
    pred_re: torch.Tensor, pred_im: torch.Tensor, targ_re: torch.Tensor, targ_im: torch.Tensor
) -> tuple[float, float]:
    num = ((pred_re - targ_re) ** 2 + (pred_im - targ_im) ** 2).sum()
    mean_re = targ_re.mean(dim=0, keepdim=True)
    mean_im = targ_im.mean(dim=0, keepdim=True)
    den = ((targ_re - mean_re) ** 2 + (targ_im - mean_im) ** 2).sum()
    r2 = float((1.0 - num / den).item())
    mag_pred = torch.sqrt(pred_re * pred_re + pred_im * pred_im + 1e-12)
    mag_targ = torch.sqrt(targ_re * targ_re + targ_im * targ_im + 1e-12)
    mae = float(torch.abs(mag_pred - mag_targ).mean().item())
    return r2, mae


def _batched_cm_eval_complex128(
    cm: DispersiveNeuroCM, x_t: torch.Tensor, omega_t: torch.Tensor, batch_size: int = 250
) -> np.ndarray:
    chunks = []
    cm.eval()
    with torch.no_grad():
        for st in range(0, x_t.shape[0], batch_size):
            sc = cm(x_t[st : st + batch_size], omega_t, return_complex128=True)
            chunks.append(sc.cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.complex128)


def _batched_cm_eval_re_im(
    cm: DispersiveNeuroCM, x_t: torch.Tensor, omega_t: torch.Tensor, batch_size: int = 250
) -> tuple[torch.Tensor, torch.Tensor]:
    re_list, im_list = [], []
    with torch.no_grad():
        for st in range(0, x_t.shape[0], batch_size):
            r, im = cm(x_t[st : st + batch_size], omega_t, return_complex128=False)
            re_list.append(r)
            im_list.append(im)
    return torch.cat(re_list, dim=0), torch.cat(im_list, dim=0)


def _set_warmup_cosine_lr(
    opt: torch.optim.Optimizer,
    ep: int,
    warmup: int,
    total: int,
    lr_start: float,
    lr_max: float,
    lr_min: float,
) -> float:
    if ep <= warmup:
        lr = lr_start + (lr_max - lr_start) * ((ep - 1) / max(1, warmup - 1)) if warmup > 1 else lr_max
    else:
        t = (ep - warmup) / max(1, total - warmup)
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * t))
    for pg in opt.param_groups:
        pg["lr"] = lr
    return lr


def _curriculum_ramps(ep: int) -> tuple[float, float]:
    if ep <= 25:
        return 0.0, 0.0
    if ep <= 90:
        alpha = (ep - 25) / 65.0
        return alpha, alpha
    return 1.0, 1.0


def train_single_cm(
    *,
    seed: int,
    cm_config: dict,
    x_tr_t: torch.Tensor,
    y_tr_re_t: torch.Tensor,
    y_tr_im_t: torch.Tensor,
    x_val_t: torch.Tensor,
    y_val_re_t: torch.Tensor,
    y_val_im_t: torch.Tensor,
    s_val_true: np.ndarray,
    f_hz: np.ndarray,
    omega_t: torch.Tensor,
    masks: PriorityFreqMasks,
    epochs: int = CM_EPOCHS,
    record_history: bool = False,
) -> tuple[dict, dict, list[dict], int]:
    set_seed(seed)
    device = x_tr_t.device
    cm = DispersiveNeuroCM(**cm_config).to(device)
    ema = ModelEMA(cm, decay=0.996)
    opt = torch.optim.AdamW(cm.parameters(), lr=1.5e-3, weight_decay=1e-4)

    n_train = x_tr_t.shape[0]
    best_state = None
    best_score = 1e9
    best_r2_fallback = -1e9
    best_priority_metrics: dict = {}
    running_loss: float | None = None
    skipped_batches = 0
    history_rows: list[dict] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        lr = _set_warmup_cosine_lr(opt, ep, warmup=15, total=epochs, lr_start=1e-4, lr_max=1.5e-3, lr_min=1e-5)
        db_ramp, gd_ramp = _curriculum_ramps(ep)

        cm.train()
        perm = torch.randperm(n_train, device=device)
        tr_loss_sum = 0.0
        n_b = 0
        for st in range(0, n_train, 64):
            idx = perm[st : st + 64]
            opt.zero_grad(set_to_none=True)
            (pre, pim), reg = cm(x_tr_t[idx], omega_t, return_complex128=False, return_reg=True)
            loss, _ = compute_priority_loss(
                pre, pim, y_tr_re_t[idx], y_tr_im_t[idx], masks, reg=reg,
                db_ramp=db_ramp, gd_ramp=gd_ramp,
            )
            if not torch.isfinite(loss):
                skipped_batches += 1
                opt.zero_grad(set_to_none=True)
                continue
            loss_val = float(loss.detach())
            if ep > 20 and running_loss is not None and loss_val > 10.0 * running_loss:
                skipped_batches += 1
                opt.zero_grad(set_to_none=True)
                continue

            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(cm.parameters(), 1.0))
            if ep > 20 and (not math.isfinite(gnorm) or gnorm > 50.0):
                skipped_batches += 1
                opt.zero_grad(set_to_none=True)
                continue

            opt.step()
            ema.update(cm)
            running_loss = loss_val if running_loss is None else (0.95 * running_loss + 0.05 * loss_val)
            tr_loss_sum += loss_val
            n_b += 1

        cm.eval()
        with ema.applied_to(cm), torch.no_grad():
            vre, vim = _batched_cm_eval_re_im(cm, x_val_t, omega_t)
            vloss_t, _ = compute_priority_loss(
                vre, vim, y_val_re_t, y_val_im_t, masks, reg=None,
                db_ramp=1.0, gd_ramp=1.0,
            )
            vloss = float(vloss_t.item())
            vr2, vmae = _gpu_val_metrics(vre, vim, y_val_re_t, y_val_im_t)

        eval_full = (ep % 10 == 0) or (ep >= epochs - 30 and ep % 2 == 0) or (ep == epochs)
        sel_score = None
        tz_f1 = None
        pb_gd = None
        if eval_full:
            with ema.applied_to(cm):
                s_c = _batched_cm_eval_complex128(cm, x_val_t, omega_t)
            s_pred = project_passivity_np(_assemble_complex128(s_c))
            pm = compute_val_selection_metrics(s_val_true, s_pred, f_hz)
            sel_score = pm["val_select_score"]
            tz_f1 = pm["tz_f1"]
            pb_gd = pm["pb_gd_mae_ns"]
            vr2 = pm["r2"]
            vmae = pm["mag_mae"]

            improved = False
            if vr2 >= 0.9990:
                if sel_score < best_score:
                    improved = True
            elif best_state is None or (best_score >= 1e8 and vr2 > best_r2_fallback):
                best_r2_fallback = vr2
                improved = True

            if improved:
                if vr2 >= 0.9990:
                    best_score = sel_score
                best_priority_metrics = pm
                with ema.applied_to(cm):
                    best_state = {k: v.detach().cpu().clone() for k, v in cm.state_dict().items()}

        if record_history:
            history_rows.append({
                "epoch": ep,
                "stage": f"stage1_cm_seed{seed}",
                "lr": lr,
                "train_loss": tr_loss_sum / max(1, n_b),
                "val_loss": vloss,
                "val_r2": vr2,
                "val_mag_mae": vmae,
                "val_select_score": sel_score,
                "val_tz_f1": tz_f1,
                "val_pb_gd_ns": pb_gd,
            })

        if ep == 1 or ep % 20 == 0 or ep == epochs:
            s_str = f"score={sel_score:.4f} tzF1={tz_f1:.4f} gd={pb_gd:.3f}ns" if sel_score is not None else ""
            print(
                f"[CM seed={seed}] Ep {ep:3d}/{epochs} | lr={lr:.2e} | tr={tr_loss_sum/max(1,n_b):.3e} | "
                f"R2={vr2:.6f} MAE={vmae:.5f} | {s_str} | best_score={best_score:.4f} | skip={skipped_batches}",
                flush=True,
            )

    assert best_state is not None
    print(
        f"[CM seed={seed} DONE in {time.perf_counter()-t0:.1f}s] "
        f"R2={best_priority_metrics['r2']:.6f} MAE={best_priority_metrics['mag_mae']:.5f} "
        f"tzF1={best_priority_metrics['tz_f1']:.4f} tzP95={best_priority_metrics['tz_shift_p95_mhz']:.3f}MHz "
        f"gdMAE={best_priority_metrics['pb_gd_mae_ns']:.3f}ns score={best_priority_metrics['val_select_score']:.4f} "
        f"skipped={skipped_batches}",
        flush=True,
    )
    return best_state, best_priority_metrics, history_rows, skipped_batches


def train_strided_oof_cm(
    *,
    fold_id: int,
    seed: int,
    cm_config: dict,
    x_tr_t: torch.Tensor,
    y_tr_re_t: torch.Tensor,
    y_tr_im_t: torch.Tensor,
    x_ho_t: torch.Tensor,
    omega_t: torch.Tensor,
    masks: PriorityFreqMasks,
    epochs: int = 200,
) -> np.ndarray:
    """Fast strided DispersiveNeuroCM training for leak-free 3-fold OOF S21 predictions."""
    set_seed(seed)
    device = x_tr_t.device
    cm = DispersiveNeuroCM(**cm_config).to(device)
    ema = ModelEMA(cm, decay=0.996)
    opt = torch.optim.AdamW(cm.parameters(), lr=1.5e-3, weight_decay=1e-4)
    n_train = x_tr_t.shape[0]
    running_loss: float | None = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        _set_warmup_cosine_lr(opt, ep, warmup=12, total=epochs, lr_start=1e-4, lr_max=1.5e-3, lr_min=1e-5)
        db_ramp, gd_ramp = _curriculum_ramps(int(round(ep * (CM_EPOCHS / epochs))))
        stride = 4 if ep <= int(0.85 * epochs) else 1

        cm.train()
        perm = torch.randperm(n_train, device=device)
        tr_sum = 0.0
        n_b = 0
        for st in range(0, n_train, 64):
            idx = perm[st : st + 64]
            sl = slice(ep % stride, None, stride) if stride > 1 else slice(None)
            sub_masks = masks.subset(sl) if stride > 1 else masks
            opt.zero_grad(set_to_none=True)
            (pre, pim), reg = cm(x_tr_t[idx], omega_t[sl], return_complex128=False, return_reg=True)
            loss, _ = compute_priority_loss(
                pre, pim, y_tr_re_t[idx][:, :, sl], y_tr_im_t[idx][:, :, sl],
                sub_masks, reg=reg, db_ramp=db_ramp, gd_ramp=gd_ramp,
                w_diff=0.02 / (stride * stride),
            )
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            lv = float(loss.detach())
            if ep > 15 and running_loss is not None and lv > 10.0 * running_loss:
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(cm.parameters(), 1.0))
            if ep > 15 and (not math.isfinite(gnorm) or gnorm > 50.0):
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            ema.update(cm)
            running_loss = lv if running_loss is None else (0.95 * running_loss + 0.05 * lv)
            tr_sum += lv
            n_b += 1

        if ep == 1 or ep % 50 == 0 or ep == epochs:
            print(f"  [OOF fold {fold_id}] Ep {ep:3d}/{epochs} | stride={stride} | tr={tr_sum/max(1,n_b):.3e} | {time.perf_counter()-t0:.1f}s", flush=True)

    with ema.applied_to(cm):
        s_ho_c = _batched_cm_eval_complex128(cm, x_ho_t, omega_t)
    return s_ho_c[:, 1, :]  # complex128 S21 of shape (N_ho, 2001)


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required for training"
    device = torch.device("cuda")
    t_total0 = time.perf_counter()

    artifacts_dir = PROJECT_ROOT / "artifacts"
    splits = json.loads((artifacts_dir / "splits.json").read_text(encoding="utf-8"))
    fold0 = splits["folds"]["fold_0"]
    train_idx = np.asarray(fold0["train"], dtype=np.int64)
    val_idx = np.asarray(fold0["val"], dtype=np.int64)
    test_set = set(splits["internal_test"])
    assert len(train_idx) == 4000 and len(val_idx) == 1000
    assert len(set(train_idx.tolist()) & test_set) == 0
    assert len(set(val_idx.tolist()) & test_set) == 0
    assert len(set(train_idx.tolist()) & set(val_idx.tolist())) == 0

    with np.load(artifacts_dir / "dataset.npz") as ds:
        f_hz = ds["f_hz"].astype(np.float64)
        X_train_raw = ds["X"][train_idx].astype(np.float64)
        X_val_raw = ds["X"][val_idx].astype(np.float64)
        S_train = ds["S"][train_idx]
        S_val = ds["S"][val_idx]

    scaler_mean = X_train_raw.mean(axis=0)
    scaler_std = np.where(X_train_raw.std(axis=0) < 1e-12, 1.0, X_train_raw.std(axis=0))
    np.savez(MODEL_DIR / "scaler.npz", mean=scaler_mean, std=scaler_std)

    X_train_t = torch.from_numpy(((X_train_raw - scaler_mean) / scaler_std).astype(np.float32)).to(device)
    X_val_t = torch.from_numpy(((X_val_raw - scaler_mean) / scaler_std).astype(np.float32)).to(device)
    y_train_re_np, y_train_im_np = _pack_s3_re_im(S_train)
    y_val_re_np, y_val_im_np = _pack_s3_re_im(S_val)
    y_train_re_t = torch.from_numpy(y_train_re_np).to(device)
    y_train_im_t = torch.from_numpy(y_train_im_np).to(device)
    y_val_re_t = torch.from_numpy(y_val_re_np).to(device)
    y_val_im_t = torch.from_numpy(y_val_im_np).to(device)

    omega_t = torch.from_numpy(compute_omega_np(f_hz).astype(np.float32)).to(device)
    masks = PriorityFreqMasks(f_hz, device)
    cm_config = {"n_features": 17, "hidden_dim": 384, "n_blocks": 4}

    # =========================================================================
    # STAGE 1: Multi-Seed DispersiveNeuroCM Ensemble
    # =========================================================================
    print("=== Stage 1: Training 3-Seed DispersiveNeuroCM Ensemble ===", flush=True)
    cm_states: list[dict] = []
    cm_seed_metrics: list[dict] = []
    history: list[dict] = []
    val_cm_accum = np.zeros((len(val_idx), 3, len(f_hz)), dtype=np.complex128)
    tr_cm_accum = np.zeros((len(train_idx), 3, len(f_hz)), dtype=np.complex128)

    for idx_s, seed in enumerate(SEEDS):
        st_dict, pm, hist_rows, skipped = train_single_cm(
            seed=seed,
            cm_config=cm_config,
            x_tr_t=X_train_t,
            y_tr_re_t=y_train_re_t,
            y_tr_im_t=y_train_im_t,
            x_val_t=X_val_t,
            y_val_re_t=y_val_re_t,
            y_val_im_t=y_val_im_t,
            s_val_true=S_val,
            f_hz=f_hz,
            omega_t=omega_t,
            masks=masks,
            epochs=CM_EPOCHS,
            record_history=(idx_s == 0),
        )
        if idx_s == 0:
            history.extend(hist_rows)
            if skipped > 5 or pm["r2"] < 0.99915 or pm["tz_f1"] < 0.970:
                diag_fail = {"seed1_metrics": pm, "skipped_batches": skipped}
                (MODEL_DIR / "fail_fast_seed1.json").write_text(json.dumps(diag_fail, indent=2), encoding="utf-8")
                raise RuntimeError(
                    f"Seed 1 fail-fast gate triggered! skipped={skipped}, R2={pm['r2']:.6f}, tz_f1={pm['tz_f1']:.4f}"
                )

        cm_states.append(st_dict)
        cm_seed_metrics.append({"seed": seed, "skipped_batches": skipped, **pm})

        cm_tmp = DispersiveNeuroCM(**cm_config).to(device)
        cm_tmp.load_state_dict({k: v.to(device) for k, v in st_dict.items()})
        val_cm_accum += _batched_cm_eval_complex128(cm_tmp, X_val_t, omega_t)
        tr_cm_accum += _batched_cm_eval_complex128(cm_tmp, X_train_t, omega_t)

    val_cm_ens = val_cm_accum / len(SEEDS)
    tr_cm_ens = tr_cm_accum / len(SEEDS)
    s1_pred = project_passivity_np(_assemble_complex128(val_cm_ens))
    s1_metrics = compute_val_selection_metrics(S_val, s1_pred, f_hz)
    print(
        f"[Stage 1 ENSEMBLE (3 seeds)] R2={s1_metrics['r2']:.6f} MAE={s1_metrics['mag_mae']:.5f} | "
        f"tzF1={s1_metrics['tz_f1']:.4f} tzP95={s1_metrics['tz_shift_p95_mhz']:.3f}MHz depthP95={s1_metrics['tz_depth_p95_db']:.2f}dB | "
        f"gdMAE={s1_metrics['pb_gd_mae_ns']:.3f}ns maxIL={s1_metrics['pb_max_il_mae_db']:.3f}dB | score={s1_metrics['val_select_score']:.4f}",
        flush=True,
    )

    # =========================================================================
    # STAGE 2: Compact Regularized S11/S22-Only Residual POD (r_s11 = 64)
    # =========================================================================
    print("=== Stage 2: Compact S11/S22-Only Residual POD (r=64, early stopping) ===", flush=True)
    y_tr_s11_s22 = np.concatenate([S_train[:, :, 0, 0], S_train[:, :, 1, 1]], axis=1)
    ens_tr_s11_s22 = np.concatenate([tr_cm_ens[:, 0, :], tr_cm_ens[:, 2, :]], axis=1)
    r_tr_s11 = y_tr_s11_s22 - ens_tr_s11_s22
    mu_s11 = r_tr_s11.mean(axis=0)
    r_tr_centered = r_tr_s11 - mu_s11

    _, sv_s11, vh_s11_full = np.linalg.svd(r_tr_centered, full_matrices=False)
    vh_s11 = vh_s11_full[:R_S11]
    ortho_err = float(np.max(np.abs(vh_s11 @ vh_s11.conj().T - np.eye(R_S11, dtype=np.complex128))))
    assert ortho_err < 1e-11, f"S11/S22 SVD ortho_err={ortho_err}"
    print(f"S11/S22 Residual SVD r={R_S11} | ortho_err={ortho_err:.2e}", flush=True)

    np.savez(
        MODEL_DIR / "s11_svd.npz",
        mu=mu_s11.astype(np.complex128),
        Vh=vh_s11.astype(np.complex128),
        singular_values=sv_s11[:R_S11].astype(np.float64),
        r_s11=np.int64(R_S11),
    )

    n_train = len(train_idx)
    c_tr_s11 = r_tr_centered @ vh_s11.conj().T
    c_tr_t = torch.from_numpy(np.concatenate([c_tr_s11.real, c_tr_s11.imag], axis=1).astype(np.float32)).to(device)
    c_scale_np = np.concatenate([sv_s11[:R_S11], sv_s11[:R_S11]]) / math.sqrt(2.0 * n_train)
    c_scale_t = torch.from_numpy(c_scale_np.astype(np.float32)).to(device)

    mu_re_t = torch.from_numpy(mu_s11.real.astype(np.float32)).to(device)
    mu_im_t = torch.from_numpy(mu_s11.imag.astype(np.float32)).to(device)
    v_re_t = torch.from_numpy(vh_s11.real.astype(np.float32)).to(device)
    v_im_t = torch.from_numpy(vh_s11.imag.astype(np.float32)).to(device)

    val_s11_cm_re_t = torch.from_numpy(val_cm_ens[:, [0, 2], :].real.astype(np.float32)).to(device)
    val_s11_cm_im_t = torch.from_numpy(val_cm_ens[:, [0, 2], :].imag.astype(np.float32)).to(device)
    y_val_s11_re_t = y_val_re_t[:, [0, 2], :]
    y_val_s11_im_t = y_val_im_t[:, [0, 2], :]

    set_seed(42)
    res_config = {
        "n_features": 17,
        "d_emb": 12,
        "hidden_dim": 256,
        "n_blocks": 3,
        "k": 8,
        "out_dim": 2 * R_S11,
        "sigma": 0.03,
        "dropout": 0.10,
    }
    res_pod = CompactResidualPOD(**res_config, c_scale=c_scale_t).to(device)
    ema_res = ModelEMA(res_pod, decay=0.995)
    opt_res = torch.optim.AdamW(res_pod.parameters(), lr=8e-4, weight_decay=1e-2)
    s2_max_epochs = 120
    sched_res = torch.optim.lr_scheduler.CosineAnnealingLR(opt_res, T_max=s2_max_epochs, eta_min=1e-5)

    best_s2_mse = 1e9
    best_res_state = None
    no_imp = 0
    for ep in range(1, s2_max_epochs + 1):
        res_pod.train()
        perm = torch.randperm(n_train, device=device)
        tr_sum = 0.0
        n_b = 0
        for st in range(0, n_train, 64):
            idx = perm[st : st + 64]
            opt_res.zero_grad(set_to_none=True)
            c_heads = res_pod(X_train_t[idx])
            loss = ((c_heads - c_tr_t[idx].unsqueeze(1)) ** 2).sum(dim=-1).mean() / 4002.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(res_pod.parameters(), 2.0)
            opt_res.step()
            ema_res.update(res_pod)
            tr_sum += float(loss.detach())
            n_b += 1
        sched_res.step()

        res_pod.eval()
        with ema_res.applied_to(res_pod), torch.no_grad():
            c_val = res_pod(X_val_t).mean(dim=1)
            dv_re, dv_im = decode_s11_s22_coeffs(c_val, mu_re_t, mu_im_t, v_re_t, v_im_t)
            vre = val_s11_cm_re_t + dv_re
            vim = val_s11_cm_im_t + dv_im
            val_mse = float(((vre - y_val_s11_re_t) ** 2 + (vim - y_val_s11_im_t) ** 2).mean().item())
            vr2, vmae = _gpu_val_metrics(
                torch.cat([vre[:, 0:1], torch.from_numpy(val_cm_ens[:, 1:2, :].real.astype(np.float32)).to(device), vre[:, 1:2]], dim=1),
                torch.cat([vim[:, 0:1], torch.from_numpy(val_cm_ens[:, 1:2, :].imag.astype(np.float32)).to(device), vim[:, 1:2]], dim=1),
                y_val_re_t,
                y_val_im_t,
            )

        history.append({
            "epoch": CM_EPOCHS + ep,
            "stage": "stage2_s11_res_pod",
            "lr": float(opt_res.param_groups[0]["lr"]),
            "train_loss": tr_sum / n_b,
            "val_loss": val_mse,
            "val_r2": vr2,
            "val_mag_mae": vmae,
            "val_select_score": None,
            "val_tz_f1": None,
            "val_pb_gd_ns": None,
        })
        if val_mse < best_s2_mse:
            best_s2_mse = val_mse
            no_imp = 0
            with ema_res.applied_to(res_pod):
                best_res_state = {k: v.detach().cpu().clone() for k, v in res_pod.state_dict().items()}
        else:
            no_imp += 1
        if ep == 1 or ep % 20 == 0 or no_imp >= 25 or ep == s2_max_epochs:
            print(f"[Stage 2 S11/S22 POD] Ep {ep:3d}/{s2_max_epochs} | tr={tr_sum/n_b:.3e} | val_mse={val_mse:.4e} | R2={vr2:.6f} | patience={no_imp}/25", flush=True)
        if no_imp >= 25:
            break

    assert best_res_state is not None
    res_pod.load_state_dict({k: v.to(device) for k, v in best_res_state.items()})
    res_pod.eval()
    with torch.no_grad():
        c_val = res_pod(X_val_t).mean(dim=1).cpu().numpy().astype(np.float64)
    c_val_c = c_val[:, :R_S11] + 1j * c_val[:, R_S11:]
    dv_val_c = (mu_s11[None, :] + c_val_c @ vh_s11).reshape(len(val_idx), 2, len(f_hz))
    val_cm_s2 = val_cm_ens.copy()
    val_cm_s2[:, 0, :] += dv_val_c[:, 0, :]
    val_cm_s2[:, 2, :] += dv_val_c[:, 1, :]
    s2_pred = project_passivity_np(_assemble_complex128(val_cm_s2))
    s2_metrics = compute_val_selection_metrics(S_val, s2_pred, f_hz)

    use_s11_res = (
        s2_metrics["r2"] > s1_metrics["r2"]
        and s2_metrics["val_select_score"] < s1_metrics["val_select_score"]
        and s2_metrics["max_sigma_max"] <= 1.0 + 1e-6
    )
    print(
        f"[Stage 2 Gate] R2: {s1_metrics['r2']:.6f} -> {s2_metrics['r2']:.6f} | "
        f"score: {s1_metrics['val_select_score']:.4f} -> {s2_metrics['val_select_score']:.4f} | accepted={use_s11_res}",
        flush=True,
    )
    active_val_curves = val_cm_s2 if use_s11_res else val_cm_ens.copy()
    active_metrics = s2_metrics if use_s11_res else s1_metrics

    # =========================================================================
    # STAGE 3: Leak-Free 3-Fold OOF S21 Stopband Tail Calibration
    # =========================================================================
    print("=== Stage 3: Leak-Free 3-Fold OOF S21 Stopband Tail Calibration ===", flush=True)
    rng_oof = np.random.default_rng(42)
    perm_tr = rng_oof.permutation(n_train)
    oof_cm_s21 = np.zeros((n_train, len(f_hz)), dtype=np.complex128)
    all_tr_rows = np.arange(n_train)
    for fold_id, ho_rows in enumerate(np.array_split(perm_tr, 3)):
        fit_rows = all_tr_rows[~np.isin(all_tr_rows, ho_rows)]
        fit_rows_t = torch.from_numpy(fit_rows).to(device)
        ho_rows_t = torch.from_numpy(ho_rows).to(device)
        oof_cm_s21[ho_rows] = train_strided_oof_cm(
            fold_id=fold_id,
            seed=1000 + fold_id,
            cm_config=cm_config,
            x_tr_t=X_train_t[fit_rows_t],
            y_tr_re_t=y_train_re_t[fit_rows_t],
            y_tr_im_t=y_train_im_t[fit_rows_t],
            x_ho_t=X_train_t[ho_rows_t],
            omega_t=omega_t,
            masks=masks,
            epochs=200,
        )

    regions = TailRegions.from_frequency(f_hz)
    cal_state = fit_tail_calibrator(
        X_train_raw, oof_cm_s21, S_train[:, :, 1, 0], regions, device, seed=42
    )
    print(f"Tail calibrator inner-CV selected={cal_state['selected']} | scores={cal_state['oof_inner_scores']}", flush=True)

    amp_mlp = build_amp_mlp_from_state(cal_state["amp_mlp_state"], cal_state["n_features_in"], device)
    cal_s21_val = apply_tail_calibrator(X_val_raw, active_val_curves[:, 1, :], regions, cal_state, amp_mlp, device)
    np.testing.assert_array_equal(cal_s21_val[:, regions.zero_windows], active_val_curves[:, 1, regions.zero_windows])

    val_s3_curves = active_val_curves.copy()
    val_s3_curves[:, 1, :] = cal_s21_val
    s3_pred = project_passivity_np(_assemble_complex128(val_s3_curves))
    s3_metrics = compute_val_selection_metrics(S_val, s3_pred, f_hz)

    sb_improved = (s3_metrics["sb_s21_db_mae"] < active_metrics["sb_s21_db_mae"]) or (
        s3_metrics["sb_s21_db_p95"] < active_metrics["sb_s21_db_p95"]
    )
    use_tail_cal = bool(sb_improved and s3_metrics["val_select_score"] <= active_metrics["val_select_score"] + 1e-4)
    print(
        f"[Stage 3 Gate] sb_dB: {active_metrics['sb_s21_db_mae']:.4f}->{s3_metrics['sb_s21_db_mae']:.4f} | "
        f"score: {active_metrics['val_select_score']:.4f}->{s3_metrics['val_select_score']:.4f} | "
        f"R2: {active_metrics['r2']:.6f}->{s3_metrics['r2']:.6f} | accepted={use_tail_cal}",
        flush=True,
    )

    final_metrics = s3_metrics if use_tail_cal else active_metrics
    elapsed_sec = time.perf_counter() - t_total0

    torch.save(
        {
            "cm_config": cm_config,
            "cm_seeds": SEEDS,
            "cm_state_dicts": cm_states,
            "res_config": res_config,
            "res_state_dict": best_res_state,
            "r_s11": R_S11,
            "use_s11_res": use_s11_res,
            "use_tail_cal": use_tail_cal,
            "stage_metrics": {
                "seed_metrics": cm_seed_metrics,
                "stage1_ens": s1_metrics,
                "stage2_s11_res": s2_metrics,
                "stage3_tail_cal": s3_metrics,
                "final": final_metrics,
            },
        },
        MODEL_DIR / "weights.pt",
    )
    torch.save(cal_state, MODEL_DIR / "tail_cal.pt")
    (MODEL_DIR / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (MODEL_DIR / "extended_metrics.json").write_text(
        json.dumps(
            {
                "seed_metrics": cm_seed_metrics,
                "stage1_ens": s1_metrics,
                "stage2_s11_res": s2_metrics,
                "stage3_tail_cal": s3_metrics,
                "final": final_metrics,
                "use_s11_res": use_s11_res,
                "use_tail_cal": use_tail_cal,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    n_cm_params = sum(p.numel() for p in DispersiveNeuroCM(**cm_config).parameters())
    n_res_params = sum(p.numel() for p in res_pod.parameters()) if use_s11_res else 0
    n_cal_params = sum(p.numel() for p in amp_mlp.parameters()) if use_tail_cal else 0
    n_params = len(SEEDS) * n_cm_params + n_res_params + n_cal_params

    save_train_meta(
        MODEL_DIR,
        model_id=MODEL_ID,
        display_name="Dispersive Uneven-Q Neuro-CM TZ v2 (3-Seed + TailCal)",
        author="server_team",
        model_type="hybrid",
        architecture="3x DispersiveNeuroCM (M0+wM1, sym6_Q, complex128 eig) + Compact S11/S22 POD + OOF S21 TailCal",
        description=(
            "Дисперсионная физическая матрица связи M(w)=M0+w*M1 с по-резонаторными добротностями (6 симм. пар Q), "
            "L1-разреженными паразитными связями и дисперсионными портами; curriculum-обучение с log-dB штрафом "
            "на скатах/нулях передачи, безразрывным фазором ГВЗ в полосе, ансамблем 3 сидов, лёгким POD-остатком "
            "только для S11/S22 и OOF-калибровкой дальних хвостов S21."
        ),
        fold="fold_0",
        seed=42,
        train_time_sec=elapsed_sec,
        n_params=n_params,
        extra={
            "final_val_r2": final_metrics["r2"],
            "final_val_mag_mae": final_metrics["mag_mae"],
            "final_tz_f1": final_metrics["tz_f1"],
            "final_tz_shift_p95_mhz": final_metrics["tz_shift_p95_mhz"],
            "final_pb_gd_mae_ns": final_metrics["pb_gd_mae_ns"],
            "val_select_score": final_metrics["val_select_score"],
            "use_s11_res": use_s11_res,
            "use_tail_cal": use_tail_cal,
        },
    )
    print(
        f"[TRAIN DONE] {MODEL_ID} | R2={final_metrics['r2']:.6f} | MagMAE={final_metrics['mag_mae']:.6f} | "
        f"tzF1={final_metrics['tz_f1']:.4f} | gdMAE={final_metrics['pb_gd_mae_ns']:.3f}ns | "
        f"score={final_metrics['val_select_score']:.4f} | params={n_params:,} | time={elapsed_sec:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
