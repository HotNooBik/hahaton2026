"""3-stage training script for server_neurocm_pod_tabm_v1 on fold_0."""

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
from models.server_neurocm_pod_tabm_v1.layers import (  # noqa: E402
    FastNeuroCM,
    ModelEMA,
    ResidualPODTabM,
    compute_hybrid_loss,
    compute_omega_np,
    decode_coeffs_to_s3,
    project_passivity_np,
)
from src.hw_utils import save_train_meta  # noqa: E402

SEED = 42
MODEL_ID = "server_neurocm_pod_tabm_v1"
R_RES = 120


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _gpu_val_metrics(
    pred_re: torch.Tensor,
    pred_im: torch.Tensor,
    targ_re: torch.Tensor,
    targ_im: torch.Tensor,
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


def _pack_s3_re_im(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s3 = np.stack([s[:, :, 0, 0], s[:, :, 1, 0], s[:, :, 1, 1]], axis=1)
    return s3.real.astype(np.float32), s3.imag.astype(np.float32)


def _assemble_complex128(s_re: np.ndarray, s_im: np.ndarray) -> np.ndarray:
    s11 = s_re[:, 0, :].astype(np.float64) + 1j * s_im[:, 0, :].astype(np.float64)
    s21 = s_re[:, 1, :].astype(np.float64) + 1j * s_im[:, 1, :].astype(np.float64)
    s22 = s_re[:, 2, :].astype(np.float64) + 1j * s_im[:, 2, :].astype(np.float64)
    return ref.assemble_sparams(s11, s21, s22)


def _batched_cm_eval(
    cm: FastNeuroCM,
    x_t: torch.Tensor,
    omega_t: torch.Tensor,
    batch_size: int = 500,
) -> tuple[torch.Tensor, torch.Tensor]:
    re_list, im_list = [], []
    with torch.no_grad():
        for st in range(0, x_t.shape[0], batch_size):
            r, im = cm(x_t[st : st + batch_size], omega_t)
            re_list.append(r)
            im_list.append(im)
    return torch.cat(re_list, dim=0), torch.cat(im_list, dim=0)


def main() -> None:
    set_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required for training"
    device = torch.device("cuda")

    artifacts_dir = PROJECT_ROOT / "artifacts"
    splits = json.loads((artifacts_dir / "splits.json").read_text(encoding="utf-8"))
    fold0 = splits["folds"]["fold_0"]
    train_idx = np.asarray(fold0["train"], dtype=np.int64)
    val_idx = np.asarray(fold0["val"], dtype=np.int64)
    test_set = set(splits["internal_test"])
    assert len(set(train_idx.tolist()) & test_set) == 0
    assert len(set(val_idx.tolist()) & test_set) == 0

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
    n_train = X_train_t.shape[0]
    history: list[dict] = []
    t_total0 = time.perf_counter()

    # =========================================================================
    # STAGE 1: FastNeuroCM Physics Branch
    # =========================================================================
    print("=== Stage 1: Training FastNeuroCM (Schur + eigh) ===")
    cm_config = {"n_features": 17, "hidden_dim": 384}
    cm = FastNeuroCM(**cm_config).to(device)
    ema_cm = ModelEMA(cm, decay=0.997)
    opt_cm = torch.optim.AdamW(cm.parameters(), lr=3e-3, weight_decay=1e-4)
    s1_epochs = 400
    sched_cm = torch.optim.lr_scheduler.CosineAnnealingLR(opt_cm, T_max=s1_epochs, eta_min=1e-5)

    best_s1_r2 = -1e9
    best_cm_state = None
    for ep in range(1, s1_epochs + 1):
        cm.train()
        perm = torch.randperm(n_train, device=device)
        tr_loss_sum = 0.0
        n_b = 0
        for st in range(0, n_train, 64):
            idx = perm[st : st + 64]
            opt_cm.zero_grad(set_to_none=True)
            pre, pim = cm(X_train_t[idx], omega_t)
            loss = compute_hybrid_loss(
                pre, pim, y_train_re_t[idx], y_train_im_t[idx],
                w_mag=0.05, w_diff=0.02, w_pel=0.0,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Stage 1 non-finite loss at epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cm.parameters(), 2.0)
            opt_cm.step()
            ema_cm.update(cm)
            tr_loss_sum += float(loss.detach())
            n_b += 1
        sched_cm.step()

        cm.eval()
        with ema_cm.applied_to(cm), torch.no_grad():
            vre, vim = _batched_cm_eval(cm, X_val_t, omega_t)
            vloss = float(compute_hybrid_loss(
                vre, vim, y_val_re_t, y_val_im_t, w_mag=0.05, w_diff=0.02, w_pel=0.0
            ).item())
            vr2, vmae = _gpu_val_metrics(vre, vim, y_val_re_t, y_val_im_t)

        history.append({
            "epoch": ep,
            "stage": "stage1_neurocm",
            "train_loss": tr_loss_sum / n_b,
            "val_loss": vloss,
            "val_r2": vr2,
            "val_mag_mae": vmae,
        })
        if vr2 > best_s1_r2:
            best_s1_r2 = vr2
            with ema_cm.applied_to(cm):
                best_cm_state = {k: v.detach().cpu().clone() for k, v in cm.state_dict().items()}
        if ep == 1 or ep % 50 == 0 or ep == s1_epochs:
            print(
                f"[Stage 1] Ep {ep:3d}/{s1_epochs} | tr={tr_loss_sum/n_b:.3e} | "
                f"val_R2={vr2:.6f} | MagMAE={vmae:.6f} | best={best_s1_r2:.6f}",
                flush=True,
            )

    assert best_cm_state is not None
    cm.load_state_dict({k: v.to(device) for k, v in best_cm_state.items()})
    cm.eval()
    cm_val_re_t, cm_val_im_t = _batched_cm_eval(cm, X_val_t, omega_t)
    s1_pred = _assemble_complex128(cm_val_re_t.cpu().numpy(), cm_val_im_t.cpu().numpy())
    s1_metrics = ref.response_metrics(S_val, s1_pred)
    print(f"Stage 1 exact val metrics: R2={s1_metrics['r2']:.6f}, MagMAE={s1_metrics['magnitude_mae']:.6f}")
    if s1_metrics["r2"] < 0.998:
        raise RuntimeError(f"Stage 1 FastNeuroCM below expected R2 >= 0.998: {s1_metrics['r2']}")

    # =========================================================================
    # STAGE 2: Residual Complex SVD (strictly on train) + ResidualPODTabM
    # =========================================================================
    print("=== Stage 2: Residual Complex SVD + ResidualPODTabM(k=32, r=120) ===")
    cm_tr_re_t, cm_tr_im_t = _batched_cm_eval(cm, X_train_t, omega_t)
    cm_tr_re_np = cm_tr_re_t.cpu().numpy().reshape(n_train, -1).astype(np.float64)
    cm_tr_im_np = cm_tr_im_t.cpu().numpy().reshape(n_train, -1).astype(np.float64)

    Y_train_c = np.concatenate([S_train[:, :, 0, 0], S_train[:, :, 1, 0], S_train[:, :, 1, 1]], axis=1)
    Y_cm_tr_c = cm_tr_re_np + 1j * cm_tr_im_np
    R_train_c = Y_train_c - Y_cm_tr_c
    mu_res = R_train_c.mean(axis=0)
    R_centered = R_train_c - mu_res

    t_svd0 = time.perf_counter()
    _, sv_res, Vh_res_full = np.linalg.svd(R_centered, full_matrices=False)
    Vh_res = Vh_res_full[:R_RES]
    gram = Vh_res @ Vh_res.conj().T
    ortho_err = float(np.max(np.abs(gram - np.eye(R_RES, dtype=np.complex128))))
    assert ortho_err < 1e-11, f"Residual SVD ortho_err={ortho_err}"
    print(f"Residual SVD done in {time.perf_counter()-t_svd0:.1f}s | ortho_err={ortho_err:.2e}")

    np.savez(
        MODEL_DIR / "res_svd.npz",
        mu=mu_res.astype(np.complex128),
        Vh=Vh_res.astype(np.complex128),
        singular_values=sv_res[:R_RES].astype(np.float64),
        r_c=np.int64(R_RES),
    )

    C_res_tr = R_centered @ Vh_res.conj().T
    C_res_tr_t = torch.from_numpy(
        np.concatenate([C_res_tr.real, C_res_tr.imag], axis=1).astype(np.float32)
    ).to(device)
    c_scale = np.concatenate([sv_res[:R_RES], sv_res[:R_RES]]) / math.sqrt(2.0 * n_train)
    c_scale_t = torch.from_numpy(c_scale.astype(np.float32)).to(device)

    mu_re_t = torch.from_numpy(mu_res.real.astype(np.float32)).to(device)
    mu_im_t = torch.from_numpy(mu_res.imag.astype(np.float32)).to(device)
    v_re_t = torch.from_numpy(Vh_res.real.astype(np.float32)).to(device)
    v_im_t = torch.from_numpy(Vh_res.imag.astype(np.float32)).to(device)

    for p in cm.parameters():
        p.requires_grad_(False)

    res_config = {
        "n_features": 17,
        "d_emb": 16,
        "hidden_dim": 512,
        "n_blocks": 4,
        "k": 32,
        "sigma": 0.05,
        "r_res": R_RES,
    }
    res_tabm = ResidualPODTabM(
        n_features=17,
        d_emb=16,
        hidden_dim=512,
        n_blocks=4,
        k=32,
        out_dim=2 * R_RES,
        sigma=0.05,
        c_scale=c_scale_t,
    ).to(device)
    ema_res = ModelEMA(res_tabm, decay=0.997)

    s2_epochs = 250
    s2_phase1 = 180
    opt_res = torch.optim.AdamW(res_tabm.parameters(), lr=1e-3, weight_decay=3e-3)
    sched_res = torch.optim.lr_scheduler.CosineAnnealingLR(opt_res, T_max=s2_epochs, eta_min=1e-5)

    best_s2_r2 = -1e9
    best_res_state = None
    for ep in range(1, s2_epochs + 1):
        res_tabm.train()
        perm = torch.randperm(n_train, device=device)
        tr_loss_sum = 0.0
        n_b = 0
        for st in range(0, n_train, 64):
            idx = perm[st : st + 64]
            opt_res.zero_grad(set_to_none=True)
            c_heads = res_tabm(X_train_t[idx])  # (B, k, 2*R_RES)
            if ep <= s2_phase1:
                loss = ((c_heads - C_res_tr_t[idx].unsqueeze(1)) ** 2).sum(dim=-1).mean() / 6003.0
            else:
                d_re, d_im = decode_coeffs_to_s3(c_heads, mu_re_t, mu_im_t, v_re_t, v_im_t)
                pre = cm_tr_re_t[idx].unsqueeze(1) + d_re
                pim = cm_tr_im_t[idx].unsqueeze(1) + d_im
                loss = compute_hybrid_loss(
                    pre,
                    pim,
                    y_train_re_t[idx].unsqueeze(1),
                    y_train_im_t[idx].unsqueeze(1),
                    w_mag=0.05,
                    w_diff=0.02,
                    w_pel=0.2,
                )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Stage 2 non-finite loss at epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(res_tabm.parameters(), 5.0)
            opt_res.step()
            ema_res.update(res_tabm)
            tr_loss_sum += float(loss.detach())
            n_b += 1
        sched_res.step()

        res_tabm.eval()
        with ema_res.applied_to(res_tabm), torch.no_grad():
            c_val = res_tabm(X_val_t).mean(dim=1)
            dv_re, dv_im = decode_coeffs_to_s3(c_val, mu_re_t, mu_im_t, v_re_t, v_im_t)
            vre = cm_val_re_t + dv_re
            vim = cm_val_im_t + dv_im
            vloss = float(compute_hybrid_loss(
                vre, vim, y_val_re_t, y_val_im_t, w_mag=0.05, w_diff=0.02, w_pel=0.2
            ).item())
            vr2, vmae = _gpu_val_metrics(vre, vim, y_val_re_t, y_val_im_t)

        history.append({
            "epoch": s1_epochs + ep,
            "stage": "stage2_residual_tabm",
            "train_loss": tr_loss_sum / n_b,
            "val_loss": vloss,
            "val_r2": vr2,
            "val_mag_mae": vmae,
        })
        if vr2 > best_s2_r2:
            best_s2_r2 = vr2
            with ema_res.applied_to(res_tabm):
                best_res_state = {k: v.detach().cpu().clone() for k, v in res_tabm.state_dict().items()}
        if ep == 1 or ep % 50 == 0 or ep == s2_epochs:
            print(
                f"[Stage 2] Ep {ep:3d}/{s2_epochs} | tr={tr_loss_sum/n_b:.3e} | "
                f"val_R2={vr2:.6f} | MagMAE={vmae:.6f} | best={best_s2_r2:.6f}",
                flush=True,
            )

    assert best_res_state is not None
    res_tabm.load_state_dict({k: v.to(device) for k, v in best_res_state.items()})
    res_tabm.eval()
    with torch.no_grad():
        c_val = res_tabm(X_val_t).mean(dim=1)
        dv_re, dv_im = decode_coeffs_to_s3(c_val, mu_re_t, mu_im_t, v_re_t, v_im_t)
        s2_pred = _assemble_complex128((cm_val_re_t + dv_re).cpu().numpy(), (cm_val_im_t + dv_im).cpu().numpy())
    s2_pred_proj = project_passivity_np(s2_pred)
    s2_metrics = ref.response_metrics(S_val, s2_pred_proj)
    print(f"Stage 2 exact val metrics (projected): R2={s2_metrics['r2']:.6f}, MagMAE={s2_metrics['magnitude_mae']:.6f}")

    # =========================================================================
    # STAGE 3: Short Joint Fine-Tuning (40 epochs, accept strictly on val R^2 gain)
    # =========================================================================
    print("=== Stage 3: Joint Fine-Tuning (40 epochs) ===")
    for p in cm.parameters():
        p.requires_grad_(True)
    opt_joint = torch.optim.AdamW(
        [
            {"params": cm.parameters(), "lr": 5e-5, "weight_decay": 1e-4},
            {"params": res_tabm.parameters(), "lr": 1e-4, "weight_decay": 3e-3},
        ]
    )
    s3_epochs = 40
    sched_joint = torch.optim.lr_scheduler.CosineAnnealingLR(opt_joint, T_max=s3_epochs, eta_min=5e-6)
    ema_joint_cm = ModelEMA(cm, decay=0.99)
    ema_joint_res = ModelEMA(res_tabm, decay=0.99)

    best_s3_r2 = float(s2_metrics["r2"])
    s3_accepted = False
    for ep in range(1, s3_epochs + 1):
        cm.train()
        res_tabm.train()
        perm = torch.randperm(n_train, device=device)
        tr_loss_sum = 0.0
        n_b = 0
        for st in range(0, n_train, 64):
            idx = perm[st : st + 64]
            opt_joint.zero_grad(set_to_none=True)
            cm_re, cm_im = cm(X_train_t[idx], omega_t)
            c_heads = res_tabm(X_train_t[idx])
            d_re, d_im = decode_coeffs_to_s3(c_heads, mu_re_t, mu_im_t, v_re_t, v_im_t)
            pre = cm_re.unsqueeze(1) + d_re
            pim = cm_im.unsqueeze(1) + d_im
            loss = compute_hybrid_loss(
                pre,
                pim,
                y_train_re_t[idx].unsqueeze(1),
                y_train_im_t[idx].unsqueeze(1),
                w_mag=0.05,
                w_diff=0.02,
                w_pel=0.5,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Stage 3 non-finite loss at epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(cm.parameters()) + list(res_tabm.parameters()), 2.0)
            opt_joint.step()
            ema_joint_cm.update(cm)
            ema_joint_res.update(res_tabm)
            tr_loss_sum += float(loss.detach())
            n_b += 1
        sched_joint.step()

        cm.eval()
        res_tabm.eval()
        with ema_joint_cm.applied_to(cm), ema_joint_res.applied_to(res_tabm), torch.no_grad():
            vcm_re, vcm_im = _batched_cm_eval(cm, X_val_t, omega_t)
            c_val = res_tabm(X_val_t).mean(dim=1)
            dv_re, dv_im = decode_coeffs_to_s3(c_val, mu_re_t, mu_im_t, v_re_t, v_im_t)
            vre = vcm_re + dv_re
            vim = vcm_im + dv_im
            vloss = float(compute_hybrid_loss(
                vre, vim, y_val_re_t, y_val_im_t, w_mag=0.05, w_diff=0.02, w_pel=0.5
            ).item())
            vr2, vmae = _gpu_val_metrics(vre, vim, y_val_re_t, y_val_im_t)

        history.append({
            "epoch": s1_epochs + s2_epochs + ep,
            "stage": "stage3_joint_finetune",
            "train_loss": tr_loss_sum / n_b,
            "val_loss": vloss,
            "val_r2": vr2,
            "val_mag_mae": vmae,
        })
        if ep in (1, 10, 20, 30, 40):
            print(
                f"[Stage 3] Ep {ep:2d}/{s3_epochs} | val_R2={vr2:.6f} | MagMAE={vmae:.6f}",
                flush=True,
            )

        with ema_joint_cm.applied_to(cm), ema_joint_res.applied_to(res_tabm), torch.no_grad():
            s3_pred = _assemble_complex128(vre.cpu().numpy(), vim.cpu().numpy())
            s3_pred_proj = project_passivity_np(s3_pred)
            exact_r2 = float(ref.response_metrics(S_val, s3_pred_proj)["r2"])
            if exact_r2 > best_s3_r2:
                best_s3_r2 = exact_r2
                s3_accepted = True
                best_cm_state = {k: v.detach().cpu().clone() for k, v in cm.state_dict().items()}
                best_res_state = {k: v.detach().cpu().clone() for k, v in res_tabm.state_dict().items()}

    if not s3_accepted:
        print(f"Stage 3 did not beat Stage 2 ({s2_metrics['r2']:.6f}); keeping Stage 2 weights.")
    else:
        print(f"Stage 3 accepted: val R2 {s2_metrics['r2']:.6f} -> {best_s3_r2:.6f}")

    cm.load_state_dict({k: v.to(device) for k, v in best_cm_state.items()})
    res_tabm.load_state_dict({k: v.to(device) for k, v in best_res_state.items()})
    cm.eval()
    res_tabm.eval()

    with torch.no_grad():
        vcm_re, vcm_im = _batched_cm_eval(cm, X_val_t, omega_t)
        c_val = res_tabm(X_val_t).mean(dim=1)
        dv_re, dv_im = decode_coeffs_to_s3(c_val, mu_re_t, mu_im_t, v_re_t, v_im_t)
        final_pred = project_passivity_np(
            _assemble_complex128((vcm_re + dv_re).cpu().numpy(), (vcm_im + dv_im).cpu().numpy())
        )
    final_metrics = ref.response_metrics(S_val, final_pred)
    elapsed_sec = time.perf_counter() - t_total0

    torch.save(
        {
            "cm_config": cm_config,
            "res_config": res_config,
            "cm_state_dict": best_cm_state,
            "res_state_dict": best_res_state,
            "r_res": R_RES,
            "stage_metrics": {
                "stage1_r2": float(s1_metrics["r2"]),
                "stage1_mag_mae": float(s1_metrics["magnitude_mae"]),
                "stage2_r2": float(s2_metrics["r2"]),
                "stage2_mag_mae": float(s2_metrics["magnitude_mae"]),
                "final_r2": float(final_metrics["r2"]),
                "final_mag_mae": float(final_metrics["magnitude_mae"]),
                "stage3_accepted": s3_accepted,
            },
        },
        MODEL_DIR / "weights.pt",
    )
    (MODEL_DIR / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    n_params = sum(p.numel() for p in cm.parameters()) + sum(p.numel() for p in res_tabm.parameters())
    save_train_meta(
        MODEL_DIR,
        model_id=MODEL_ID,
        display_name="Fast Neuro-CM + Residual POD-TabM v1",
        author="server_team",
        model_type="hybrid",
        architecture="Fast Neuro-CM (Schur+eigh) + Residual POD-TabM(k=32, r=120)",
        description=(
            "Двухветвевая гибридная модель: дифференцируемая физическая матрица связи 12x12 "
            "(дополнение Шура + eigh, дисперсия волновода, квадратичные порты) + "
            "TabM-mini(k=32) с PLR(sigma=0.05) на 120 комплексных модах SVD 3D-невязки + проекция пассивности."
        ),
        fold="fold_0",
        seed=SEED,
        train_time_sec=elapsed_sec,
        n_params=n_params,
        extra={
            "stage1_val_r2": float(s1_metrics["r2"]),
            "stage1_val_mag_mae": float(s1_metrics["magnitude_mae"]),
            "stage2_val_r2": float(s2_metrics["r2"]),
            "stage2_val_mag_mae": float(s2_metrics["magnitude_mae"]),
            "final_val_r2": float(final_metrics["r2"]),
            "final_val_mag_mae": float(final_metrics["magnitude_mae"]),
            "stage3_accepted": s3_accepted,
            "r_res": R_RES,
        },
    )
    print(
        f"[TRAIN DONE] {MODEL_ID} | R2={final_metrics['r2']:.6f} | "
        f"MagMAE={final_metrics['magnitude_mae']:.6f} | params={n_params:,} | time={elapsed_sec:.1f}s"
    )


if __name__ == "__main__":
    main()
