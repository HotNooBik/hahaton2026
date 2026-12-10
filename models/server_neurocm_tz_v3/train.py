"""Double-blind inner-5-fold training script for server_neurocm_tz_v3 (strictly inside fold_0.train)."""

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
from models.server_neurocm_tz_v3.calibration import (  # noqa: E402
    TailRegions,
    apply_s11_oof_calibrator,
    apply_tail_calibrator,
    build_amp_mlp_from_state,
    fit_s11_oof_calibrator,
    fit_tail_calibrator,
)
from models.server_neurocm_tz_v3.layers import (  # noqa: E402
    DispersiveNeuroCMv3,
    ModelEMA,
    PriorityFreqMasks,
    build_tz_focus_mask_np,
    compute_omega_np,
    compute_priority_loss_v3,
    project_passivity_np,
)
from models.server_neurocm_tz_v3.metrics import compute_val_selection_metrics  # noqa: E402
from src.hw_utils import save_train_meta  # noqa: E402

MODEL_ID = "server_neurocm_tz_v3"
N_INNER_FOLDS = 5
CM_EPOCHS = 200
SEED = 42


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
    cm: DispersiveNeuroCMv3, x_t: torch.Tensor, omega_t: torch.Tensor, batch_size: int = 250
) -> np.ndarray:
    chunks = []
    cm.eval()
    with torch.no_grad():
        for st in range(0, x_t.shape[0], batch_size):
            sc = cm(x_t[st : st + batch_size], omega_t, return_complex128=True)
            chunks.append(sc.cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.complex128)


def _batched_cm_eval_re_im(
    cm: DispersiveNeuroCMv3, x_t: torch.Tensor, omega_t: torch.Tensor, batch_size: int = 250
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
    if ep <= 20:
        return 0.0, 0.0
    if ep <= 75:
        alpha = (ep - 20) / 55.0
        return alpha, alpha
    return 1.0, 1.0


def train_inner_fold_cm(
    *,
    fold_id: int,
    seed: int,
    cm_config: dict,
    x_tr_t: torch.Tensor,
    y_tr_re_t: torch.Tensor,
    y_tr_im_t: torch.Tensor,
    focus_tr_t: torch.Tensor,
    s_tr_true: np.ndarray,
    x_va_t: torch.Tensor,
    y_va_re_t: torch.Tensor,
    y_va_im_t: torch.Tensor,
    focus_va_t: torch.Tensor,
    s_va_true: np.ndarray,
    f_hz: np.ndarray,
    omega_t: torch.Tensor,
    masks: PriorityFreqMasks,
    epochs: int = CM_EPOCHS,
    record_history: bool = False,
) -> tuple[dict, dict, np.ndarray, list[dict], int, float]:
    set_seed(seed)
    device = x_tr_t.device
    cm = DispersiveNeuroCMv3(**cm_config).to(device)
    ema = ModelEMA(cm, decay=0.996)
    opt = torch.optim.AdamW(cm.param_groups(wd_mlp=3e-3, wd_linear=1e-4), lr=1.5e-3)

    n_train = x_tr_t.shape[0]
    best_state = None
    best_score = 1e9
    best_r2_fallback = -1e9
    best_metrics: dict = {}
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
            loss, _ = compute_priority_loss_v3(
                pre, pim, y_tr_re_t[idx], y_tr_im_t[idx], masks,
                tz_focus_mask=focus_tr_t[idx], reg=reg, db_ramp=db_ramp, gd_ramp=gd_ramp,
            )
            if not torch.isfinite(loss):
                skipped_batches += 1
                opt.zero_grad(set_to_none=True)
                continue
            lv = float(loss.detach())
            if ep > 20 and running_loss is not None and lv > 10.0 * running_loss:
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
            running_loss = lv if running_loss is None else (0.95 * running_loss + 0.05 * lv)
            tr_loss_sum += lv
            n_b += 1

        cm.eval()
        with ema.applied_to(cm), torch.no_grad():
            vre, vim = _batched_cm_eval_re_im(cm, x_va_t, omega_t)
            vloss_t, _ = compute_priority_loss_v3(
                vre, vim, y_va_re_t, y_va_im_t, masks,
                tz_focus_mask=focus_va_t, reg=None, db_ramp=1.0, gd_ramp=1.0,
            )
            vloss = float(vloss_t.item())
            vr2, vmae = _gpu_val_metrics(vre, vim, y_va_re_t, y_va_im_t)

        eval_full = (ep % 10 == 0) or (ep > epochs - 40 and ep % 2 == 0) or (ep == epochs)
        sel_score = tz_f1 = pb_gd = sb_ph = None
        if eval_full:
            with ema.applied_to(cm):
                s_va_c = _batched_cm_eval_complex128(cm, x_va_t, omega_t)
            s_va_pred = project_passivity_np(_assemble_complex128(s_va_c))
            pm = compute_val_selection_metrics(s_va_true, s_va_pred, f_hz)
            sel_score = pm["val_select_score"]
            tz_f1 = pm["tz_f1"]
            pb_gd = pm["pb_gd_mae_ns"]
            sb_ph = pm["sb_phase_p95_deg"]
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
                best_metrics = pm
                with ema.applied_to(cm):
                    best_state = {k: v.detach().cpu().clone() for k, v in cm.state_dict().items()}

        if record_history:
            history_rows.append({
                "epoch": ep,
                "stage": f"inner_fold{fold_id}",
                "lr": lr,
                "train_loss": tr_loss_sum / max(1, n_b),
                "val_loss": vloss,
                "val_r2": vr2,
                "val_mag_mae": vmae,
                "val_select_score": sel_score,
                "val_tz_f1": tz_f1,
                "val_pb_gd_ns": pb_gd,
                "val_sb_phase_p95_deg": sb_ph,
            })

        if ep == 1 or ep % 20 == 0 or ep == epochs:
            s_str = f"score={sel_score:.4f} tzF1={tz_f1:.4f} gd={pb_gd:.3f}ns ph={sb_ph:.3f}°" if sel_score is not None else ""
            print(
                f"[Fold {fold_id}] Ep {ep:3d}/{epochs} | lr={lr:.2e} | tr={tr_loss_sum/max(1,n_b):.3e} | "
                f"inVal_R2={vr2:.6f} MAE={vmae:.5f} | {s_str} | best={best_score:.4f} | skip={skipped_batches}",
                flush=True,
            )

    assert best_state is not None
    cm.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    oof_va_c = _batched_cm_eval_complex128(cm, x_va_t, omega_t)
    oof_tr_c = _batched_cm_eval_complex128(cm, x_tr_t, omega_t)
    s_tr_pred = project_passivity_np(_assemble_complex128(oof_tr_c))
    tr_r2 = float(ref.response_metrics(s_tr_true, s_tr_pred)["r2"])
    gap_ratio = float((1.0 - best_metrics["r2"]) / max(1.0 - tr_r2, 1e-12))

    print(
        f"[Fold {fold_id} DONE in {time.perf_counter()-t0:.1f}s] inTr_R2={tr_r2:.6f} inVal_R2={best_metrics['r2']:.6f} "
        f"(gap={gap_ratio:.2f}x) | MAE={best_metrics['mag_mae']:.5f} | tzF1={best_metrics['tz_f1']:.4f} "
        f"gd={best_metrics['pb_gd_mae_ns']:.3f}ns sbPhP95={best_metrics['sb_phase_p95_deg']:.3f}° score={best_metrics['val_select_score']:.4f}",
        flush=True,
    )
    return best_state, best_metrics, oof_va_c, history_rows, skipped_batches, gap_ratio


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required for training"
    device = torch.device("cuda")
    t_total0 = time.perf_counter()

    # Load splits & verify triple isolation (fold_0.train / fold_0.val / internal_test)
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
        S_train = ds["S"][train_idx]
        # Blind holdout loaded ONLY at the very end for post-save reporting!
        X_val_blind = ds["X"][val_idx].astype(np.float64)
        S_val_blind = ds["S"][val_idx]

    n_train = len(train_idx)
    rng = np.random.default_rng(SEED)
    perm_tr = rng.permutation(n_train)
    inner_folds = [np.asarray(arr, dtype=np.int64) for arr in np.array_split(perm_tr, N_INNER_FOLDS)]

    print("=== Precomputing TZ focus masks strictly on fold_0.train (4000) ===", flush=True)
    focus_tr_np = build_tz_focus_mask_np(f_hz, S_train[:, :, 1, 0], prominence=1.5, half_width_hz=1.0e6)
    focus_tr_all_t = torch.from_numpy(focus_tr_np).to(device)
    y_tr_re_all, y_tr_im_all = _pack_s3_re_im(S_train)
    y_tr_re_t = torch.from_numpy(y_tr_re_all).to(device)
    y_tr_im_t = torch.from_numpy(y_tr_im_all).to(device)
    omega_t = torch.from_numpy(compute_omega_np(f_hz).astype(np.float32)).to(device)
    masks = PriorityFreqMasks(f_hz, device)

    cm_config = {"n_features": 17, "hidden_dim": 288, "n_blocks": 4, "dropout": 0.04}
    all_rows = np.arange(n_train)

    # =========================================================================
    # STAGE 1: Strict Inner 5-Fold DispersiveNeuroCMv3 Ensemble (zero leak to fold_0.val)
    # =========================================================================
    print("=== Stage 1: Training Inner 5-Fold DispersiveNeuroCMv3 Ensemble (within 4000) ===", flush=True)
    cm_states: list[dict] = []
    scaler_means: list[np.ndarray] = []
    scaler_stds: list[np.ndarray] = []
    fold_metrics: list[dict] = []
    oof_cm = np.zeros((n_train, 3, len(f_hz)), dtype=np.complex128)
    history: list[dict] = []

    for fk, va_rows in enumerate(inner_folds):
        tr_rows = all_rows[~np.isin(all_rows, va_rows)]
        mean_k = X_train_raw[tr_rows].mean(axis=0)
        std_k = np.where(X_train_raw[tr_rows].std(axis=0) < 1e-12, 1.0, X_train_raw[tr_rows].std(axis=0))
        scaler_means.append(mean_k)
        scaler_stds.append(std_k)

        x_tr_t = torch.from_numpy(((X_train_raw[tr_rows] - mean_k) / std_k).astype(np.float32)).to(device)
        x_va_t = torch.from_numpy(((X_train_raw[va_rows] - mean_k) / std_k).astype(np.float32)).to(device)
        tr_rows_t = torch.from_numpy(tr_rows).to(device)
        va_rows_t = torch.from_numpy(va_rows).to(device)

        st_dict, pm, oof_va_c, hist_rows, skipped, gap_ratio = train_inner_fold_cm(
            fold_id=fk,
            seed=SEED + 101 * fk,
            cm_config=cm_config,
            x_tr_t=x_tr_t,
            y_tr_re_t=y_tr_re_t[tr_rows_t],
            y_tr_im_t=y_tr_im_t[tr_rows_t],
            focus_tr_t=focus_tr_all_t[tr_rows_t],
            s_tr_true=S_train[tr_rows],
            x_va_t=x_va_t,
            y_va_re_t=y_tr_re_t[va_rows_t],
            y_va_im_t=y_tr_im_t[va_rows_t],
            focus_va_t=focus_tr_all_t[va_rows_t],
            s_va_true=S_train[va_rows],
            f_hz=f_hz,
            omega_t=omega_t,
            masks=masks,
            epochs=CM_EPOCHS,
            record_history=(fk == 0),
        )
        if fk == 0:
            history.extend(hist_rows)
            if (
                skipped > 5
                or pm["r2"] < 0.99915
                or pm["tz_f1"] < 0.978
                or pm["sb_phase_p95_deg"] > 1.0
                or gap_ratio > 1.45
            ):
                fail_info = {"fold0_metrics": pm, "skipped": skipped, "gap_ratio": gap_ratio}
                (MODEL_DIR / "fail_fast_fold0.json").write_text(json.dumps(fail_info, indent=2), encoding="utf-8")
                raise RuntimeError(
                    f"Fold 0 fail-fast gate triggered! skipped={skipped}, R2={pm['r2']:.6f}, "
                    f"tzF1={pm['tz_f1']:.4f}, sbPhP95={pm['sb_phase_p95_deg']:.3f}°, gap={gap_ratio:.2f}x"
                )

        cm_states.append(st_dict)
        fold_metrics.append({"fold": fk, "skipped": skipped, "gap_ratio": gap_ratio, **pm})
        oof_cm[va_rows] = oof_va_c

    oof_s1_pred = project_passivity_np(_assemble_complex128(oof_cm))
    oof_s1_metrics = compute_val_selection_metrics(S_train, oof_s1_pred, f_hz)
    print(
        f"[Stage 1 4000-OOF] R2={oof_s1_metrics['r2']:.6f} MAE={oof_s1_metrics['mag_mae']:.5f} | "
        f"tzF1={oof_s1_metrics['tz_f1']:.4f} tzP95={oof_s1_metrics['tz_shift_p95_mhz']:.3f}MHz "
        f"depthP95={oof_s1_metrics['tz_depth_p95_db']:.2f}dB | gd={oof_s1_metrics['pb_gd_mae_ns']:.3f}ns | "
        f"sb_dB={oof_s1_metrics['sb_s21_db_mae']:.4f} sbPhP95={oof_s1_metrics['sb_phase_p95_deg']:.3f}° | "
        f"score={oof_s1_metrics['val_select_score']:.4f}",
        flush=True,
    )

    # =========================================================================
    # STAGE 2: Matched OOF Passive S11/S22 Reflection Calibration (100% inside 4000 OOF)
    # =========================================================================
    print("=== Stage 2: Nested-OOF Passive S11/S22 Reflection Merge ===", flush=True)
    s11_cal = fit_s11_oof_calibrator(X_train_raw, oof_cm, S_train, inner_folds, f_hz, rank=48)
    print(f"Stage 2 audit: enabled={s11_cal['enabled']}, mode={s11_cal['mode']}, alpha={s11_cal['alpha']}", flush=True)
    for ak, av in s11_cal["audit"].items():
        print(f"  {ak:12s}: R2={av['r2']:.6f} MAE={av['mag_mae']:.5f} s11_sse={av['s11_s22_sse']:.2f} score={av['val_select_score']:.4f}", flush=True)

    oof_s2_curves = apply_s11_oof_calibrator(X_train_raw, oof_cm, f_hz, s11_cal)
    oof_s2_pred = project_passivity_np(_assemble_complex128(oof_s2_curves))
    oof_s2_metrics = compute_val_selection_metrics(S_train, oof_s2_pred, f_hz)

    # =========================================================================
    # STAGE 3: Matched OOF S21 Stopband Tail Calibration (separate amp & phase gates)
    # =========================================================================
    print("=== Stage 3: Nested-OOF S21 Stopband Tail Calibration ===", flush=True)
    regions = TailRegions.from_frequency(f_hz)
    tail_cal = fit_tail_calibrator(X_train_raw, oof_s2_curves[:, 1, :], S_train[:, :, 1, 0], regions, inner_folds, device, seed=SEED)
    print(f"Stage 3 inner scores: {tail_cal['oof_inner_scores']} | selected={tail_cal['selected']}", flush=True)

    # Verify Stage 3 on 4000 OOF curves against val_select_score (disable any head if OOF score worsens!)
    amp_mlp = build_amp_mlp_from_state(tail_cal["amp_mlp_state"], tail_cal["n_features_in"], device)
    cal_oof_s21 = apply_tail_calibrator(X_train_raw, oof_s2_curves[:, 1, :], regions, tail_cal, amp_mlp, device)
    np.testing.assert_array_equal(cal_oof_s21[:, regions.zero_windows], oof_s2_curves[:, 1, regions.zero_windows])
    oof_s3_curves = oof_s2_curves.copy()
    oof_s3_curves[:, 1, :] = cal_oof_s21
    oof_s3_pred = project_passivity_np(_assemble_complex128(oof_s3_curves))
    oof_s3_metrics = compute_val_selection_metrics(S_train, oof_s3_pred, f_hz)

    if oof_s3_metrics["val_select_score"] > oof_s2_metrics["val_select_score"]:
        print(
            f"[Stage 3 Gate] Full OOF score worsened ({oof_s2_metrics['val_select_score']:.4f} -> {oof_s3_metrics['val_select_score']:.4f}); disabling tail calibration.",
            flush=True,
        )
        tail_cal["selected"] = {"amplitude": "cm", "phase": "cm", "phase_alpha": 60.0}
        oof_final_metrics = oof_s2_metrics
    else:
        print(
            f"[Stage 3 Gate] Accepted! 4000-OOF sb_dB: {oof_s2_metrics['sb_s21_db_mae']:.4f}->{oof_s3_metrics['sb_s21_db_mae']:.4f} | "
            f"sbPhP95: {oof_s2_metrics['sb_phase_p95_deg']:.3f}°->{oof_s3_metrics['sb_phase_p95_deg']:.3f}° | "
            f"score: {oof_s2_metrics['val_select_score']:.4f}->{oof_s3_metrics['val_select_score']:.4f}",
            flush=True,
        )
        oof_final_metrics = oof_s3_metrics

    elapsed_sec = time.perf_counter() - t_total0

    # Save frozen model weights BEFORE touching blind fold_0.val!
    torch.save(
        {
            "cm_config": cm_config,
            "n_folds": N_INNER_FOLDS,
            "scaler_means": torch.from_numpy(np.stack(scaler_means, axis=0).astype(np.float64)),
            "scaler_stds": torch.from_numpy(np.stack(scaler_stds, axis=0).astype(np.float64)),
            "cm_state_dicts": cm_states,
        },
        MODEL_DIR / "weights.pt",
    )
    torch.save(s11_cal, MODEL_DIR / "s11_cal.pt")
    torch.save(tail_cal, MODEL_DIR / "tail_cal.pt")
    (MODEL_DIR / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # =========================================================================
    # BLIND HOLDOUT CHECK ON fold_0.val (1000 samples never seen during training/tuning!)
    # =========================================================================
    print("=== Evaluating Frozen Ensemble on 100% Blind fold_0.val (1000) ===", flush=True)
    val_cm_accum = np.zeros((len(val_idx), 3, len(f_hz)), dtype=np.complex128)
    for fk in range(N_INNER_FOLDS):
        cm_k = DispersiveNeuroCMv3(**cm_config).to(device)
        cm_k.load_state_dict({k: v.to(device) for k, v in cm_states[fk].items()})
        x_va_k = torch.from_numpy(((X_val_blind - scaler_means[fk]) / scaler_stds[fk]).astype(np.float32)).to(device)
        val_cm_accum += _batched_cm_eval_complex128(cm_k, x_va_k, omega_t)
    val_curves = val_cm_accum / N_INNER_FOLDS
    blind_s1_metrics = compute_val_selection_metrics(S_val_blind, project_passivity_np(_assemble_complex128(val_curves)), f_hz)

    val_curves = apply_s11_oof_calibrator(X_val_blind, val_curves, f_hz, s11_cal)
    blind_s2_metrics = compute_val_selection_metrics(S_val_blind, project_passivity_np(_assemble_complex128(val_curves)), f_hz)

    val_curves[:, 1, :] = apply_tail_calibrator(X_val_blind, val_curves[:, 1, :], regions, tail_cal, amp_mlp, device)
    blind_final_pred = project_passivity_np(_assemble_complex128(val_curves))
    blind_final_metrics = compute_val_selection_metrics(S_val_blind, blind_final_pred, f_hz)

    print(
        f"[BLIND fold_0.val (N=1000)] R2={blind_final_metrics['r2']:.6f} MAE={blind_final_metrics['mag_mae']:.5f} "
        f"SSE(med/p95/max)={blind_final_metrics['sse_med']:.3f}/{blind_final_metrics['sse_p95']:.3f}/{blind_final_metrics['sse_max']:.3f} | "
        f"tzF1={blind_final_metrics['tz_f1']:.4f} exact={blind_final_metrics['tz_exact_count_rate']:.3f} "
        f"tzP95={blind_final_metrics['tz_shift_p95_mhz']:.3f}MHz depthP95={blind_final_metrics['tz_depth_p95_db']:.2f}dB | "
        f"gd={blind_final_metrics['pb_gd_mae_ns']:.3f}ns maxIL={blind_final_metrics['pb_max_il_mae_db']:.3f}dB | "
        f"sb_dB={blind_final_metrics['sb_s21_db_mae']:.4f} sbPhP95={blind_final_metrics['sb_phase_p95_deg']:.3f}° | "
        f"score={blind_final_metrics['val_select_score']:.4f}",
        flush=True,
    )

    (MODEL_DIR / "oof_and_val_metrics.json").write_text(
        json.dumps(
            {
                "fold_metrics_inner": fold_metrics,
                "oof_4000": {"stage1": oof_s1_metrics, "stage2": oof_s2_metrics, "final": oof_final_metrics},
                "blind_val_1000": {"stage1": blind_s1_metrics, "stage2": blind_s2_metrics, "final": blind_final_metrics},
                "s11_cal_enabled": bool(s11_cal["enabled"]),
                "s11_cal_mode": s11_cal["mode"],
                "s11_cal_alpha": float(s11_cal["alpha"]),
                "tail_cal_selected": tail_cal["selected"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    n_cm_params = sum(p.numel() for p in DispersiveNeuroCMv3(**cm_config).parameters())
    n_cal_params = sum(p.numel() for p in amp_mlp.parameters()) if tail_cal["selected"]["amplitude"] == "db_ridge_mlp" else 0
    n_params = N_INNER_FOLDS * n_cm_params + n_cal_params

    save_train_meta(
        MODEL_DIR,
        model_id=MODEL_ID,
        display_name="Dispersive Uneven-Q Neuro-CM TZ v3 (Inner 5-Fold)",
        author="server_team",
        model_type="hybrid",
        architecture="5x DispersiveNeuroCMv3 (M0+wM1, hop2, sym6_Q, drop=0.04) + OOF S11 Merge + OOF S21 TailCal",
        description=(
            "Строго без утечек: внутренний 5-фолдовый ансамбль внутри fold_0.train (4000) с очищенной физикой "
            "(88 выходов: M0+wM1, 10 связей hop-2, 6 пар Q_k), усиленной регуляризацией (dropout=0.04, wd=3e-3), "
            "фокус-маской TZ ±1 МГц в дБ-лоссе + согласованной OOF-калибровкой S11/S22 и хвостов S21."
        ),
        fold="fold_0",
        seed=SEED,
        train_time_sec=elapsed_sec,
        n_params=n_params,
        extra={
            "oof_4000_r2": oof_final_metrics["r2"],
            "oof_4000_tz_f1": oof_final_metrics["tz_f1"],
            "blind_val_r2": blind_final_metrics["r2"],
            "blind_val_mag_mae": blind_final_metrics["mag_mae"],
            "blind_val_tz_f1": blind_final_metrics["tz_f1"],
            "blind_val_sb_phase_p95_deg": blind_final_metrics["sb_phase_p95_deg"],
            "blind_val_select_score": blind_final_metrics["val_select_score"],
            "s11_cal_enabled": bool(s11_cal["enabled"]),
            "tail_cal_selected": tail_cal["selected"],
        },
    )
    print(f"[TRAIN DONE] {MODEL_ID} | params={n_params:,} | time={elapsed_sec:.1f}s", flush=True)


if __name__ == "__main__":
    main()
