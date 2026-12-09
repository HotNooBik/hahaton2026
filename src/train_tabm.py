"""Step 4: Train TabM-mini (k=32 heads) + EMA + optional L-BFGS polish on fold_0."""

from __future__ import annotations

import argparse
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
from src.losses import compute_loss, decode_coeffs_to_s3, max_sigma_max_np  # noqa: E402
from src.models import ModelEMA, TabMMini  # noqa: E402
from src.train_baseline import (  # noqa: E402
    SEED,
    _gpu_val_metrics,
    decode_to_complex128,
    load_fold0_tensors,
    set_seed,
)


def pick_best_loss_mode(fold0_dir: Path) -> str:
    """Pick loss mode ('mse' or 'composite') from baseline summaries by higher val R^2."""
    mse_summary = fold0_dir / "baseline_mse" / "summary.json"
    comp_summary = fold0_dir / "baseline_composite" / "summary.json"
    if not (mse_summary.exists() and comp_summary.exists()):
        return "composite"
    s_mse = json.loads(mse_summary.read_text(encoding="utf-8"))
    s_comp = json.loads(comp_summary.read_text(encoding="utf-8"))
    chosen = "composite" if s_comp["val_r2"] >= s_mse["val_r2"] else "mse"
    print(
        f"Auto-selected loss='{chosen}' "
        f"(baseline_mse R2={s_mse['val_r2']:.6f}, baseline_composite R2={s_comp['val_r2']:.6f})"
    )
    return chosen


def select_best_model_manifest(fold0_dir: Path) -> dict:
    """Compare baseline_mse, baseline_composite, and tabm by val_r2 and write manifest."""
    candidates = []
    for name in ("baseline_mse", "baseline_composite", "tabm"):
        summary_path = fold0_dir / name / "summary.json"
        if summary_path.exists():
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            candidates.append(
                {
                    "name": name,
                    "arch": data["arch"],
                    "loss_mode": data["loss_mode"],
                    "val_r2": float(data["val_r2"]),
                    "val_magnitude_mae": float(data["val_magnitude_mae"]),
                    "checkpoint_path": str(Path("artifacts") / "fold0" / name / "best_model.pt"),
                    "summary_path": str(Path("artifacts") / "fold0" / name / "summary.json"),
                    "val_predictions_path": str(
                        Path("artifacts") / "fold0" / name / "val_predictions.npz"
                    ),
                }
            )
    if not candidates:
        raise RuntimeError("No trained model summaries found in artifacts/fold0")
    best = max(candidates, key=lambda c: c["val_r2"])
    manifest = {
        "best_model": best["name"],
        "arch": best["arch"],
        "loss_mode": best["loss_mode"],
        "val_r2": best["val_r2"],
        "val_magnitude_mae": best["val_magnitude_mae"],
        "checkpoint_path": best["checkpoint_path"],
        "scaler_path": "artifacts/fold0/scaler.npz",
        "svd_path": "artifacts/fold0/svd.npz",
        "candidates": candidates,
    }
    (fold0_dir / "best_model_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Best model manifest -> {best['name']} (val R2={best['val_r2']:.6f})")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss", choices=["auto", "mse", "composite"], default="auto")
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=3e-3)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--lbfgs-steps", type=int, default=20)
    args = parser.parse_args()

    set_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda")

    fold0_dir = PROJECT_ROOT / "artifacts" / "fold0"
    out_dir = fold0_dir / "tabm"
    out_dir.mkdir(parents=True, exist_ok=True)

    loss_mode = pick_best_loss_mode(fold0_dir) if args.loss == "auto" else args.loss
    data = load_fold0_tensors(device)
    r_c = data["r_c"]

    model = TabMMini(
        n_features=17,
        d_emb=16,
        hidden_dim=512,
        n_blocks=4,
        k=args.k,
        out_dim=2 * r_c,
        sigma=args.sigma,
        c_scale=data["c_scale_t"],
    ).to(device)
    ema = ModelEMA(model, decay=0.999)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    n_train = data["X_train_t"].shape[0]
    best_r2 = -1e9
    best_epoch = -1
    best_state = None
    no_improve = 0
    history = []

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, args.batch_size):
            idx = perm[start : start + args.batch_size]
            xb = data["X_train_t"][idx]
            tre = data["y_train_re_t"][idx].unsqueeze(1)  # (B, 1, 3, 2001)
            tim = data["y_train_im_t"][idx].unsqueeze(1)

            optimizer.zero_grad(set_to_none=True)
            c_heads = model(xb)  # (B, k, 2*r_c)
            pre, pim = decode_coeffs_to_s3(
                c_heads, data["mu_re_t"], data["mu_im_t"], data["v_re_t"], data["v_im_t"]
            )
            loss, _ = compute_loss(pre, pim, tre, tim, mode=loss_mode)
            if not torch.isfinite(loss):
                raise RuntimeError(f"tabm: non-finite loss at epoch {epoch}")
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
            c_val = model(data["X_val_t"]).mean(dim=1)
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

        if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
            print(
                f"[tabm] Ep {epoch:3d}/{args.epochs} | tr_loss={train_loss:.3e} | "
                f"val_loss={val_loss:.3e} | val_R2={val_r2:.6f} | MagMAE={val_mae:.3e} | best={best_r2:.6f}@{best_epoch}"
            )

        if epoch >= 160 and no_improve >= args.patience:
            print(f"[tabm] Early stopping at epoch {epoch} (best={best_r2:.6f}@{best_epoch})")
            break

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Exact complex128 val R^2 before L-BFGS
    model.eval()
    with torch.no_grad():
        c_val = model(data["X_val_t"]).mean(dim=1)
        vre, vim = decode_coeffs_to_s3(
            c_val, data["mu_re_t"], data["mu_im_t"], data["v_re_t"], data["v_im_t"]
        )
        s_pred_pre = decode_to_complex128(vre.cpu().numpy(), vim.cpu().numpy())
    assert np.isfinite(s_pred_pre).all()
    pre_metrics = ref.response_metrics(data["S_val"], s_pred_pre)
    pre_r2 = float(pre_metrics["r2"])
    s_pred = s_pred_pre
    lbfgs_accepted = False

    if args.lbfgs_steps > 0:
        print(f"[tabm] Running optional L-BFGS polish ({args.lbfgs_steps} steps, chunked grad)...")
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=0.5,
            max_iter=args.lbfgs_steps,
            history_size=10,
            line_search_fn="strong_wolfe",
        )
        chunk_size = 250
        x_tr = data["X_train_t"]
        y_re_tr = data["y_train_re_t"]
        y_im_tr = data["y_train_im_t"]

        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            total_loss = 0.0
            for start in range(0, n_train, chunk_size):
                end = min(start + chunk_size, n_train)
                weight = (end - start) / float(n_train)
                c_heads = model(x_tr[start:end])
                pre, pim = decode_coeffs_to_s3(
                    c_heads, data["mu_re_t"], data["mu_im_t"], data["v_re_t"], data["v_im_t"]
                )
                chunk_loss, _ = compute_loss(
                    pre,
                    pim,
                    y_re_tr[start:end].unsqueeze(1),
                    y_im_tr[start:end].unsqueeze(1),
                    mode=loss_mode,
                )
                scaled = chunk_loss * weight
                scaled.backward()
                total_loss += float(scaled.detach())
            return torch.tensor(total_loss, device=device, dtype=torch.float32)

        model.train()
        try:
            lbfgs.step(closure)
            model.eval()
            with torch.no_grad():
                c_val_l = model(data["X_val_t"]).mean(dim=1)
                vre_l, vim_l = decode_coeffs_to_s3(
                    c_val_l, data["mu_re_t"], data["mu_im_t"], data["v_re_t"], data["v_im_t"]
                )
                s_pred_l = decode_to_complex128(vre_l.cpu().numpy(), vim_l.cpu().numpy())
            if np.isfinite(s_pred_l).all():
                post_metrics = ref.response_metrics(data["S_val"], s_pred_l)
                post_r2 = float(post_metrics["r2"])
                if post_r2 > pre_r2:
                    lbfgs_accepted = True
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    s_pred = s_pred_l
                    print(f"[tabm] L-BFGS accepted: val R2 {pre_r2:.6f} -> {post_r2:.6f}")
                else:
                    print(f"[tabm] L-BFGS rejected (R2 {pre_r2:.6f} -> {post_r2:.6f}), keeping EMA.")
                    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            else:
                print("[tabm] L-BFGS produced non-finite output, keeping EMA.")
                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        except Exception as exc:
            print(f"[tabm] L-BFGS skipped due to error ({exc}), keeping EMA.")
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_time_sec = time.perf_counter() - t0

    assert np.isfinite(s_pred).all()
    ref_metrics = ref.response_metrics(data["S_val"], s_pred)
    sse = ref.per_sample_squared_error(data["S_val"], s_pred)
    max_smax = max_sigma_max_np(s_pred)

    torch.save(
        {
            "arch": "TabMMini",
            "loss_mode": loss_mode,
            "r_c": r_c,
            "n_features": 17,
            "d_emb": 16,
            "hidden_dim": 512,
            "n_blocks": 4,
            "k": args.k,
            "sigma": args.sigma,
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
        "name": "tabm",
        "arch": "TabMMini",
        "loss_mode": loss_mode,
        "k": args.k,
        "r_c": r_c,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": int(best_epoch),
        "epochs_ran": int(len(history)),
        "lbfgs_accepted": lbfgs_accepted,
        "pre_lbfgs_val_r2": pre_r2,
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
        f"[tabm] DONE | R2={summary['val_r2']:.6f} | "
        f"MagMAE={summary['val_magnitude_mae']:.5f} | max_smax={max_smax:.5f} | "
        f"time={train_time_sec:.1f}s"
    )
    select_best_model_manifest(fold0_dir)


if __name__ == "__main__":
    main()
