"""Train the existing PCA + Ridge + residual MLP architecture on team fold_0."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

MODEL_DIR = Path(__file__).resolve().parent
ROOT = MODEL_DIR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.reference import case01_reference as ref
from models.alexander_pca_ridge_mlp_v1.model import (
    CHECKPOINT_VERSION,
    Model,
    PCARidgeEnsemble,
    RESPONSE_SHAPE,
    frequency_taper,
    quadratic_features,
    residual_network,
    warp_responses,
)
from src.hw_utils import save_train_meta


@dataclass(frozen=True)
class Config:
    seeds: tuple[int, ...] = (2026, 2077, 2092)
    rank: int = 144
    width: int = 256
    ridge_alphas: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    batch_size: int = 256
    epochs: int = 520
    patience: int = 55
    learning_rate: float = 0.001
    weight_decay: float = 0.0001


def read_fold(artifacts: Path):
    splits_path = artifacts / "splits.json"
    split_bytes = splits_path.read_bytes()
    fold = json.loads(split_bytes)["folds"]["fold_0"]
    train_idx = np.asarray(fold["train"], dtype=np.int64)
    val_idx = np.asarray(fold["val"], dtype=np.int64)
    if len(train_idx) != 4000 or len(val_idx) != 1000 or np.intersect1d(train_idx, val_idx).size:
        raise ValueError("Expected disjoint fold_0 train and val with 4000 and 1000 rows")
    indices = np.concatenate((train_idx, val_idx))
    with np.load(artifacts / "dataset.npz", allow_pickle=False) as data:
        geometry = ref.validate_geometry(data["X"][indices])
        grid = ref.validate_frequency_grid(data["f_hz"])
        selected = data["S"][indices[:, None], :, [0, 1, 1], [0, 0, 1]].transpose(0, 2, 1)
    ri = np.empty((len(indices), *RESPONSE_SHAPE), dtype=np.float32)
    ri[..., 0], ri[..., 1] = selected.real, selected.imag
    return geometry, grid, ri, len(train_idx), hashlib.sha256(split_bytes).hexdigest()


def fit_shift(f_hz, ri, geometry):
    central = np.abs(f_hz - 12.73e9) <= 45e6
    power = np.square(ri[:, central, 1, :]).sum(axis=-1)
    total = power.sum(axis=1)
    if np.any(total <= 0):
        raise ValueError("Expected nonzero transmission for frequency alignment")
    centroid = (power @ (f_hz[central] - 12.73e9)) / total
    return np.linalg.lstsq(np.column_stack((np.ones(len(geometry)), geometry)), centroid, rcond=None)[0]


def fit_ridge(x_train, z_train, x_val, z_val, alphas):
    design, val_design = quadratic_features(x_train), quadratic_features(x_val)
    gram, rhs = design.T @ design, design.T @ z_train
    penalty = torch.eye(gram.shape[0], device=gram.device)
    penalty[0, 0] = 0
    best_loss = float("inf")
    for alpha in alphas:
        weight = torch.linalg.solve(gram + alpha * penalty, rhs)
        loss = (val_design @ weight - z_val).square().mean().item()
        if loss < best_loss:
            best_loss, best_weight, best_alpha = loss, weight, alpha
    return best_weight, best_alpha


def fit_member(x_train, target, x_val, val_target, config, seed, r2_from_loss):
    torch.manual_seed(seed)
    network = residual_network(config.rank, config.width).to(x_train.device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    best_loss, best_epoch = float("inf"), 0
    history = []
    for epoch in range(1, config.epochs + 1):
        network.train()
        permutation = torch.randperm(len(x_train), device=x_train.device)
        total_loss = torch.zeros((), device=x_train.device)
        for batch in permutation.split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = (network(x_train[batch]) - target[batch]).square().mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(batch)
        network.eval()
        with torch.no_grad():
            val_loss = (network(x_val) - val_target).square().mean().item()
        if not np.isfinite(val_loss):
            raise ValueError(f"Nonfinite loss for seed {seed} at epoch {epoch}")
        history.append({
            "epoch": epoch, "train_loss": total_loss.item() / len(x_train),
            "val_loss": val_loss, "val_r2": r2_from_loss(val_loss),
        })
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {name: value.detach().clone() for name, value in network.state_dict().items()}
        if epoch == 1 or epoch % 100 == 0:
            print(f"seed={seed} epoch={epoch:3d} val_mse={val_loss:.6f}", flush=True)
        if epoch - best_epoch >= config.patience:
            break
    return best_state, best_epoch, history


def train(artifacts: Path, device: torch.device, config: Config) -> None:
    geometry, grid, ri, n_train, split_hash = read_fold(artifacts)
    started = perf_counter()
    torch.manual_seed(config.seeds[0])

    center, scale = geometry[:n_train].mean(axis=0), geometry[:n_train].std(axis=0)
    if np.any(scale == 0):
        raise ValueError("Every geometry feature must vary on fold_0 train")
    normalized = (geometry - center) / scale
    shift_weight = fit_shift(grid, ri[:n_train], normalized[:n_train])
    shifts = normalized @ shift_weight[1:] + shift_weight[0]
    taper = frequency_taper(grid)
    aligned = warp_responses(ri, grid, shifts, taper)
    del ri
    x = torch.as_tensor(normalized, device=device, dtype=torch.float32)
    y = torch.as_tensor(aligned.reshape(len(aligned), -1), device=device)
    x_train, x_val = x[:n_train], x[n_train:]
    response_center = y[:n_train].mean(dim=0)
    train_centered, val_centered = y[:n_train] - response_center, y[n_train:] - response_center
    _, _, vectors = torch.pca_lowrank(train_centered, q=config.rank + 12, center=False, niter=4)
    basis = vectors[:, :config.rank].T.contiguous()
    z_train, z_val = train_centered @ basis.T, val_centered @ basis.T
    pca_sse = (val_centered - z_val @ basis).square().sum(dtype=torch.float64).item()
    sst = (val_centered - val_centered.mean(dim=0)).square().sum(dtype=torch.float64).item()
    del aligned, y, train_centered, val_centered, vectors
    ridge, alpha = fit_ridge(x_train, z_train, x_val, z_val, config.ridge_alphas)
    train_residual = z_train - quadratic_features(x_train) @ ridge
    val_residual = z_val - quadratic_features(x_val) @ ridge
    residual_scale = train_residual.square().mean().sqrt().clamp_min(1e-8)
    loss_to_sse = val_residual.numel() * residual_scale.square().item()

    def r2_from_loss(loss):
        # Orthonormal PCA separates reconstruction SSE from coefficient SSE.
        return 1 - (pca_sse + loss_to_sse * loss) / sst

    tensors = {
        "geometry_center": torch.from_numpy(center), "geometry_scale": torch.from_numpy(scale),
        "frequencies_hz": torch.from_numpy(grid), "response_center": response_center.cpu(),
        "basis": basis.cpu(), "ridge_weight": ridge.cpu(), "residual_scale": residual_scale.cpu(),
        "shift_weight": torch.from_numpy(shift_weight), "taper": torch.from_numpy(taper),
    }
    print(f"fold_0: {n_train} train, {len(x_val)} val; PCA rank={config.rank}; ridge_alpha={alpha:g}", flush=True)
    histories, best_epochs, states = [], [], []
    for seed in config.seeds:
        state, best_epoch, history = fit_member(
            x_train, train_residual / residual_scale, x_val, val_residual / residual_scale,
            config, seed, r2_from_loss,
        )
        states.append(state)
        best_epochs.append(best_epoch)
        histories.append(history)
    net = PCARidgeEnsemble(tensors, config.width, len(states))
    for member, state in zip(net.residuals, states):
        member.load_state_dict(state)
    elapsed = perf_counter() - started

    torch.save({
        "version": CHECKPOINT_VERSION, "parameters": list(ref.PARAMETER_NAMES), "fold": "fold_0",
        "split_sha256": split_hash, "width": config.width, "members": len(states),
        "state": net.eval().state_dict(),
    }, MODEL_DIR / "weights.pt")
    save_train_meta(
        MODEL_DIR, model_id=Model.model_id, display_name=Model.display_name, author=Model.author,
        model_type=Model.model_type, architecture=Model.architecture,
        description="Frequency alignment, real PCA, quadratic Ridge and three SiLU MLPs trained on its residual.",
        fold="fold_0", seed=config.seeds[0], train_time_sec=elapsed,
        n_params=sum(p.numel() for p in net.parameters()),
        extra={
            "config": asdict(config), "device": str(device), "split_sha256": split_hash,
            "n_train": n_train, "n_val": len(x_val), "ridge_alpha": alpha,
            "pca_oracle_r2_aligned": r2_from_loss(0.0), "best_epochs": best_epochs,
            "history_seed": config.seeds[0], "history_r2_space": "aligned PCA reconstruction before passivity",
        },
    )
    (MODEL_DIR / "history.json").write_text(json.dumps(histories[0], indent=2) + "\n", encoding="utf-8")
    print(f"Trained in {elapsed:.1f} s on {device}; best epochs {best_epochs}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable in this environment")
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    train(ROOT / "artifacts", torch.device(args.device), Config())


if __name__ == "__main__":
    main()
