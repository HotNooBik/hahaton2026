"""Fit Neuro-CM and residual POD-TabM experts for a leakage-free stacking pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


def load_data(repo: Path):
    split = json.loads((repo / 'artifacts' / 'splits.json').read_text(encoding='utf-8'))
    fold = split['folds']['fold_0']
    train_idx = np.asarray(fold['train'], dtype=np.int64)
    val_idx = np.asarray(fold['val'], dtype=np.int64)
    if len(train_idx) != 4000 or len(val_idx) != 1000 or np.intersect1d(train_idx, val_idx).size:
        raise ValueError('Expected the team fold_0 train/val split')
    with np.load(repo / 'artifacts' / 'dataset.npz') as data:
        x = data['X']
        f_hz = data['f_hz']
        s = data['S']
    return x, f_hz, s, train_idx, val_idx


def pack_response(s: np.ndarray) -> np.ndarray:
    return np.stack((s[..., 0, 0], s[..., 1, 0], s[..., 1, 1]), axis=1)


def save_npz(path: Path, **arrays) -> None:
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.savez(stream, **arrays)
    temp.replace(path)


def physical_prediction(cm, x, omega):
    with torch.no_grad():
        re_im = [cm(batch, omega) for batch in x.split(160)]
        return torch.cat([torch.complex(real, imag) for real, imag in re_im])


def fit_cm(layers, x, target, omega, epochs, stride, label):
    cm = layers.FastNeuroCM().to(x.device)
    optimizer = torch.optim.AdamW(cm.parameters(), lr=3e-3, weight_decay=1e-4, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    ema = layers.ModelEMA(cm, decay=0.997)
    start = time.perf_counter()
    cm.train()
    for epoch in range(epochs):
        spacing = stride if epoch < 0.9 * epochs else min(stride, 2)
        frequency = slice(epoch % spacing, None, spacing)
        total_loss = torch.zeros((), device=x.device)
        for batch in torch.randperm(len(x), device=x.device).split(64):
            optimizer.zero_grad(set_to_none=True)
            pred_re, pred_im = cm(x[batch], omega[frequency])
            expected = target[batch, :, frequency]
            loss = layers.compute_hybrid_loss(
                pred_re, pred_im, expected.real, expected.imag,
                w_mag=0.05, w_diff=0.02 / (spacing * spacing), w_pel=0.0,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cm.parameters(), 2.0)
            optimizer.step()
            ema.update(cm)
            total_loss += loss.detach() * len(batch)
        schedule.step()
        mean_loss = float(total_loss / len(x))
        if not np.isfinite(mean_loss):
            raise RuntimeError(f'{label} CM: non-finite loss at epoch {epoch + 1}')
        if epoch == 0 or (epoch + 1) % 40 == 0 or epoch + 1 == epochs:
            print(f'{label} CM {epoch + 1}/{epochs}: loss={mean_loss:.6g}, {time.perf_counter() - start:.1f}s', flush=True)
    ema.copy_to(cm)
    return cm.eval()


def fit_pod(layers, x, residual, epochs, rank, label):
    center = residual.mean(dim=0)
    centered = residual - center
    _, singular, vectors = torch.svd_lowrank(centered, q=rank + 12, niter=3)
    basis = vectors[:, :rank].mH.contiguous()
    coefficients = centered @ basis.mH.contiguous()
    expected = torch.cat((coefficients.real, coefficients.imag), dim=1)
    coeff_scale = singular[:rank].repeat(2) / np.sqrt(2 * len(x))
    res_model = layers.ResidualPODTabM(out_dim=2 * rank, c_scale=coeff_scale).to(x.device)
    optimizer = torch.optim.AdamW(res_model.parameters(), lr=1e-3, weight_decay=3e-3, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    ema = layers.ModelEMA(res_model, decay=0.995)
    start = time.perf_counter()
    res_model.train()
    for epoch in range(epochs):
        total_loss = torch.zeros((), device=x.device)
        for batch in torch.randperm(len(x), device=x.device).split(128):
            optimizer.zero_grad(set_to_none=True)
            pred = res_model(x[batch])
            error = pred - expected[batch, None]
            loss = error.square().sum(dim=-1).mean() / residual.shape[1]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(res_model.parameters(), 5.0)
            optimizer.step()
            ema.update(res_model)
            total_loss += loss.detach() * len(batch)
        schedule.step()
        mean_loss = float(total_loss / len(x))
        if not np.isfinite(mean_loss):
            raise RuntimeError(f'{label} POD: non-finite loss at epoch {epoch + 1}')
        if epoch == 0 or (epoch + 1) % 40 == 0 or epoch + 1 == epochs:
            print(f'{label} POD {epoch + 1}/{epochs}: loss={mean_loss:.6g}, {time.perf_counter() - start:.1f}s', flush=True)
    ema.copy_to(res_model)
    return res_model.eval(), center, basis


def project(ref, layers, response):
    s = ref.assemble_sparams(response[:, 0], response[:, 1], response[:, 2])
    return pack_response(layers.project_passivity_np(s)).astype(np.complex64)


def fit_partition(args, label, x, f_hz, s, train, predict):
    from ml.reference import case01_reference as ref
    import layers

    path = args.output / f'{label}_predictions.npz'
    if path.exists():
        with np.load(path) as cache:
            np.testing.assert_array_equal(cache['indices'], predict)
            np.testing.assert_array_equal(cache['fit_indices'], train)
        print(f'{label}: using saved predictions', flush=True)
        return

    print(f'{label}: fitting on {len(train)}, predicting {len(predict)}', flush=True)
    seed = args.seed + len(train) + int(predict[0])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    x_train = x[train]
    mean = x_train.mean(axis=0)
    scale = np.maximum(x_train.std(axis=0), 1e-12)
    def to_gpu(arr):
        return torch.as_tensor(arr, dtype=torch.float32, device='cuda')

    fit_x = to_gpu((x_train - mean) / scale)
    pred_x = to_gpu((x[predict] - mean) / scale)
    omega = to_gpu(layers.compute_omega_np(f_hz))
    target = torch.as_tensor(pack_response(s[train]), dtype=torch.complex64, device='cuda')

    cm = fit_cm(layers, fit_x, target, omega, args.cm_epochs, args.stride, label)
    fit_cm_curve = physical_prediction(cm, fit_x, omega)
    pred_cm_curve = physical_prediction(cm, pred_x, omega)
    res_model, center, basis = fit_pod(
        layers, fit_x, (target - fit_cm_curve).flatten(1), args.pod_epochs, args.rank, label,
    )
    with torch.no_grad():
        coeff = torch.cat([res_model(batch).mean(dim=1) for batch in pred_x.split(160)])
        complex_coeff = torch.complex(coeff[:, :args.rank], coeff[:, args.rank:])
        residual = (center + complex_coeff @ basis).reshape_as(pred_cm_curve)

    if label == 'refit':
        checkpoint = args.output / 'refit_weights.pt'
        temp = checkpoint.with_suffix('.tmp')
        torch.save({
            'cm_state': {key: value.cpu() for key, value in cm.state_dict().items()},
            'pod_state': {key: value.cpu() for key, value in res_model.state_dict().items()},
            'center': center.cpu(), 'basis': basis.cpu(), 'rank': args.rank,
            'mean': torch.from_numpy(mean), 'scale': torch.from_numpy(scale),
        }, temp)
        temp.replace(checkpoint)

    cm_pred = project(ref, layers, pred_cm_curve.cpu().numpy())
    hybrid_pred = project(ref, layers, (pred_cm_curve + residual).cpu().numpy())
    save_npz(path, fit_indices=train, indices=predict, cm=cm_pred, hybrid=hybrid_pred)
    print(f'{label}: saved predictions', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--cm-epochs', default=320, type=int)
    p.add_argument('--pod-epochs', default=125, type=int)
    p.add_argument('--stride', default=4, type=int)
    p.add_argument('--rank', default=120, type=int)
    p.add_argument('--folds', default=3, type=int)
    p.add_argument('--seed', default=42, type=int)
    args = p.parse_args()
    repo = args.repo.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for expert training')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    configuration = {k: v for k, v in vars(args).items() if k not in ('repo', 'output')}
    config_path = args.output / 'expert_config.json'
    if config_path.is_file() and json.loads(config_path.read_text()) != configuration:
        raise ValueError('Use a new output directory for a different expert configuration')
    config_path.write_text(json.dumps(configuration, indent=2) + '\n')
    print(torch.__version__, torch.cuda.get_device_name(), configuration, flush=True)
    x, f_hz, s, train_idx, val_idx = load_data(repo)
    shuffled = np.random.default_rng(args.seed).permutation(train_idx)
    for fold_id, held_out in enumerate(np.array_split(shuffled, args.folds)):
        fit_idx = train_idx[~np.isin(train_idx, held_out)]
        fit_partition(args, f'oof_{fold_id}', x, f_hz, s, fit_idx, held_out)
    fit_partition(args, 'refit', x, f_hz, s, train_idx, val_idx)


if __name__ == '__main__':
    main()
