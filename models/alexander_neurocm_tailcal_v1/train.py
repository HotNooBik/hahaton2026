"""Calibrate the guarded response and compare it with OOF-trained stacking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn

from calibration import DB_FLOOR, Regions, db, features, quadratic
from fit_experts import load_data, pack_response, save_npz


PHASE_FLOOR_DB = -100.0
AMP_METHODS = ('cm', 'fixed_pod', 'fixed_oof', 'linear_gate', 'mlp_gate', 'db_ridge', 'db_ridge_mlp')
PHASE_METHODS = ('cm', 'pod', 'ridge')
F0_METHODS = ('cm', 'fixed_pod', 'ridge', 'ridge_mlp')


def tail_percentile(error):
    return np.percentile(error, 95, axis=1)


def p95(value):
    return float(np.percentile(value, 95))


def ridge_fit(design, target, alpha):
    gram = design.T @ design
    penalty = np.eye(len(gram)) * alpha
    penalty[0, 0] = 0.0
    return np.linalg.solve(gram + penalty, design.T @ target).astype(np.float32)


def tensor(arr, device):
    return torch.as_tensor(np.asarray(arr), device=device, dtype=torch.float32)


def basis_fit(response, rank, device):
    center = response.mean(axis=0).astype(np.float32)
    y = tensor(response - center, device)
    with torch.no_grad():
        _, _, vectors = torch.svd_lowrank(y, q=rank + 5, niter=2)
    return center, vectors[:, :rank].T.contiguous().cpu().numpy()


def p95_loss(error):
    within_row = error.topk(max(1, int(error.shape[1] * 0.08)), dim=1).values.mean(dim=1)
    per_row = 0.5 * error.mean(dim=1) + 0.5 * within_row
    over_rows = per_row.topk(max(1, int(len(per_row) * 0.15))).values.mean()
    return 0.7 * per_row.mean() + 0.3 * over_rows


def optimize_small(model, inputs, objective, epochs, anchor=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(epochs):
        for rows in torch.randperm(len(inputs), device=inputs.device).split(192):
            optimizer.zero_grad(set_to_none=True)
            result = model(inputs[rows])
            loss = objective(rows, result)
            if anchor is not None:
                loss = loss + 0.025 * (torch.sigmoid(result) - anchor).square().mean()
            loss.backward()
            optimizer.step()
    return model.eval()


def fixed_weights(cm_mag, hybrid_mag, truth_db, regions):
    weights = []
    for side in range(2):
        mask = regions.tail_side == side
        cm, hybrid = cm_mag[:, mask], hybrid_mag[:, mask]
        correction = (hybrid - cm) * regions.tail_taper[mask]
        trials = np.linspace(0, 1, 11)
        scores = [p95(tail_percentile(np.abs(db(cm + weight * correction) - truth_db[:, mask]))) for weight in trials]
        weights.append(trials[int(np.argmin(scores))])
    return np.asarray(weights, dtype=np.float32)


def fit_meta(x, cm, hybrid, truth, regions, device, seed):
    torch.manual_seed(seed)
    raw_features = features(x, cm, hybrid, regions)
    mean = raw_features.mean(axis=0)
    scale = np.maximum(raw_features.std(axis=0), 1e-5)
    standardized = np.clip((raw_features - mean) / scale, -7, 7)
    design = quadratic(standardized)
    inputs = tensor(standardized, device)
    target_tail = truth[:, 1, regions.tail]
    cm_tail = cm[:, 1, regions.tail]
    cm_mag = np.abs(cm_tail)
    hybrid_mag = np.abs(hybrid[:, 1, regions.tail])
    truth_db = db(np.abs(target_tail))
    tail_error = truth_db - db(cm_mag)
    fixed = fixed_weights(cm_mag, hybrid_mag, truth_db, regions)
    sides = torch.as_tensor(regions.tail_side, device=device)
    correction = tensor((hybrid_mag - cm_mag) * regions.tail_taper, device)
    cm_m = tensor(cm_mag, device)
    target_d = tensor(truth_db, device)
    fixed_t = tensor(fixed, device)

    def gate_loss(rows, logits):
        weight = torch.sigmoid(logits)[:, sides]
        pred_db = 20.0 * torch.log10((cm_m[rows] + weight * correction[rows]).clamp_min(DB_FLOOR))
        return p95_loss((pred_db - target_d[rows]).abs())

    linear_gate = nn.Linear(inputs.shape[1], 2).to(device)
    mlp_gate = nn.Sequential(nn.Linear(inputs.shape[1], 48), nn.SiLU(), nn.Linear(48, 2)).to(device)
    with torch.no_grad():
        for last in (linear_gate, mlp_gate[-1]):
            last.weight.zero_()
            last.bias.copy_(torch.logit(fixed_t.clamp(0.08, 0.92)))
    optimize_small(linear_gate, inputs, gate_loss, 45, fixed_t)
    optimize_small(mlp_gate, inputs, gate_loss, 65, fixed_t)

    amp_mean, amp_basis = basis_fit(tail_error, 48, device)
    amp_coeff = ridge_fit(design, (tail_error - amp_mean) @ amp_basis.T, 30.0)
    amp_fit = amp_mean + design @ amp_coeff @ amp_basis
    base_amp = tensor(amp_fit, device)
    target_amp = tensor(tail_error, device)
    amp_basis_t = tensor(amp_basis, device)
    taper = tensor(regions.tail_taper, device)
    amp_mlp = nn.Sequential(nn.Linear(inputs.shape[1], 96), nn.SiLU(), nn.Linear(96, len(amp_basis))).to(device)
    nn.init.zeros_(amp_mlp[-1].weight)
    nn.init.zeros_(amp_mlp[-1].bias)

    def amplitude_loss(rows, coeff):
        error = (base_amp[rows] + coeff @ amp_basis_t).clamp(-1.5, 1.5) * taper - target_amp[rows]
        return p95_loss(error.abs())

    optimize_small(amp_mlp, inputs, amplitude_loss, 45)

    phase_error = np.angle(target_tail * cm_tail.conj())
    phase_error = np.where(truth_db >= PHASE_FLOOR_DB, phase_error, 0.0)
    phase_mean, phase_basis = basis_fit(phase_error, 10, device)
    phase_coeff = ridge_fit(design, (phase_error - phase_mean) @ phase_basis.T, 60.0)

    f0_error = db(np.abs(truth[:, 1, regions.f0])) - db(np.abs(cm[:, 1, regions.f0]))
    f0_coeff = ridge_fit(design, f0_error, 60.0)
    f0_linear = tensor(design @ f0_coeff, device)[:, None]
    f0_target = tensor(f0_error, device)[:, None]
    center_mlp = nn.Sequential(nn.Linear(inputs.shape[1], 32), nn.SiLU(), nn.Linear(32, 1)).to(device)
    nn.init.zeros_(center_mlp[-1].weight)
    nn.init.zeros_(center_mlp[-1].bias)

    def f0_loss(rows, extra):
        error = (f0_linear[rows] + extra).clamp(-0.65, 0.65) - f0_target[rows]
        return p95_loss(error.abs())

    optimize_small(center_mlp, inputs, f0_loss, 40)
    return dict(feature_mean=mean, feature_scale=scale, fixed=fixed, linear_gate=linear_gate, mlp_gate=mlp_gate,
                amp_mean=amp_mean, amp_basis=amp_basis, amp_coeff=amp_coeff, amp_mlp=amp_mlp,
                phase_mean=phase_mean, phase_basis=phase_basis, phase_coeff=phase_coeff,
                f0_coeff=f0_coeff, center_mlp=center_mlp)


def load_meta(path, device):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    meta = {}
    for name, value in saved['parameters'].items():
        if isinstance(value, torch.Tensor):
            meta[name] = value.numpy()
            continue
        if name == 'linear_gate':
            outputs, inputs = value['weight'].shape
            module = nn.Linear(inputs, outputs)
        else:
            hidden, inputs = value['0.weight'].shape
            outputs = value['2.weight'].shape[0]
            module = nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))
        module.load_state_dict(value)
        meta[name] = module.to(device).eval()
    return meta, saved['selected']


def prepare_predictions(x, cm, hybrid, regions, meta, device):
    raw = features(x, cm, hybrid, regions)
    standardized = np.clip((raw - meta['feature_mean']) / meta['feature_scale'], -7, 7)
    design = quadratic(standardized)
    inp = tensor(standardized, device)
    with torch.no_grad():
        linear_w = torch.sigmoid(meta['linear_gate'](inp)).cpu().numpy()
        mlp_w = torch.sigmoid(meta['mlp_gate'](inp)).cpu().numpy()
        amp_extra = meta['amp_mlp'](inp).cpu().numpy()
        center_extra = meta['center_mlp'](inp).cpu().numpy()[:, 0]

    cm_s21 = cm[:, 1, regions.tail]
    hybrid_s21 = hybrid[:, 1, regions.tail]
    cm_a = np.abs(cm_s21)
    delta = (np.abs(hybrid_s21) - cm_a) * regions.tail_taper
    amp_r = design @ meta['amp_coeff']
    amp_ridge = meta['amp_mean'] + amp_r @ meta['amp_basis']
    amp_mlp = meta['amp_mean'] + (amp_r + amp_extra) @ meta['amp_basis']
    p = design @ meta['phase_coeff'] @ meta['phase_basis'] + meta['phase_mean']
    f0 = design @ meta['f0_coeff']
    f0_pod = db(np.abs(hybrid[:, 1, regions.f0])) - db(np.abs(cm[:, 1, regions.f0]))
    return dict(
        amplitude=dict(cm=cm_a, fixed_pod=cm_a + delta,
                       fixed_oof=cm_a + delta * meta['fixed'][regions.tail_side],
                       linear_gate=cm_a + delta * linear_w[:, regions.tail_side],
                       mlp_gate=cm_a + delta * mlp_w[:, regions.tail_side],
                       db_ridge=cm_a * 10.0 ** (np.clip(amp_ridge, -1.5, 1.5) * regions.tail_taper / 20),
                       db_ridge_mlp=cm_a * 10.0 ** (np.clip(amp_mlp, -1.5, 1.5) * regions.tail_taper / 20)),
        phase=dict(cm=np.zeros_like(cm_a),
                   pod=np.angle(hybrid_s21 * cm_s21.conj()) * regions.tail_taper,
                   ridge=np.clip(p, np.deg2rad(-5), np.deg2rad(5)) * regions.tail_taper),
        f0=dict(cm=np.zeros_like(f0), fixed_pod=f0_pod,
                ridge=np.clip(f0, -0.65, 0.65), ridge_mlp=np.clip(f0 + center_extra, -0.65, 0.65)),
        weights=dict(linear_gate=linear_w, mlp_gate=mlp_w),
    )


def metric_arrays(truth, predicted_s21, regions):
    truth_s21 = truth[:, 1]
    error_db = np.abs(db(np.abs(predicted_s21)) - db(np.abs(truth_s21)))
    truth_tail = truth_s21[:, regions.tail]
    phase = np.abs(np.angle(predicted_s21[:, regions.tail] * truth_tail.conj(), deg=True))
    phase[db(np.abs(truth_tail)) < PHASE_FLOOR_DB] = np.nan
    return dict(f0_db=error_db[:, regions.f0], tail_db=tail_percentile(error_db[:, regions.tail]),
                phase_deg=np.nanpercentile(phase, 95, axis=1))


def assemble(ref, layers, cm, hybrid, regions, profiles, amplitude, phase, center):
    curve = cm.astype(np.complex128)
    tail = regions.tail
    if amplitude != 'cm' or phase != 'cm':
        curve[:, :, tail] += (hybrid[:, :, tail].astype(np.complex128) - curve[:, :, tail]) * regions.tail_taper
        angle = np.angle(cm[:, 1, tail].astype(np.complex128)) + profiles['phase'][phase]
        curve[:, 1, tail] = profiles['amplitude'][amplitude] * np.exp(1j * angle)
    curve[:, 1] *= 10.0 ** (profiles['f0'][center][:, None] * regions.center_taper / 20.0)
    projected = layers.project_passivity_np(ref.assemble_sparams(curve[:, 0], curve[:, 1], curve[:, 2]))
    np.testing.assert_array_equal(projected[:, regions.zero_windows, 1, 0], cm[:, 1, regions.zero_windows])
    return projected


def choose_on_audit(ref, layers, x, cm, hybrid, truth, regions, meta, device):
    profiles = prepare_predictions(x, cm, hybrid, regions, meta, device)
    def measure(amp, phase, center):
        s = assemble(ref, layers, cm, hybrid, regions, profiles, amp, phase, center)
        return {k: p95(v) for k, v in metric_arrays(truth, s[..., 1, 0], regions).items()}

    amplitudes = {name: measure(name, 'cm', 'cm') for name in AMP_METHODS}
    best_amp = min(amplitudes, key=lambda k: amplitudes[k]['tail_db'])
    best_gate = min(('linear_gate', 'mlp_gate'), key=lambda k: amplitudes[k]['tail_db'])
    phases = {name: measure(best_amp, name, 'cm') for name in PHASE_METHODS}
    best_phase = min(phases, key=lambda k: phases[k]['phase_deg'])
    centers = {name: measure(best_amp, best_phase, name) for name in F0_METHODS}
    best_center = min(centers, key=lambda k: centers[k]['f0_db'])
    audit = dict(amplitudes=amplitudes, phases=phases, centers=centers)
    return dict(amplitude=best_amp, phase=best_phase, center=best_center, gate=best_gate), audit


def notch_metrics(extract, frequency, truth, predicted):
    matches = missed = spurious = 0
    shift, depth = [], []
    for target, forecast in zip(db(np.abs(truth)), db(np.abs(predicted))):
        actual = extract(frequency, target)
        output = extract(frequency, forecast)
        for side in ('left', 'right'):
            a, b = actual[side], output[side]
            if len(a) and len(b):
                dist = 1000.0 * np.abs(np.asarray([d['freq_ghz'] for d in a])[:, None]
                                       - np.asarray([d['freq_ghz'] for d in b])[None, :])
                penalty = len(a) + 1.0
                cost = np.column_stack((np.where(dist <= 1.0, dist, 2.0 * penalty), np.full((len(a), len(a)), penalty)))
                rows, cols = linear_sum_assignment(cost)
                good = cols < len(b)
                rows, cols = rows[good], cols[good]
                shift.extend(dist[rows, cols])
                depth.extend(abs(a[i]['depth_db'] - b[j]['depth_db']) for i, j in zip(rows, cols))
                count = len(cols)
            else:
                count = 0
            matches += count
            missed += len(a) - count
            spurious += len(b) - count
    return dict(matched=matches, missed=missed, spurious=spurious,
                f1=2 * matches / (2 * matches + missed + spurious),
                freq_p95_mhz=p95(shift) if shift else None, depth_p95_db=p95(depth) if depth else None)


def bootstrap_difference(first, second, seed):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(first), size=(1200, len(first)))
    delta = np.percentile(first[indices], 95, axis=1) - np.percentile(second[indices], 95, axis=1)
    return dict(delta_p95=p95(first) - p95(second), ci95=np.percentile(delta, (2.5, 97.5)).tolist())


def evaluate(ref, layers, inference, f_hz, val_idx, s_true, x, cm, hybrid, regions, meta, chosen, device, output):
    truth = pack_response(s_true)
    profiles = prepare_predictions(x, cm, hybrid, regions, meta, device)
    metrics, arrays = {}, {}
    same_zeros = notch_metrics(inference.extract_transmission_zeros, f_hz, truth[:, 1], cm[:, 1].astype(np.complex128))
    for name in ('full_hybrid', *AMP_METHODS, 'pod_phase', 'ridge_phase', 'fixed_pod_f0', 'ridge_f0', 'ridge_mlp_f0', 'selected_stack', 'selected_best'):
        amp, phase, center = name, 'cm', 'cm'
        if name == 'full_hybrid':
            pred = ref.assemble_sparams(hybrid[:, 0], hybrid[:, 1], hybrid[:, 2])
        else:
            if name in ('pod_phase', 'ridge_phase'):
                amp, phase = chosen['amplitude'], name.split('_')[0]
            elif name in ('fixed_pod_f0', 'ridge_f0', 'ridge_mlp_f0'):
                amp, phase, center = chosen['amplitude'], chosen['phase'], name.removesuffix('_f0')
            elif name in ('selected_stack', 'selected_best'):
                amp = chosen['gate'] if name == 'selected_stack' else chosen['amplitude']
                phase, center = chosen['phase'], chosen['center']
            pred = assemble(ref, layers, cm, hybrid, regions, profiles, amp, phase, center)

        if not np.isfinite(pred).all() or not np.array_equal(pred[..., 1, 0], pred[..., 0, 1]):
            raise ValueError(f'{name}: invalid S-matrix')
        arrays[name] = metric_arrays(truth, pred[..., 1, 0], regions)
        sigma = inference.max_sigma_max_np(pred)
        if sigma > 1.000001:
            raise ValueError(f'{name}: passivity violation, sigma={sigma}')
        metrics[name] = dict(
            **{k: p95(v) for k, v in arrays[name].items()}, **ref.response_metrics(s_true, pred), max_sigma=sigma,
            zeros=notch_metrics(inference.extract_transmission_zeros, f_hz, truth[:, 1], pred[..., 1, 0])
            if name == 'full_hybrid' else same_zeros,
        )
        if name == 'selected_best':
            save_npz(output, S_pred=pred, val_idx=val_idx, f_hz=f_hz)

    return dict(metrics=metrics, gate_weight_percentiles={k: np.percentile(w, (5, 50, 95), axis=0).tolist()
                                                         for k, w in profiles['weights'].items()},
                gate_vs_fixed_oof=bootstrap_difference(arrays['selected_stack']['tail_db'], arrays['fixed_oof']['tail_db'], 2026),
                comparisons_to_fixed={name: {metric: bootstrap_difference(values, arrays['fixed_pod'][metric], 2026)
                                             for metric, values in arrays[name].items()}
                                      for name in ('selected_best', 'selected_stack', 'fixed_oof', 'db_ridge', 'db_ridge_mlp', 'ridge_phase', 'ridge_f0', 'ridge_mlp_f0')})


def published_predictions(repo, x, f_hz, val, ref, layers):
    from src.model_registry import load_model_from_dir

    model_dir = repo / 'models/server_neurocm_pod_tabm_v1'
    model = load_model_from_dir(model_dir, device='cpu')
    with torch.no_grad():
        omega = model._get_omega_tensor(f_hz)
        xx = torch.from_numpy(((x[val] - model.mean) / model.std).astype(np.float32))
        cm_b = []
        for batch in xx.split(50):
            real, imag = model.cm(batch, omega)
            z = torch.complex(real.double(), imag.double()).numpy()
            passive = layers.project_passivity_np(ref.assemble_sparams(z[:, 0], z[:, 1], z[:, 2]))
            cm_b.append(pack_response(passive))
        published_cm = np.concatenate(cm_b)
    with np.load(model_dir / 'val_predictions.npz') as predictions:
        np.testing.assert_array_equal(predictions['val_idx'], val)
        published_hybrid = pack_response(predictions['S_pred'])
    return published_cm, published_hybrid


def replay_published(args, ref, layers, inference, x, f_hz, val, s, regions):
    device = torch.device('cpu')
    meta, chosen = load_meta(args.output / 'meta_weights.pt', device)
    cm, hybrid = published_predictions(args.repo, x, f_hz, val, ref, layers)
    profiles = prepare_predictions(x[val], cm, hybrid, regions, meta, device)
    amplitude = chosen['amplitude']
    phase = chosen['phase']
    forecast = assemble(ref, layers, cm, hybrid, regions, profiles, amplitude, phase, 'cm')
    np.testing.assert_array_equal(forecast[:, ~regions.tail, 1, 0], cm[:, 1, ~regions.tail])
    np.testing.assert_array_equal(forecast[..., 0, 1], forecast[..., 1, 0])
    sigma = inference.max_sigma_max_np(forecast)
    if not np.isfinite(forecast).all() or sigma > 1.000001:
        raise ValueError(f'Invalid replayed forecast, max sigma={sigma}')
    truth = pack_response(s[val])
    diag = dict(amplitude=amplitude, phase=phase, center='cm', max_sigma=sigma,
                **{k: p95(v) for k, v in metric_arrays(truth, forecast[..., 1, 0], regions).items()},
                **ref.response_metrics(s[val], forecast),
                zeros=notch_metrics(inference.extract_transmission_zeros, f_hz, truth[:, 1], forecast[..., 1, 0]))
    full_report = json.loads((args.output / 'evaluation.json').read_text(encoding='utf-8'))
    expected = full_report['published_transfer']['metrics']['ridge_phase']
    for key in ('f0_db', 'tail_db', 'phase_deg', 'r2', 'magnitude_mae'):
        np.testing.assert_allclose(diag[key], expected[key], rtol=2e-6, atol=1e-6, err_msg=key)
    np.testing.assert_equal(diag['zeros'], expected['zeros'])
    save_npz(args.output / 'val_published_tails_only.npz', S_pred=forecast, val_idx=val, f_hz=f_hz)
    (args.output / 'verified_prototype.json').write_text(json.dumps(diag, indent=2, allow_nan=False) + '\n')
    print(json.dumps(diag), flush=True)


def write_training_metadata(repo, output, weights, calibration_seconds=None, expert_optimization_seconds=None):
    from src.hw_utils import save_train_meta

    parent = json.loads((repo / 'models/server_neurocm_pod_tabm_v1/train_meta.json').read_text(encoding='utf-8'))
    params = torch.load(weights, map_location='cpu', weights_only=True)['parameters']
    mlp_params = sum(value.numel() for value in params['amp_mlp'].values())
    recorded_seconds = calibration_seconds if calibration_seconds is not None else expert_optimization_seconds
    time_scope = 'Calibration fit and OOF audit' if calibration_seconds is not None else 'Logged expert optimization stages'
    return save_train_meta(
        output,
        model_id='alexander_neurocm_tailcal_v1',
        display_name='FastNeuroCM + Tail Calibration v1',
        author='alexander',
        model_type='hybrid',
        architecture='Fast Neuro-CM + tail amplitude Ridge/MLP + tail phase Ridge',
        description='Frozen FastNeuroCM/POD base with out-of-fold amplitude and separate phase corrections in the far stopband.',
        fold='fold_0',
        seed=42,
        train_time_sec=recorded_seconds,
        n_params=int(parent['n_params']) + mlp_params,
        extra=dict(
            parent_model_id='server_neurocm_pod_tabm_v1',
            oof_folds=3,
            oof_samples=4000,
            amplitude_pca_rank=48,
            phase_pca_rank=10,
            expert_optimization_seconds=expert_optimization_seconds,
            training_time_scope=time_scope,
            neural_calibration_parameters=mlp_params,
            correction_frequency_hz=[12.68e9, 12.78e9],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--replay-published', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from ml.reference import case01_reference as ref
    from models.server_neurocm_pod_tabm_v1 import layers
    from src import inference

    x, f_hz, s, train, val = load_data(args.repo)
    regions = Regions.from_frequency(f_hz, inference.LEFT_TZ_WINDOW_HZ, inference.RIGHT_TZ_WINDOW_HZ, inference.TARGET_F0_HZ)
    if args.replay_published:
        replay_published(args, ref, layers, inference, x, f_hz, val, s, regions)
        return
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cm = np.empty((len(train), 3, len(f_hz)), dtype=np.complex64)
    hybrid = np.empty_like(cm)
    covered = np.zeros(len(train), dtype=bool)
    positions = {idx: pos for pos, idx in enumerate(train)}
    for path in sorted(args.output.glob('oof_*_predictions.npz')):
        with np.load(path) as cache:
            ids = cache['indices']
            fit_ids = cache['fit_indices']
            pos = np.asarray([positions[idx] for idx in ids])
            np.testing.assert_array_equal(np.sort(np.concatenate((fit_ids, ids))), np.sort(train))
            if np.any(covered[pos]):
                raise ValueError('Duplicate OOF forecasts')
            cm[pos] = cache['cm']
            hybrid[pos] = cache['hybrid']
            covered[pos] = True
    if not covered.all():
        raise ValueError('Missing OOF forecasts')

    print('Fitting and checking calibrators using only OOF forecasts', flush=True)
    started = time.perf_counter()
    oof_truth = pack_response(s[train])
    ordering = np.random.default_rng(2026).permutation(len(train))
    fit, audit = ordering[:3000], ordering[3000:]
    subset_meta = fit_meta(x[train[fit]], cm[fit], hybrid[fit], oof_truth[fit], regions, device, 42)
    chosen, audit_metrics = choose_on_audit(ref, layers, x[train[audit]], cm[audit], hybrid[audit],
                                           oof_truth[audit], regions, subset_meta, device)
    print('Selected by OOF audit:', chosen, flush=True)
    meta = fit_meta(x[train], cm, hybrid, oof_truth, regions, device, 42)
    calibration_seconds = time.perf_counter() - started
    params = {name: {k: v.cpu() for k, v in obj.state_dict().items()} if isinstance(obj, nn.Module)
              else torch.from_numpy(obj) for name, obj in meta.items()}
    torch.save(dict(parameters=params, selected=chosen), args.output / 'meta_weights.pt')
    write_training_metadata(args.repo, args.output, args.output / 'meta_weights.pt', calibration_seconds)
    del cm, hybrid, oof_truth

    with np.load(args.output / 'refit_predictions.npz') as predictions:
        np.testing.assert_array_equal(predictions['indices'], val)
        np.testing.assert_array_equal(predictions['fit_indices'], train)
        refit_cm, refit_hyb = predictions['cm'], predictions['hybrid']
    print('Evaluating refitted experts on fold_0 val', flush=True)
    refit = evaluate(ref, layers, inference, f_hz, val, s[val], x[val], refit_cm, refit_hyb,
                     regions, meta, chosen, device, args.output / 'val_refit_selected.npz')

    published_cm, published_hybrid = published_predictions(args.repo, x, f_hz, val, ref, layers)
    print('Checking transfer to the published weights on fold_0 val', flush=True)
    published = evaluate(ref, layers, inference, f_hz, val, s[val], x[val], published_cm, published_hybrid,
                         regions, meta, chosen, device, args.output / 'val_published_selected.npz')
    report = dict(split='fold_0', oof_samples=len(train), audit_samples=len(audit), val_samples=len(val),
                  selected=chosen, audit=audit_metrics, fixed_oof=meta['fixed'].tolist(),
                  refit=refit, published_transfer=published, cuda_device=torch.cuda.get_device_name() if device.type == 'cuda' else None)
    (args.output / 'evaluation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Saved evaluation.json', flush=True)


if __name__ == '__main__':
    main()
