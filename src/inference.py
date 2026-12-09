"""Step 4b: Unified inference module (PyTorch GPU/CPU + pure-NumPy fallback without torch)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import find_peaks

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.reference import case01_reference as ref  # noqa: E402

TARGET_F0_HZ = 12.73e9
LEFT_TZ_WINDOW_HZ = (12.68e9, 12.715e9)
RIGHT_TZ_WINDOW_HZ = (12.745e9, 12.78e9)
PASSBAND_WINDOW_HZ = (12.712e9, 12.748e9)


def max_sigma_max_np(s: np.ndarray) -> float:
    """Compute maximum singular value across all samples and frequencies in NumPy."""
    s11 = s[..., 0, 0]
    s21 = s[..., 1, 0]
    s22 = s[..., 1, 1]
    frob2 = np.abs(s11) ** 2 + 2.0 * np.abs(s21) ** 2 + np.abs(s22) ** 2
    det = s11 * s22 - s21 * s21
    disc = np.maximum(frob2 * frob2 - 4.0 * (np.abs(det) ** 2), 0.0)
    smax = np.sqrt(0.5 * (frob2 + np.sqrt(disc)))
    return float(np.max(smax))


def phase_deg_with_breaks(z: np.ndarray, *, decimals: int | None = None) -> list[float | None]:
    """Convert complex 1D array to phase in degrees, breaking ±180° wraps with None."""
    deg = np.angle(z, deg=True)
    if len(deg) == 0:
        return []
    jumps = np.flatnonzero(np.abs(np.diff(deg)) > 180.0) + 1
    if decimals is not None:
        deg = np.round(deg, decimals)
    out: list[float | None] = deg.tolist()
    for idx in jumps:
        out[int(idx)] = None
    return out


def to_db_clipped(z: np.ndarray, floor: float = 1e-7) -> np.ndarray:
    """Compute 20*log10(clip(|z|, floor, None))."""
    return 20.0 * np.log10(np.clip(np.abs(z), floor, None))


def extract_transmission_zeros(
    f_hz: np.ndarray, s21_db: np.ndarray, prominence: float = 3.0
) -> dict[str, list[dict[str, float]]]:
    """Detect local minima (transmission zeros) on left and right skirts of |S21| dB."""
    results: dict[str, list[dict[str, float]]] = {"left": [], "right": []}
    for side, (f_lo, f_hi) in (("left", LEFT_TZ_WINDOW_HZ), ("right", RIGHT_TZ_WINDOW_HZ)):
        mask = (f_hz >= f_lo) & (f_hz <= f_hi)
        idxs = np.where(mask)[0]
        if len(idxs) < 3:
            continue
        sub_db = s21_db[idxs]
        peaks, _ = find_peaks(-sub_db, prominence=prominence)
        for p in peaks:
            g_idx = int(idxs[p])
            results[side].append(
                {
                    "freq_ghz": float(f_hz[g_idx] / 1e9),
                    "depth_db": float(s21_db[g_idx]),
                    "index": g_idx,
                }
            )
    return results


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _layernorm_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _numpy_forward(
    w: dict[str, np.ndarray],
    x_scaled: np.ndarray,
    arch: str,
    n_blocks: int,
) -> np.ndarray:
    """Pure-NumPy forward pass matching PLRResNetMLP and TabMMini in float32."""
    x = x_scaled.astype(np.float32, copy=False)
    # PeriodicEmbeddings
    phase = (2.0 * math.pi) * x[:, :, None] * w["emb.freqs"][None, :, :]
    sincos = np.concatenate([np.sin(phase), np.cos(phase)], axis=-1)  # (B, F, d_emb)
    emb = np.einsum("bfi,fio->bfo", sincos, w["emb.linear_w"]) + w["emb.linear_b"][None, :, :]
    emb = _silu_np(emb)
    e = np.concatenate([x[:, :, None], emb], axis=-1).reshape(x.shape[0], -1)  # (B, F*(d_emb+1))

    if arch == "TabMMini":
        h = e[:, None, :] * w["r_in"][None, :, :]  # (B, k, emb_dim)
    elif arch == "PLRResNetMLP":
        h = e
    else:
        raise ValueError(f"Unsupported architecture for NumPy inference: {arch}")

    h = h @ w["in_proj.weight"].T + w["in_proj.bias"]
    for i in range(n_blocks):
        res = _layernorm_np(h, w[f"blocks.{i}.norm.weight"], w[f"blocks.{i}.norm.bias"])
        res = res @ w[f"blocks.{i}.fc1.weight"].T + w[f"blocks.{i}.fc1.bias"]
        res = _silu_np(res)
        res = res @ w[f"blocks.{i}.fc2.weight"].T + w[f"blocks.{i}.fc2.bias"]
        h = h + res

    h = _layernorm_np(h, w["out_norm.weight"], w["out_norm.bias"])
    h = _silu_np(h)

    if arch == "TabMMini":
        raw = np.einsum("bkh,kho->bko", h, w["head_w"]) + w["head_b"][None, :, :]
        c_heads = raw * w["c_scale"]
        return c_heads.mean(axis=1)
    return (h @ w["out_proj.weight"].T + w["out_proj.bias"]) * w["c_scale"]


def export_numpy_weights(artifacts_dir: Path | str = PROJECT_ROOT / "artifacts" / "fold0") -> Path:
    """Export best PyTorch checkpoint to pure-NumPy .npz and update best_model_manifest.json."""
    if torch is None:
        raise RuntimeError("PyTorch is required to export .pt checkpoint to NumPy .npz")
    fold0_dir = Path(artifacts_dir)
    if not fold0_dir.is_absolute():
        fold0_dir = PROJECT_ROOT / fold0_dir
    manifest_path = fold0_dir / "best_model_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    ckpt_path = PROJECT_ROOT / manifest["checkpoint_path"]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    arrays = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in ckpt["state_dict"].items()}
    arrays["__arch__"] = np.asarray(str(ckpt["arch"]))
    arrays["__n_blocks__"] = np.asarray(int(ckpt.get("n_blocks", 4)), dtype=np.int64)
    arrays["__r_c__"] = np.asarray(int(ckpt["r_c"]), dtype=np.int64)

    np_path = ckpt_path.with_name("weights_np.npz")
    np.savez(np_path, **arrays)

    rel_np = str(np_path.resolve().relative_to(PROJECT_ROOT))
    manifest["numpy_weights_path"] = rel_np
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported NumPy weights -> {rel_np} ({np_path.stat().st_size / 1024**2:.2f} MB)")
    return np_path


def _build_model_from_ckpt(ckpt: dict):
    from src.models import PLRResNetMLP, TabMMini

    arch = ckpt["arch"]
    common = dict(
        n_features=int(ckpt.get("n_features", 17)),
        d_emb=int(ckpt.get("d_emb", 16)),
        hidden_dim=int(ckpt.get("hidden_dim", 512)),
        n_blocks=int(ckpt.get("n_blocks", 4)),
        out_dim=2 * int(ckpt["r_c"]),
        sigma=float(ckpt.get("sigma", 0.05)),
    )
    if arch == "PLRResNetMLP":
        return PLRResNetMLP(**common)
    if arch == "TabMMini":
        return TabMMini(**common, k=int(ckpt.get("k", 32)))
    raise ValueError(f"Unsupported architecture in checkpoint: {arch}")


class FilterSurrogatePredictor:
    """Loads best Day-1 model, scaler, and SVD basis once and predicts S-parameters."""

    def __init__(
        self,
        artifacts_dir: Path | str = PROJECT_ROOT / "artifacts" / "fold0",
        device: str = "auto",
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        if not self.artifacts_dir.is_absolute():
            self.artifacts_dir = PROJECT_ROOT / self.artifacts_dir

        manifest_path = self.artifacts_dir / "best_model_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        scaler_path = PROJECT_ROOT / self.manifest["scaler_path"]
        svd_path = PROJECT_ROOT / self.manifest["svd_path"]

        with np.load(scaler_path) as sc:
            self.scaler_mean = sc["mean"].astype(np.float64)
            self.scaler_std = sc["std"].astype(np.float64)

        with np.load(svd_path) as svd:
            self.mu = svd["mu"].astype(np.complex128)
            self.Vh = svd["Vh"].astype(np.complex128)
            self.r_c = int(svd["r_c"])

        self.f_hz = ref.reference_grid()
        self.f_ghz = self.f_hz / 1e9
        self.f0_idx = int(np.argmin(np.abs(self.f_hz - TARGET_F0_HZ)))

        np_weights_rel = self.manifest.get("numpy_weights_path")
        np_weights_path = (PROJECT_ROOT / np_weights_rel) if np_weights_rel else (
            (PROJECT_ROOT / self.manifest["checkpoint_path"]).with_name("weights_np.npz")
        )

        use_numpy = False
        if device == "numpy" or torch is None:
            use_numpy = True
        elif device == "auto":
            if not torch.cuda.is_available() and np_weights_path.exists():
                use_numpy = True

        self._use_numpy = use_numpy
        self._np_weights: dict[str, np.ndarray] | None = None
        self._n_blocks = 4
        self.model = None

        if use_numpy:
            if not np_weights_path.exists():
                raise FileNotFoundError(f"NumPy weights not found: {np_weights_path}")
            with np.load(np_weights_path) as nw:
                self.arch = str(nw["__arch__"].item())
                self._n_blocks = int(nw["__n_blocks__"].item())
                self._np_weights = {
                    k: nw[k].astype(np.float32) for k in nw.files if not k.startswith("__")
                }
            self.device = "numpy"
        else:
            assert torch is not None
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            if device == "auto":
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(device)

            from src.losses import decode_coeffs_to_s3

            self._decode_torch = decode_coeffs_to_s3
            self.mu_re_t = torch.from_numpy(self.mu.real.astype(np.float32)).to(self.device)
            self.mu_im_t = torch.from_numpy(self.mu.imag.astype(np.float32)).to(self.device)
            self.v_re_t = torch.from_numpy(self.Vh.real.astype(np.float32)).to(self.device)
            self.v_im_t = torch.from_numpy(self.Vh.imag.astype(np.float32)).to(self.device)

            ckpt_path = PROJECT_ROOT / self.manifest["checkpoint_path"]
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.arch = ckpt["arch"]
            self.model = _build_model_from_ckpt(ckpt)
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.to(self.device)
            self.model.eval()

    def predict(self, x: np.ndarray | list[float], *, check_bounds: bool = True) -> np.ndarray:
        """Predict complex S-parameters of shape (B, 2001, 2, 2) for (17,) or (B, 17) input."""
        x_val = ref.validate_geometry(x, check_bounds=check_bounds)
        if x_val.ndim == 1:
            x_val = x_val.reshape(1, 17)

        x_scaled = ((x_val - self.scaler_mean) / self.scaler_std).astype(np.float32)

        if self._use_numpy:
            assert self._np_weights is not None
            c_pred = _numpy_forward(self._np_weights, x_scaled, self.arch, self._n_blocks)
            c_complex = (
                c_pred[:, : self.r_c].astype(np.float64)
                + 1j * c_pred[:, self.r_c :].astype(np.float64)
            )
            y = self.mu[None, :] + c_complex @ self.Vh
            n_freq = ref.N_FREQUENCIES
            s11 = y[:, :n_freq]
            s21 = y[:, n_freq : 2 * n_freq]
            s22 = y[:, 2 * n_freq :]
            s_pred = ref.assemble_sparams(s11, s21, s22)
        else:
            assert torch is not None and self.model is not None
            with torch.no_grad():
                xt = torch.from_numpy(x_scaled).to(self.device)
                c_pred = self.model(xt)
                if c_pred.ndim == 3:
                    c_pred = c_pred.mean(dim=1)
                s_re, s_im = self._decode_torch(
                    c_pred, self.mu_re_t, self.mu_im_t, self.v_re_t, self.v_im_t
                )
                s_re_np = s_re.cpu().numpy().astype(np.float64)
                s_im_np = s_im.cpu().numpy().astype(np.float64)

            s11 = s_re_np[:, 0, :] + 1j * s_im_np[:, 0, :]
            s21 = s_re_np[:, 1, :] + 1j * s_im_np[:, 1, :]
            s22 = s_re_np[:, 2, :] + 1j * s_im_np[:, 2, :]
            s_pred = ref.assemble_sparams(s11, s21, s22)

        assert np.isfinite(s_pred).all(), "Predicted S-parameters contain NaN or Inf"
        return s_pred

    def predict_detailed(
        self, x: np.ndarray | list[float], *, check_bounds: bool = True
    ) -> dict:
        """Predict single geometry and return dB curves, unwrapped-safe phases, passivity, and TZs."""
        t0 = time.perf_counter()
        s = self.predict(x, check_bounds=check_bounds)
        if not self._use_numpy and torch is not None and isinstance(self.device, torch.device) and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        s0 = s[0]
        s11 = s0[:, 0, 0]
        s21 = s0[:, 1, 0]
        s22 = s0[:, 1, 1]

        s11_db = to_db_clipped(s11)
        s21_db = to_db_clipped(s21)
        s22_db = to_db_clipped(s22)

        tz = extract_transmission_zeros(self.f_hz, s21_db)
        max_smax = max_sigma_max_np(s)

        return {
            "f_ghz": self.f_ghz.tolist(),
            "s11_db": s11_db.tolist(),
            "s21_db": s21_db.tolist(),
            "s22_db": s22_db.tolist(),
            "s11_phase_deg": phase_deg_with_breaks(s11),
            "s21_phase_deg": phase_deg_with_breaks(s21),
            "s22_phase_deg": phase_deg_with_breaks(s22),
            "s11_mag": np.abs(s11).tolist(),
            "s21_mag": np.abs(s21).tolist(),
            "s22_mag": np.abs(s22).tolist(),
            "inference_ms": round(elapsed_ms, 3),
            "max_sigma_max": round(max_smax, 6),
            "is_passive": bool(max_smax <= 1.005),
            "s21_f0_db": round(float(s21_db[self.f0_idx]), 4),
            "f0_ghz": round(float(self.f_ghz[self.f0_idx]), 6),
            "transmission_zeros": tz,
            "model_name": self.manifest["best_model"],
            "model_arch": self.arch,
        }


def _bench_device(
    device_name: str,
    x_one: np.ndarray,
    x_batch: np.ndarray,
) -> dict:
    t_load0 = time.perf_counter()
    pred = FilterSurrogatePredictor(device=device_name)
    if not pred._use_numpy and torch is not None and pred.device.type == "cuda":
        torch.cuda.synchronize(pred.device)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    for _ in range(50):
        pred.predict(x_one)
    if not pred._use_numpy and torch is not None and pred.device.type == "cuda":
        torch.cuda.synchronize(pred.device)

    n1 = 200
    t0 = time.perf_counter()
    for _ in range(n1):
        pred.predict(x_one)
    if not pred._use_numpy and torch is not None and pred.device.type == "cuda":
        torch.cuda.synchronize(pred.device)
    b1_ms = ((time.perf_counter() - t0) / n1) * 1000.0

    for _ in range(3):
        pred.predict(x_batch)
    if not pred._use_numpy and torch is not None and pred.device.type == "cuda":
        torch.cuda.synchronize(pred.device)

    n1000 = 15
    t0 = time.perf_counter()
    for _ in range(n1000):
        pred.predict(x_batch)
    if not pred._use_numpy and torch is not None and pred.device.type == "cuda":
        torch.cuda.synchronize(pred.device)
    b1000_ms = ((time.perf_counter() - t0) / n1000) * 1000.0

    return {
        "device": device_name,
        "load_ms": round(load_ms, 2),
        "batch1_ms": round(b1_ms, 4),
        "batch1000_ms": round(b1000_ms, 3),
        "speedup_vs_5min_em_batch1": round((300.0 * 1000.0) / b1_ms, 1),
    }


def run_benchmark_and_save_summary() -> dict:
    """Benchmark GPU/CPU/NumPy inference, verify val parity, and write metrics_summary.json."""
    artifacts_dir = PROJECT_ROOT / "artifacts"
    fold0_dir = artifacts_dir / "fold0"

    splits = json.loads((artifacts_dir / "splits.json").read_text(encoding="utf-8"))
    val_idx = np.asarray(splits["folds"]["fold_0"]["val"], dtype=np.int64)
    with np.load(artifacts_dir / "dataset.npz") as ds:
        X_val = ds["X"][val_idx]
        S_val = ds["S"][val_idx]

    predictor = FilterSurrogatePredictor(device="cuda" if (torch is not None and torch.cuda.is_available()) else "numpy")
    s_pred = predictor.predict(X_val)
    assert np.isfinite(s_pred).all()
    metrics = ref.response_metrics(S_val, s_pred)

    best_dir = fold0_dir / predictor.manifest["best_model"]
    with np.load(best_dir / "val_predictions.npz") as vp:
        saved_pred = vp["S_pred"]
    parity_diff = float(np.max(np.abs(s_pred - saved_pred)))
    assert parity_diff < 1e-5, f"Inference parity diff too large: {parity_diff}"

    timings = {}
    if torch is not None:
        timings["cpu"] = _bench_device("cpu", X_val[0], X_val)
        if torch.cuda.is_available():
            timings["cuda"] = _bench_device("cuda", X_val[0], X_val)
    if (fold0_dir / predictor.manifest["best_model"] / "weights_np.npz").exists():
        timings["numpy"] = _bench_device("numpy", X_val[0], X_val)

    prep_meta = json.loads((artifacts_dir / "prepare_metadata.json").read_text(encoding="utf-8"))
    svd_audit = json.loads((fold0_dir / "svd_audit.json").read_text(encoding="utf-8"))
    models = {}
    for name in ("baseline_mse", "baseline_composite", "tabm"):
        p = fold0_dir / name / "summary.json"
        if p.exists():
            models[name] = json.loads(p.read_text(encoding="utf-8"))

    summary = {
        "prepare": prep_meta,
        "svd_audit": svd_audit,
        "models": models,
        "best_model": predictor.manifest,
        "inference_parity_max_diff": parity_diff,
        "verified_val_r2": float(metrics["r2"]),
        "verified_val_magnitude_mae": float(metrics["magnitude_mae"]),
        "timings": timings,
    }
    (fold0_dir / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Verified val R2={metrics['r2']:.6f} | MagMAE={metrics['magnitude_mae']:.5f} | parity={parity_diff:.2e}")
    for dev, t in timings.items():
        print(
            f"  [{dev}] load={t['load_ms']} ms | batch=1: {t['batch1_ms']} ms "
            f"({t['speedup_vs_5min_em_batch1']}x vs 5m EM) | batch=1000: {t['batch1000_ms']} ms"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true", help="Run inference benchmark")
    parser.add_argument("--export-numpy", action="store_true", help="Export best checkpoint to NumPy .npz")
    args = parser.parse_args()
    if args.export_numpy:
        export_numpy_weights()
    elif args.benchmark:
        run_benchmark_and_save_summary()
    else:
        pred = FilterSurrogatePredictor()
        s = pred.predict(ref.BASE_VALUES_MM)
        print(f"Model={pred.manifest['best_model']} | device={pred.device} | Base S shape={s.shape} | finite={np.isfinite(s).all()}")


if __name__ == "__main__":
    main()
