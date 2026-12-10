"""Упаковка результатов предсказаний и пакетов моделей по требованиям Кейса 01 (§3–§5)."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import tempfile
import zipfile

import numpy as np

from src.fold_manager import FoldManager
from src.inference import max_sigma_max_np
from src.project_registry import FilterProject


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_slug(text: str) -> str:
    out = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in text.strip())
    return out.strip("._-") or "export"


def _collect_environment_versions() -> dict[str, object]:
    packages = (
        "numpy",
        "scipy",
        "torch",
        "scikit-rf",
        "scikit-learn",
        "fastapi",
        "pydantic",
    )
    pkg_versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = None

    cuda_version: str | None = None
    gpu_name: str | None = None
    try:
        import torch

        cuda_version = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "packages": pkg_versions,
    }


def _read_json_if_exists(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _build_standalone_predict_script(model_id: str) -> str:
    return f'''#!/usr/bin/env python3
"""Standalone Case 01 inference script for model '{model_id}'.

Examples:
    python predict_submission.py --inputs path/to/inputs.npz --out predictions.npz
    python predict_submission.py --geometry path/to/geometry.csv --freq path/to/frequency_hz.csv --out predictions.npz
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.reference import case01_reference as ref  # noqa: E402
from src.inference import max_sigma_max_np  # noqa: E402

MODEL_ID = {model_id!r}
MODEL_DIR = ROOT / "models" / MODEL_ID


def _load_model(device: str):
    pkg_name = f"_exported_model_{{MODEL_ID}}"
    init_path = MODEL_DIR / "__init__.py"
    if pkg_name not in sys.modules:
        spec_pkg = importlib.util.spec_from_file_location(
            pkg_name,
            str(init_path) if init_path.is_file() else str(MODEL_DIR / "model.py"),
            submodule_search_locations=[str(MODEL_DIR)],
        )
        assert spec_pkg is not None
        pkg_mod = importlib.util.module_from_spec(spec_pkg)
        pkg_mod.__path__ = [str(MODEL_DIR)]
        sys.modules[pkg_name] = pkg_mod
        if init_path.is_file() and spec_pkg.loader is not None:
            spec_pkg.loader.exec_module(pkg_mod)

    mod_name = f"{{pkg_name}}.model"
    spec = importlib.util.spec_from_file_location(mod_name, str(MODEL_DIR / "model.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)

    model = mod.Model()
    model.load(MODEL_DIR, device=device)
    model.is_loaded = True
    return model


def _load_inputs(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if args.inputs:
        with np.load(args.inputs, allow_pickle=False) as ds:
            x_key = "X_mm" if "X_mm" in ds else "X"
            X = np.asarray(ds[x_key], dtype=np.float64)
            if "parameter_names" in ds:
                names = [str(n) for n in ds["parameter_names"]]
                if tuple(names) != ref.PARAMETER_NAMES:
                    idx = [names.index(p) for p in ref.PARAMETER_NAMES]
                    X = X[:, idx]
            f_hz = np.asarray(ds["f_hz"], dtype=np.float64) if "f_hz" in ds else ref.reference_grid()
            if "sample_id" in ds:
                sample_ids = [str(s) for s in ds["sample_id"]]
            elif "filenames" in ds:
                sample_ids = [str(s) for s in ds["filenames"]]
            else:
                sample_ids = [f"case01_{{i:06d}}" for i in range(len(X))]
            return X, f_hz, sample_ids

    if not args.geometry:
        raise SystemExit("Specify --inputs <inputs.npz> or --geometry <geometry.csv>.")

    with Path(args.geometry).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None
        rows = []
        sample_ids = []
        for idx, row in enumerate(reader):
            sid = (row.get("sample_id") or f"case01_{{idx:06d}}").strip()
            sample_ids.append(sid)
            rows.append([float(row[name]) for name in ref.PARAMETER_NAMES])
    X = np.asarray(rows, dtype=np.float64)

    if args.freq:
        vals = []
        with Path(args.freq).open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                try:
                    vals.append(float(row[0]))
                except ValueError:
                    continue
        f_hz = np.asarray(vals, dtype=np.float64)
    else:
        f_hz = ref.reference_grid()
    return X, f_hz, sample_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Run Case 01 inference with {{MODEL_ID}}.")
    parser.add_argument("--inputs", type=str, default=None, help="Path to inputs.npz")
    parser.add_argument("--geometry", type=str, default=None, help="Path to geometry.csv")
    parser.add_argument("--freq", type=str, default=None, help="Optional path to frequency_hz.csv")
    parser.add_argument("--out", type=str, default="predictions.npz", help="Output .npz path")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--check-bounds", action="store_true")
    args = parser.parse_args()

    t_load0 = time.perf_counter()
    model = _load_model(args.device)
    load_sec = time.perf_counter() - t_load0

    X, f_hz, sample_ids = _load_inputs(args)
    n = len(X)
    bs = max(1, int(args.batch_size))

    t0 = time.perf_counter()
    chunks = []
    for start in range(0, n, bs):
        batch = X[start : start + bs]
        s_batch = model.predict(batch, f_hz, check_bounds=args.check_bounds)
        s_batch[:, :, 0, 1] = s_batch[:, :, 1, 0]  # S12 = S21 (§4.1)
        chunks.append(np.asarray(s_batch, dtype=np.complex128))
    S_pred = np.concatenate(chunks, axis=0)
    elapsed_sec = time.perf_counter() - t0

    nan_inf = int(np.size(S_pred) - np.isfinite(S_pred).sum())
    if nan_inf > 0:
        raise RuntimeError(f"Detected {{nan_inf}} NaN/Inf values in predictions!")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        sample_id=np.asarray(sample_ids),
        f_hz=f_hz.astype(np.float64),
        S_pred=S_pred.astype(np.complex128),
    )

    report = {{
        "model_id": MODEL_ID,
        "device": model.device,
        "n_total": n,
        "n_succeeded": n,
        "n_failed": 0,
        "nan_inf_count": nan_inf,
        "shape": list(S_pred.shape),
        "dtype": str(S_pred.dtype),
        "reciprocity_enforced": True,
        "load_time_sec": round(load_sec, 4),
        "predict_total_sec": round(elapsed_sec, 4),
        "predict_per_sample_ms": round(elapsed_sec * 1000.0 / max(1, n), 4),
        "max_sigma_max": round(max_sigma_max_np(S_pred), 6),
    }}
    report_path = out_path.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
'''


def build_fold_results_zip(
    project: FilterProject,
    fm: FoldManager,
    fold_id: str,
    model_id: str,
    *,
    artifacts_dir: Path,
) -> tuple[Path, str]:
    """Собрать ZIP-архив прогнозов модели по фолду в формате сдачи Кейса 01 (§3–§4)."""
    fold_meta = fm.get_fold_meta(project, fold_id)
    ds = fm.get_fold_dataset(project, fold_id)
    if ds is None:
        raise FileNotFoundError(f"Датасет для фолда '{fold_id}' отсутствует.")

    diag = fm.get_diagnostics(project, fold_id, model_id)
    s_pred_raw = fm.get_predictions(project, fold_id, model_id)
    if diag is None or s_pred_raw is None:
        raise FileNotFoundError(f"Модель '{model_id}' ещё не оценена на фолде '{fold_id}'.")

    entry = project.registry.get_entry(model_id)
    prep_meta = _read_json_if_exists(artifacts_dir / "prepare_metadata.json")

    f_hz = np.asarray(ds["f_hz"], dtype=np.float64)
    raw_names = [str(x) for x in ds["filenames"]]
    sample_ids = [Path(name).name for name in raw_names]
    s_pred = np.asarray(s_pred_raw, dtype=np.complex64).copy()
    if s_pred.ndim != 4 or s_pred.shape[0] != len(sample_ids) or s_pred.shape[1] != len(f_hz) or s_pred.shape[2:] != (2, 2):
        raise ValueError(
            f"Некорректная форма прогноза S_pred={s_pred.shape}, ожидалось ({len(sample_ids)}, {len(f_hz)}, 2, 2)."
        )
    # Явная взаимность S12 = S21 по §4.1 приложения
    s_pred[:, :, 0, 1] = s_pred[:, :, 1, 0]

    n_total = len(sample_ids)
    failed_samples: list[dict[str, object]] = []
    mapping_buf = io.StringIO()
    writer = csv.writer(mapping_buf, lineterminator="\n")
    writer.writerow(["index", "sample_id", "status", "nan_inf_count", "max_sigma_max"])
    total_nan_inf = 0
    for i, sid in enumerate(sample_ids):
        arr_i = s_pred[i]
        bad_i = int(arr_i.size - np.isfinite(arr_i).sum())
        total_nan_inf += bad_i
        if bad_i > 0:
            failed_samples.append({"index": i, "sample_id": sid, "reason": f"NaN/Inf values: {bad_i}"})
            writer.writerow([i, sid, "failed", bad_i, ""])
        else:
            smax_i = max_sigma_max_np(arr_i)
            writer.writerow([i, sid, "ok", 0, f"{smax_i:.6f}"])

    n_failed = len(failed_samples)
    n_succeeded = n_total - n_failed
    has_gt = bool(diag.get("has_ground_truth", fold_meta.get("has_ground_truth", True)))
    phys = diag.get("physics_checks", {}) if isinstance(diag, dict) else {}
    bench = diag.get("inference_benchmarks") or entry.get("inference_benchmarks") or {}

    report = {
        "case": 1 if project.filter_id == "case01_u12_ku" else project.filter_id,
        "filter_id": project.filter_id,
        "filter_name": project.name,
        "fold_id": fold_id,
        "fold_name": fold_meta["name"],
        "has_ground_truth": has_gt,
        "model_id": model_id,
        "model_display_name": entry.get("display_name", model_id),
        "author": entry.get("author"),
        "architecture": entry.get("architecture"),
        "generated_at": _now_iso(),
        "predictions_file": "predictions.npz",
        "format": {
            "container": "NumPy .npz (uncompressed)",
            "keys": {
                "sample_id": f"shape ({n_total},) Unicode string — соответствие входным sample_id",
                "f_hz": f"shape ({len(f_hz)},) float64 — частотная сетка в Гц",
                "S_pred": f"shape ({n_total}, {len(f_hz)}, 2, 2) {s_pred.dtype} — комплексные S-параметры в исходном линейном масштабе",
            },
            "frequency_unit": "Hz",
            "frequency_points": int(len(f_hz)),
            "frequency_start_hz": float(f_hz[0]) if len(f_hz) else project.f_min_hz,
            "frequency_end_hz": float(f_hz[-1]) if len(f_hz) else project.f_max_hz,
            "reference_impedance_ohm": 50,
            "channel_indexing": {
                "S[:, :, 0, 0]": "S11",
                "S[:, :, 1, 0]": "S21",
                "S[:, :, 0, 1]": "S12 (= S21, reciprocity enforced per §4.1)",
                "S[:, :, 1, 1]": "S22",
            },
            "scale": "linear complex (inverse-transformed, no normalization)",
        },
        "audit": {
            "n_total": n_total,
            "n_succeeded": n_succeeded,
            "n_failed": n_failed,
            "nan_inf_count": total_nan_inf,
            "failed_samples": failed_samples,
            "max_sigma_max_pred": phys.get("max_sigma_max_pred"),
            "passivity_rate": phys.get("passivity_rate"),
            "n_over_1_005": phys.get("n_over_1_005"),
        },
        "metrics_if_labeled": (
            {
                "val_r2": diag.get("val_r2"),
                "val_magnitude_mae": diag.get("val_magnitude_mae"),
                "sse_median": phys.get("sse_median"),
                "sse_p95": phys.get("sse_p95"),
                "sse_max": phys.get("sse_max"),
                "passband_edge_median_mhz": phys.get("passband_edge_median_mhz"),
                "tz_median_mismatch_mhz": phys.get("tz_median_mismatch_mhz"),
            }
            if has_gt
            else None
        ),
        "timing": {
            "data_prep_sec": prep_meta.get("prep_time_sec") if prep_meta else None,
            "train_time_sec": entry.get("train_time_sec"),
            "inference_benchmarks": bench,
            "timing_notes": "Время подготовки данных, обучения и прогноза одного варианта (batch=1, 10 прогонов с синхронизацией, модель уже загружена в память) приведено раздельно по §4.3.",
        },
        "hardware": entry.get("hardware") or {},
        "environment": _collect_environment_versions(),
    }

    bench_lines = []
    for b_key, b_val in bench.items():
        if isinstance(b_val, dict) and "batch1_ms" in b_val:
            bench_lines.append(
                f"- `{b_key}` ({b_val.get('device', 'cpu')}): **{float(b_val['batch1_ms']):.3f} мс** / 1 вариант (полная сетка {len(f_hz)} точек, модель предварительно загружена)"
            )
    bench_md = "\n".join(bench_lines) if bench_lines else "- см. `predictions_report.json`"

    readme_md = f"""# Результаты прогнозирования — {project.name}

- **Модель**: `{model_id}` ({entry.get("display_name", model_id)})
- **Автор**: `{entry.get("author", "unknown")}`
- **Архитектура**: {entry.get("architecture", "—")}
- **Фолд / выборка**: `{fold_id}` ({fold_meta["name"]})
- **Дата генерации (UTC)**: `{report["generated_at"]}`

## 1. Состав комплекта

- `predictions.npz` — комплексные S-параметры всех `{n_total}` вариантов и соответствующие `sample_id`.
- `sample_id_mapping.csv` — построчное соответствие `index ↔ sample_id`, статус и `max σ_max`.
- `predictions_report.json` — полный машиночитаемый отчёт (формат, аудит сбоев, тайминги, оборудование).
- `checksums.sha256` — контрольные суммы SHA-256 всех файлов комплекта.

## 2. Формат `predictions.npz` и чтение в Python

- `sample_id`: форма `({n_total},)` — строковые идентификаторы вариантов в порядке входных данных.
- `f_hz`: форма `({len(f_hz)},)`, `float64` — частотная сетка в **Гц** (`{report["format"]["frequency_start_hz"]:.0f}`..`{report["format"]["frequency_end_hz"]:.0f}` Гц).
- `S_pred`: форма `({n_total}, {len(f_hz)}, 2, 2)`, `{s_pred.dtype}` — комплексные S-параметры в **исходном линейном масштабе** (после обратного преобразования нормировки).
- Индексация каналов: `S[:, :, 0, 0] = S11`, `S[:, :, 1, 0] = S21`, `S[:, :, 0, 1] = S12`, `S[:, :, 1, 1] = S22`. Взаимность `S12 = S21` гарантирована (§4.1).

```python
import numpy as np
from ml.reference import case01_reference as ref

with np.load("predictions.npz", allow_pickle=False) as data:
    sample_id = data["sample_id"]      # ({n_total},)
    f_hz = data["f_hz"]                # ({len(f_hz)},) Hz
    S_pred = data["S_pred"].astype(np.complex128)  # ({n_total}, {len(f_hz)}, 2, 2)

# Проверка совместимости с официальным скриптом организатора:
# scores = ref.response_metrics(S_true, S_pred)
```

## 3. Сведения о сбоях и аудите (§4.3)

- Успешных прогнозов: **{n_succeeded} / {n_total}**
- Сбоев / пропусков: **{n_failed}**
- Значений NaN/Inf: **{total_nan_inf}**
- Максимальное сингулярное число `max σ_max`: `{phys.get("max_sigma_max_pred")}`

## 4. Раздельное время работы (§4.3)

- Подготовка данных: `{report["timing"]["data_prep_sec"]}` с
- Обучение модели: `{report["timing"]["train_time_sec"]}` с
- Инференс одного варианта (batch=1):
{bench_md}
"""

    npz_buf = io.BytesIO()
    np.savez(
        npz_buf,
        sample_id=np.asarray(sample_ids),
        f_hz=f_hz,
        S_pred=s_pred,
    )
    npz_bytes = npz_buf.getvalue()
    report_bytes = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    mapping_bytes = mapping_buf.getvalue().encode("utf-8")
    readme_bytes = readme_md.encode("utf-8")

    entries: list[tuple[str, bytes, int]] = [
        ("predictions.npz", npz_bytes, zipfile.ZIP_STORED),
        ("sample_id_mapping.csv", mapping_bytes, zipfile.ZIP_DEFLATED),
        ("predictions_report.json", report_bytes, zipfile.ZIP_DEFLATED),
        ("README_RESULTS.md", readme_bytes, zipfile.ZIP_DEFLATED),
    ]
    checksum_lines = [f"{_sha256_bytes(data)}  {arcname}" for arcname, data, _ in entries]
    checksums_bytes = ("\n".join(checksum_lines) + "\n").encode("utf-8")

    tmp = tempfile.NamedTemporaryFile(prefix="case01_results_", suffix=".zip", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()

    with zipfile.ZipFile(tmp_path, mode="w") as zf:
        for arcname, data, comp in entries:
            zf.writestr(arcname, data, compress_type=comp)
        zf.writestr("checksums.sha256", checksums_bytes, compress_type=zipfile.ZIP_DEFLATED)

    download_name = f"{_safe_slug(project.filter_id)}_{_safe_slug(fold_id)}_{_safe_slug(model_id)}_predictions.zip"
    return tmp_path, download_name


def build_model_submission_zip(
    project: FilterProject,
    model_id: str,
    *,
    project_root: Path,
    artifacts_dir: Path,
) -> tuple[Path, str]:
    """Собрать воспроизводимый ZIP-пакет модели и отчёта по требованиям §5 Приложения к Кейсу 01."""
    entry = project.registry.get_entry(model_id)
    model_dir = Path(entry["model_dir"])
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Каталог модели '{model_id}' не найден.")

    prep_meta = _read_json_if_exists(artifacts_dir / "prepare_metadata.json")
    splits_path = artifacts_dir / "splits.json"
    env_info = _collect_environment_versions()

    # Собираем файлы для упаковки: (arcname, Path | bytes, compress_type)
    file_entries: list[tuple[str, Path, int]] = []
    mem_entries: list[tuple[str, bytes, int]] = []

    skip_names = {"val_predictions.npz", ".DS_Store"}
    for fpath in sorted(model_dir.rglob("*")):
        if not fpath.is_file():
            continue
        if "__pycache__" in fpath.parts or fpath.suffix == ".pyc" or fpath.name in skip_names:
            continue
        rel = fpath.relative_to(model_dir).as_posix()
        comp = zipfile.ZIP_STORED if fpath.suffix in {".pt", ".pth", ".ckpt", ".onnx", ".npz"} else zipfile.ZIP_DEFLATED
        file_entries.append((f"models/{model_id}/{rel}", fpath, comp))

    # Минимальный runtime-каркас для автономного запуска predict_submission.py
    runtime_files = [
        "ml/__init__.py",
        "ml/reference/__init__.py",
        "ml/reference/case01_reference.py",
        "src/__init__.py",
        "src/model_interface.py",
        "src/inference.py",
        "src/hw_utils.py",
        "src/losses.py",
        "src/models.py",
        "src/train_baseline.py",
        "pyproject.toml",
    ]
    for rel in runtime_files:
        p = project_root / rel
        if p.is_file():
            file_entries.append((rel, p, zipfile.ZIP_DEFLATED))

    # Состав обучающей/валидационной выборок и метаданные подготовки (§5)
    if splits_path.is_file():
        file_entries.append(("splits_and_prep/splits.json", splits_path, zipfile.ZIP_DEFLATED))
    prep_path = artifacts_dir / "prepare_metadata.json"
    if prep_path.is_file():
        file_entries.append(("splits_and_prep/prepare_metadata.json", prep_path, zipfile.ZIP_DEFLATED))

    # Сводный машиночитаемый отчёт по модели
    model_report = {
        "case": 1 if project.filter_id == "case01_u12_ku" else project.filter_id,
        "filter_id": project.filter_id,
        "filter_name": project.name,
        "exported_at": _now_iso(),
        "model_id": model_id,
        "display_name": entry.get("display_name"),
        "author": entry.get("author"),
        "model_type": entry.get("model_type"),
        "architecture": entry.get("architecture"),
        "description": entry.get("description"),
        "fold": entry.get("fold"),
        "seed": entry.get("seed"),
        "n_params": entry.get("n_params"),
        "metrics_val": {
            "val_r2": entry.get("val_r2"),
            "val_magnitude_mae": entry.get("val_magnitude_mae"),
            "sse_median": entry.get("sse_median"),
            "sse_p95": entry.get("sse_p95"),
            "sse_max": entry.get("sse_max"),
            "max_sigma_max": entry.get("max_sigma_max"),
            "passband_edge_median_mhz": entry.get("passband_edge_median_mhz"),
            "tz_median_mismatch_mhz": entry.get("tz_median_mismatch_mhz"),
            "verdict": entry.get("verdict"),
        },
        "timing": {
            "data_prep_sec": prep_meta.get("prep_time_sec") if prep_meta else None,
            "train_time_sec": entry.get("train_time_sec"),
            "inference_benchmarks": entry.get("inference_benchmarks") or {},
        },
        "hardware": entry.get("hardware") or {},
        "environment": env_info,
        "input_parameters_order_mm": list(project.parameter_names),
        "frequency_grid": {
            "unit": "Hz",
            "n_points": project.n_frequencies,
            "f_min_hz": project.f_min_hz,
            "f_max_hz": project.f_max_hz,
        },
    }

    predict_script = _build_standalone_predict_script(model_id)
    r2_val = entry.get("val_r2")
    mae_val = entry.get("val_magnitude_mae")
    r2_str = f"{float(r2_val):.6f}" if r2_val is not None else "—"
    mae_str = f"{float(mae_val):.5f}" if mae_val is not None else "—"

    readme_submission = f"""# Пакет суррогатной модели по §5 Приложения (Кейс 01)

- **Фильтр**: {project.name} (`{project.filter_id}`)
- **Модель**: `{model_id}` — {entry.get("display_name", model_id)}
- **Автор**: `{entry.get("author", "unknown")}`
- **Тип / архитектура**: `{entry.get("model_type", "—")}` · {entry.get("architecture", "—")}
- **Валидация (fold_0)**: `R² = {r2_str}`, `Magnitude MAE = {mae_str}`, `max σ_max = {entry.get("max_sigma_max", "—")}`
- **Фолд / seed**: `{entry.get("fold", "fold_0")}`, `seed = {entry.get("seed", 42)}`
- **Дата экспорта (UTC)**: `{model_report["exported_at"]}`

## 1. Содержимое архива (по §5 Приложения)

1. `models/{model_id}/` — исходный код модели (`model.py`, вспомогательные модули, `train.py`), сохранённые веса и параметры предобработки/калибровки, история обучения (`history.json`), диагностика и лучшие/худшие примеры (`eval_diagnostics.json`), карточка модели (`MODEL_CARD.md`).
2. `predict_submission.py` — готовый CLI-скрипт автономного прогнозирования на входных файлах `closed_test` (`inputs.npz` или `geometry.csv` + `frequency_hz.csv`).
3. `ml/reference/case01_reference.py` и `src/` — эталонный модуль проверок и базовый интерфейс модели.
4. `splits_and_prep/` — состав обучающей и валидационной выборок (`splits.json`) и метаданные подготовки данных (`prepare_metadata.json`, включая RNG seed и время подготовки).
5. `environment_versions.json`, `pyproject.toml`, `model_report.json` — версии Python/библиотек, оборудование, тайминги и сводные метрики.
6. `checksums.sha256` — контрольные суммы SHA-256 всех файлов пакета.

## 2. Быстрый запуск прогноза (на `closed_test`)

```bash
# Вариант A: по inputs.npz
python predict_submission.py --inputs path/to/inputs.npz --out predictions.npz

# Вариант B: по CSV
python predict_submission.py --geometry path/to/geometry.csv --freq path/to/frequency_hz.csv --out predictions.npz
```

Скрипт сохранит `predictions.npz` (`sample_id`, `f_hz`, `S_pred` формы `(N, {project.n_frequencies}, 2, 2)`, `complex128`, линейный масштаб, `S12 = S21`) и отчёт `predictions.report.json` со временем работы и проверкой на NaN/Inf.

## 3. Формат входов и выходов (§4.1)

- **Вход**: {len(project.parameter_names)} геометрических параметров в мм в порядке `{", ".join(project.parameter_names)}` и сетка из `{project.n_frequencies}` частот в Гц.
- **Выход**: комплексные S-параметры формы `(N, {project.n_frequencies}, 2, 2)` в исходном линейном масштабе:
  - `S[:, :, 0, 0] = S11`
  - `S[:, :, 1, 0] = S21`
  - `S[:, :, 0, 1] = S12` (`= S21`)
  - `S[:, :, 1, 1] = S22`
"""

    mem_entries.append(("predict_submission.py", predict_script.encode("utf-8"), zipfile.ZIP_DEFLATED))
    mem_entries.append(("environment_versions.json", (json.dumps(env_info, ensure_ascii=False, indent=2) + "\n").encode("utf-8"), zipfile.ZIP_DEFLATED))
    mem_entries.append(("model_report.json", (json.dumps(model_report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"), zipfile.ZIP_DEFLATED))
    mem_entries.append(("README_SUBMISSION.md", readme_submission.encode("utf-8"), zipfile.ZIP_DEFLATED))

    checksum_lines: list[str] = []
    for arcname, fpath, _ in file_entries:
        checksum_lines.append(f"{_sha256_file(fpath)}  {arcname}")
    for arcname, data, _ in mem_entries:
        checksum_lines.append(f"{_sha256_bytes(data)}  {arcname}")
    checksums_bytes = ("\n".join(checksum_lines) + "\n").encode("utf-8")

    tmp = tempfile.NamedTemporaryFile(prefix="case01_model_", suffix=".zip", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()

    with zipfile.ZipFile(tmp_path, mode="w") as zf:
        for arcname, fpath, comp in file_entries:
            zf.write(fpath, arcname=arcname, compress_type=comp)
        for arcname, data, comp in mem_entries:
            zf.writestr(arcname, data, compress_type=comp)
        zf.writestr("checksums.sha256", checksums_bytes, compress_type=zipfile.ZIP_DEFLATED)

    download_name = f"{_safe_slug(project.filter_id)}_{_safe_slug(model_id)}_case01_model.zip"
    return tmp_path, download_name
