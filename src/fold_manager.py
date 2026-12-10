"""Управление фолдами (выборками для оценки) и фоновой оценкой суррогатных моделей."""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile
import threading
import uuid
import zipfile

import numpy as np

from ml.reference import case01_reference as ref
from src.evaluate_model import compute_eval_diagnostics
from src.project_registry import FilterProject, _slugify

BUILTIN_VAL_FOLD_ID = "val"
_MAX_DATASET_CACHE = 4
_MAX_PREDS_CACHE = 8


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _read_geometry_for_params(
    path: Path,
    parameter_names: tuple[str, ...],
    base_values_mm: list[float],
    max_deviation_mm: float,
    *,
    check_bounds: bool = False,
) -> np.ndarray:
    """Читает строку `! Parameters = { ... }` из Touchstone `.s2p` для произвольного набора параметров."""
    text = path.read_text(encoding="utf-8-sig")
    match = re.search(r"^\s*!\s*Parameters\s*=\s*\{([^}]*)\}", text, re.M)
    if match is None:
        raise ValueError(f"{path.name}: не найдена строка '! Parameters = {{...}}'.")
    fields: dict[str, float] = {}
    for item in match.group(1).split(";"):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"{path.name}: некорректная запись в Parameters: {item.strip()}")
        name, value = (part.strip() for part in item.split("=", 1))
        if name in parameter_names:
            if name in fields:
                raise ValueError(f"{path.name}: повторное определение параметра {name}")
            fields[name] = float(value)

    missing = [name for name in parameter_names if name not in fields]
    if missing:
        raise ValueError(f"{path.name}: отсутствуют параметры: {', '.join(missing)}")

    vec = np.asarray([fields[name] for name in parameter_names], dtype=np.float64)
    if not np.isfinite(vec).all():
        raise ValueError(f"{path.name}: обнаружены NaN/Inf в геометрических параметрах.")

    if check_bounds:
        base_arr = np.asarray(base_values_mm, dtype=np.float64)
        outside = np.abs(vec - base_arr) > float(max_deviation_mm) + 1e-9
        if np.any(outside):
            bad_names = ", ".join(n for n, bad in zip(parameter_names, outside) if bad)
            raise ValueError(
                f"{path.name}: размеры вне допуска ±{max_deviation_mm:g} мм относительно базовых: {bad_names}"
            )
    return vec


def _load_samples_from_s2p_paths(
    items: list[tuple[str, Path]],
    project: FilterProject,
    *,
    check_bounds: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if not items:
        raise ValueError("Не найдено ни одного `.s2p` файла.")

    sorted_items = sorted(items, key=lambda pair: pair[0])
    xs: list[np.ndarray] = []
    ss: list[np.ndarray] = []
    filenames: list[str] = []
    f_ref: np.ndarray | None = None

    for display_name, file_path in sorted_items:
        x_vec = _read_geometry_for_params(
            file_path,
            project.parameter_names,
            project.base_values_mm,
            project.max_deviation_mm,
            check_bounds=check_bounds,
        )
        f_hz, s_mat = ref.read_s2p(file_path)
        if project.is_builtin:
            f_hz = ref.validate_frequency_grid(f_hz, project.f_hz, atol_hz=1.0)
        if f_ref is None:
            f_ref = f_hz.copy()
        else:
            if f_hz.shape != f_ref.shape or float(np.max(np.abs(f_hz - f_ref))) > 1.0:
                raise ValueError(f"{display_name}: частотная сетка не совпадает с первым файлом (допуск 1 Гц).")
        xs.append(x_vec)
        ss.append(s_mat)
        filenames.append(display_name)

    assert f_ref is not None
    return (
        np.stack(xs, axis=0).astype(np.float64),
        f_ref.astype(np.float64),
        np.stack(ss, axis=0).astype(np.complex128),
        filenames,
    )


def _load_samples_from_npz(
    npz_path: Path,
    project: FilterProject,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    expected_p = len(project.parameter_names)
    with np.load(npz_path, allow_pickle=False) as ds:
        for req_key in ("X", "f_hz", "S"):
            if req_key not in ds:
                raise ValueError(f"В архиве `.npz` отсутствует обязательный массив '{req_key}'.")
        X = np.asarray(ds["X"], dtype=np.float64)
        f_hz = np.asarray(ds["f_hz"], dtype=np.float64)
        S = np.asarray(ds["S"], dtype=np.complex128)
        raw_names = ds["filenames"] if "filenames" in ds else None

    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != expected_p:
        raise ValueError(f"Ожидалась матрица X формы (N, {expected_p}), получено {X.shape}.")
    if f_hz.ndim != 1 or f_hz.size == 0:
        raise ValueError(f"Ожидался 1D массив f_hz, получено {f_hz.shape}.")
    if S.shape != (X.shape[0], f_hz.shape[0], 2, 2):
        raise ValueError(f"Ожидался тензор S формы ({X.shape[0]}, {f_hz.shape[0]}, 2, 2), получено {S.shape}.")
    if not (np.isfinite(X).all() and np.isfinite(f_hz).all() and np.isfinite(S).all()):
        raise ValueError("В массивах .npz обнаружены NaN или Inf.")
    if project.is_builtin:
        f_hz = ref.validate_frequency_grid(f_hz, project.f_hz, atol_hz=1.0)

    if raw_names is not None and len(raw_names) == X.shape[0]:
        filenames = [str(v) for v in raw_names]
    else:
        filenames = [f"sample_{i:04d}.s2p" for i in range(X.shape[0])]
    return X, f_hz, S, filenames


def _is_safe_member(name: str) -> bool:
    clean = name.replace("\\", "/").strip()
    if not clean or clean.startswith("/") or clean.startswith("__MACOSX") or "/__MACOSX/" in clean:
        return False
    parts = PurePosixPath(clean).parts
    if not parts or any(part in ("..", "") for part in parts):
        return False
    base = parts[-1]
    if base.startswith(".") or not base.lower().endswith(".s2p"):
        return False
    return True


def _extract_s2p_from_archive(archive_path: Path, dest_dir: Path) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    lower_name = archive_path.name.lower()
    idx = 0

    if lower_name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir() or not _is_safe_member(info.filename):
                    continue
                target = dest_dir / f"arc_{idx:05d}.s2p"
                idx += 1
                target.write_bytes(zf.read(info))
                out.append((info.filename, target))
        return out

    if lower_name.endswith((".tar", ".tar.gz", ".tgz")):
        mode = "r:gz" if lower_name.endswith((".tar.gz", ".tgz")) else "r:"
        with tarfile.open(archive_path, mode) as tf:
            for member in tf.getmembers():
                if not member.isfile() or not _is_safe_member(member.name):
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                target = dest_dir / f"arc_{idx:05d}.s2p"
                idx += 1
                target.write_bytes(extracted.read())
                out.append((member.name, target))
        return out

    raise ValueError(f"Неподдерживаемый формат архива: {archive_path.name}")


def _write_json_atomic(path: Path, data: object) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class FoldManager:
    """Управляет фолдами (контрольными выборками) и фоновой оценкой моделей на них."""

    def __init__(
        self,
        *,
        projects_dir: Path,
        project_root: Path,
        allowed_roots: list[Path],
    ) -> None:
        self.projects_dir = projects_dir
        self.project_root = project_root.resolve()
        self.allowed_roots = [p.resolve() for p in allowed_roots]
        self._lock = threading.Lock()
        self._dataset_cache: OrderedDict[tuple[str, str], dict] = OrderedDict()
        self._diag_cache: OrderedDict[tuple[str, str, str], tuple[str, dict]] = OrderedDict()
        self._preds_cache: OrderedDict[tuple[str, str, str], tuple[str, np.ndarray]] = OrderedDict()
        self._jobs: dict[str, dict] = {}

    def _folds_root(self, filter_id: str) -> Path:
        return self.projects_dir / filter_id / "folds"

    def _fold_dir(self, filter_id: str, fold_id: str) -> Path:
        return self._folds_root(filter_id) / fold_id

    def _evals_dir(self, filter_id: str, fold_id: str) -> Path:
        return self._fold_dir(filter_id, fold_id) / "evals"

    def _list_custom_fold_metas(self, project: FilterProject) -> list[dict]:
        root = self._folds_root(project.filter_id)
        if not root.is_dir():
            return []
        folds: list[dict] = []
        for sub in sorted(root.iterdir()):
            if not sub.is_dir() or sub.name.startswith("."):
                continue
            manifest_path = sub / "fold.json"
            if not manifest_path.is_file():
                continue
            try:
                raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            fid = str(raw.get("fold_id") or sub.name)
            evals_root = sub / "evals"
            eval_ids: list[str] = []
            if evals_root.is_dir():
                for mdir in sorted(evals_root.iterdir()):
                    if (
                        mdir.is_dir()
                        and (mdir / "eval_diagnostics.json").is_file()
                        and (mdir / "predictions.npz").is_file()
                    ):
                        eval_ids.append(mdir.name)
            folds.append(
                {
                    "fold_id": fid,
                    "name": str(raw.get("name", fid)),
                    "description": str(raw.get("description", "")),
                    "is_builtin": False,
                    "created_at": str(raw.get("created_at", "")),
                    "source_info": str(raw.get("source_info", "")),
                    "n_samples": int(raw.get("n_samples", 0)),
                    "n_frequencies": int(raw.get("n_frequencies", project.n_frequencies)),
                    "f_min_ghz": float(raw.get("f_min_ghz", round(project.f_min_hz / 1e9, 6))),
                    "f_max_ghz": float(raw.get("f_max_ghz", round(project.f_max_hz / 1e9, 6))),
                    "evaluated_model_ids": eval_ids,
                }
            )
        folds.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return folds

    def _builtin_fold_meta(self, project: FilterProject) -> dict | None:
        if project.val_data is None:
            return None
        project.registry.sync()
        models = project.registry.list_models()
        f_hz = np.asarray(project.val_data["f_hz"], dtype=np.float64)
        return {
            "fold_id": BUILTIN_VAL_FOLD_ID,
            "name": "fold_0 val",
            "description": "Базовая валидационная выборка (fold_0)",
            "is_builtin": True,
            "created_at": project.created_at,
            "source_info": "artifacts/dataset.npz (fold_0 val)",
            "n_samples": len(project.val_data["filenames"]),
            "n_frequencies": int(len(f_hz)),
            "f_min_ghz": round(float(f_hz[0]) / 1e9, 6),
            "f_max_ghz": round(float(f_hz[-1]) / 1e9, 6),
            "evaluated_model_ids": [m["model_id"] for m in models if m["is_evaluated"]],
        }

    def list_folds(self, project: FilterProject) -> list[dict]:
        out: list[dict] = []
        builtin = self._builtin_fold_meta(project)
        if builtin is not None:
            out.append(builtin)
        out.extend(self._list_custom_fold_metas(project))
        return out

    def get_fold_meta(self, project: FilterProject, fold_id: str) -> dict:
        fid = (fold_id or "").strip()
        for f in self.list_folds(project):
            if f["fold_id"] == fid:
                return f
        raise KeyError(fid)

    def _save_new_fold(
        self,
        project: FilterProject,
        *,
        name: str,
        description: str,
        source_info: str,
        X: np.ndarray,
        f_hz: np.ndarray,
        S: np.ndarray,
        filenames: list[str],
    ) -> dict:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Укажите название фолда.")

        with self._lock:
            folds_root = self._folds_root(project.filter_id)
            folds_root.mkdir(parents=True, exist_ok=True)
            base_slug = _slugify(clean_name, "fold")
            if base_slug == BUILTIN_VAL_FOLD_ID:
                base_slug = "custom_val"
            candidate = base_slug
            idx = 2
            while (folds_root / candidate).exists() or candidate == BUILTIN_VAL_FOLD_ID:
                candidate = f"{base_slug}_{idx}"
                idx += 1

            fdir = folds_root / candidate
            fdir.mkdir(parents=True, exist_ok=True)
            npz_tmp = fdir / "dataset.tmp.npz"
            np.savez(
                npz_tmp,
                X=X.astype(np.float64, copy=False),
                f_hz=f_hz.astype(np.float64, copy=False),
                S=S.astype(np.complex128, copy=False),
                filenames=np.asarray(filenames, dtype=str),
            )
            npz_tmp.replace(fdir / "dataset.npz")

            manifest = {
                "fold_id": candidate,
                "name": clean_name,
                "description": description.strip(),
                "created_at": _now_iso(),
                "source_info": source_info,
                "n_samples": int(len(filenames)),
                "n_frequencies": int(len(f_hz)),
                "f_min_ghz": round(float(f_hz[0]) / 1e9, 6),
                "f_max_ghz": round(float(f_hz[-1]) / 1e9, 6),
            }
            _write_json_atomic(fdir / "fold.json", manifest)

        return self.get_fold_meta(project, candidate)

    def create_fold_from_uploaded_files(
        self,
        project: FilterProject,
        *,
        name: str,
        description: str = "",
        check_bounds: bool = False,
        uploaded_files: list[tuple[str, bytes]],
    ) -> dict:
        if not uploaded_files:
            raise ValueError("Не передано ни одного файла для создания фолда.")

        with tempfile.TemporaryDirectory(prefix="fold_upload_") as td:
            tmp_dir = Path(td)
            npz_paths: list[Path] = []
            s2p_items: list[tuple[str, Path]] = []

            for idx, (orig_name, content) in enumerate(uploaded_files):
                clean_name = orig_name.replace("\\", "/").lstrip("/")
                lower = clean_name.lower()
                if lower.endswith(".npz"):
                    out_path = tmp_dir / f"up_{idx}.npz"
                    out_path.write_bytes(content)
                    npz_paths.append(out_path)
                elif lower.endswith((".zip", ".tar", ".tar.gz", ".tgz")):
                    suffix = ".tar.gz" if lower.endswith(".tar.gz") else Path(clean_name).suffix.lower()
                    arc_path = tmp_dir / f"up_{idx}{suffix}"
                    arc_path.write_bytes(content)
                    s2p_items.extend(_extract_s2p_from_archive(arc_path, tmp_dir))
                elif lower.endswith(".s2p"):
                    out_path = tmp_dir / f"up_{idx}.s2p"
                    out_path.write_bytes(content)
                    s2p_items.append((clean_name, out_path))

            if npz_paths:
                if len(npz_paths) > 1 or s2p_items:
                    raise ValueError("Загрузите либо один файл `.npz`, либо набор `.s2p` / архив `.zip` / `.tar.gz`.")
                X, f_hz, S, filenames = _load_samples_from_npz(npz_paths[0], project)
                src = f"загрузка ({uploaded_files[0][0]})"
            elif s2p_items:
                X, f_hz, S, filenames = _load_samples_from_s2p_paths(
                    s2p_items, project, check_bounds=check_bounds
                )
                src = f"загрузка ({len(s2p_items)} .s2p)"
            else:
                raise ValueError("Не найдено подходящих файлов (ожидаются `.s2p`, `.zip`, `.tar.gz` или `.npz`).")

        return self._save_new_fold(
            project,
            name=name,
            description=description,
            source_info=src,
            X=X,
            f_hz=f_hz,
            S=S,
            filenames=filenames,
        )

    def _resolve_allowed_server_path(self, raw_path: str) -> Path:
        cleaned = raw_path.strip()
        if not cleaned:
            raise ValueError("Укажите путь к файлу или папке на сервере.")
        candidate = Path(cleaned)
        if not candidate.is_absolute():
            candidate = self.project_root / candidate
        resolved = candidate.resolve()
        if not any(resolved == root or resolved.is_relative_to(root) for root in self.allowed_roots):
            allowed_str = ", ".join(str(r) for r in self.allowed_roots)
            raise ValueError(f"Путь '{cleaned}' вне разрешённых директорий ({allowed_str}).")
        if not resolved.exists():
            raise ValueError(f"Путь не найден: {resolved}")
        return resolved

    def create_fold_from_server_path(
        self,
        project: FilterProject,
        *,
        name: str,
        description: str = "",
        server_path: str,
        check_bounds: bool = False,
    ) -> dict:
        target = self._resolve_allowed_server_path(server_path)
        lower = target.name.lower()

        if target.is_file() and lower.endswith(".npz"):
            X, f_hz, S, filenames = _load_samples_from_npz(target, project)
        elif target.is_file() and lower.endswith((".zip", ".tar", ".tar.gz", ".tgz")):
            with tempfile.TemporaryDirectory(prefix="fold_srv_") as td:
                s2p_items = _extract_s2p_from_archive(target, Path(td))
                X, f_hz, S, filenames = _load_samples_from_s2p_paths(
                    s2p_items, project, check_bounds=check_bounds
                )
        elif target.is_file() and lower.endswith(".s2p"):
            X, f_hz, S, filenames = _load_samples_from_s2p_paths(
                [(target.name, target)], project, check_bounds=check_bounds
            )
        elif target.is_dir():
            files = sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() == ".s2p")
            if not files:
                raise ValueError(f"В папке '{server_path}' не найдено ни одного `.s2p` файла.")
            items = [(str(p.relative_to(target)), p) for p in files]
            X, f_hz, S, filenames = _load_samples_from_s2p_paths(
                items, project, check_bounds=check_bounds
            )
        else:
            raise ValueError("Путь должен указывать на папку с `.s2p`, одиночный `.s2p`, `.zip`/`.tar*` или `.npz`.")

        try:
            display_src = str(target.relative_to(self.project_root))
        except ValueError:
            display_src = str(target)

        return self._save_new_fold(
            project,
            name=name,
            description=description,
            source_info=f"сервер: {display_src}",
            X=X,
            f_hz=f_hz,
            S=S,
            filenames=filenames,
        )

    def _evict_fold_caches_locked(self, filter_id: str, fold_id: str | None = None) -> None:
        for k in [key for key in self._dataset_cache if key[0] == filter_id and (fold_id is None or key[1] == fold_id)]:
            self._dataset_cache.pop(k, None)
        for k in [key for key in self._diag_cache if key[0] == filter_id and (fold_id is None or key[1] == fold_id)]:
            self._diag_cache.pop(k, None)
        for k in [key for key in self._preds_cache if key[0] == filter_id and (fold_id is None or key[1] == fold_id)]:
            self._preds_cache.pop(k, None)

    def evict_filter(self, filter_id: str) -> None:
        with self._lock:
            self._evict_fold_caches_locked(filter_id, None)

    def delete_fold(self, project: FilterProject, fold_id: str) -> None:
        if fold_id == BUILTIN_VAL_FOLD_ID:
            raise ValueError("Базовый валидационный фолд 'val' нельзя удалить.")
        fdir = self._fold_dir(project.filter_id, fold_id)
        with self._lock:
            if not (fdir / "fold.json").is_file():
                raise KeyError(fold_id)
            shutil.rmtree(fdir)
            self._evict_fold_caches_locked(project.filter_id, fold_id)

    def get_fold_dataset(self, project: FilterProject, fold_id: str) -> dict | None:
        if fold_id == BUILTIN_VAL_FOLD_ID:
            return project.val_data

        ds_path = self._fold_dir(project.filter_id, fold_id) / "dataset.npz"
        if not ds_path.is_file():
            raise KeyError(fold_id)

        key = (project.filter_id, fold_id)
        with self._lock:
            hit = self._dataset_cache.get(key)
            if hit is not None:
                self._dataset_cache.move_to_end(key)
                return hit

        with np.load(ds_path, allow_pickle=False) as ds:
            f_hz = ds["f_hz"].astype(np.float64)
            data = {
                "f_hz": f_hz,
                "f_ghz": (f_hz / 1e9).tolist(),
                "X": ds["X"].astype(np.float64),
                "S_true": ds["S"],
                "filenames": [str(x) for x in ds["filenames"]],
            }

        with self._lock:
            self._dataset_cache[key] = data
            self._dataset_cache.move_to_end(key)
            while len(self._dataset_cache) > _MAX_DATASET_CACHE:
                self._dataset_cache.popitem(last=False)
        return data

    def get_diagnostics(self, project: FilterProject, fold_id: str, model_id: str) -> dict | None:
        if fold_id == BUILTIN_VAL_FOLD_ID:
            try:
                return project.registry.get_diagnostics(model_id)
            except FileNotFoundError:
                return None

        diag_path = self._evals_dir(project.filter_id, fold_id) / model_id / "eval_diagnostics.json"
        if not diag_path.is_file():
            return None
        sig = f"{diag_path.stat().st_mtime_ns}:{diag_path.stat().st_size}"
        key = (project.filter_id, fold_id, model_id)
        with self._lock:
            cached = self._diag_cache.get(key)
            if cached is not None and cached[0] == sig:
                self._diag_cache.move_to_end(key)
                return cached[1]
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        with self._lock:
            self._diag_cache[key] = (sig, diag)
            self._diag_cache.move_to_end(key)
            while len(self._diag_cache) > 32:
                self._diag_cache.popitem(last=False)
        return diag

    def get_predictions(self, project: FilterProject, fold_id: str, model_id: str) -> np.ndarray | None:
        if fold_id == BUILTIN_VAL_FOLD_ID:
            try:
                return project.registry.get_val_predictions(model_id)
            except FileNotFoundError:
                return None

        preds_path = self._evals_dir(project.filter_id, fold_id) / model_id / "predictions.npz"
        if not preds_path.is_file():
            return None
        sig = f"{preds_path.stat().st_mtime_ns}:{preds_path.stat().st_size}"
        key = (project.filter_id, fold_id, model_id)
        with self._lock:
            cached = self._preds_cache.get(key)
            if cached is not None and cached[0] == sig:
                self._preds_cache.move_to_end(key)
                return cached[1]
        with np.load(preds_path, allow_pickle=False) as vp:
            s_pred = vp["S_pred"].astype(np.complex64, copy=True)
        with self._lock:
            self._preds_cache[key] = (sig, s_pred)
            self._preds_cache.move_to_end(key)
            while len(self._preds_cache) > _MAX_PREDS_CACHE:
                self._preds_cache.popitem(last=False)
        return s_pred

    def start_evaluation_job(
        self,
        project: FilterProject,
        fold_id: str,
        *,
        model_ids: list[str] | None = None,
        all_models: bool = False,
    ) -> dict:
        fold_meta = self.get_fold_meta(project, fold_id)
        ds = self.get_fold_dataset(project, fold_id)
        if ds is None:
            raise ValueError(f"Датасет для фолда '{fold_id}' отсутствует.")

        project.registry.sync()
        available_entries = {m["model_id"]: m for m in project.registry.list_models()}
        if not available_entries:
            raise ValueError("В реестре данного фильтра нет ни одной модели для оценки.")

        if all_models:
            targets = list(available_entries.keys())
        elif model_ids:
            targets = []
            for raw_mid in model_ids:
                mid = raw_mid.strip()
                if mid not in available_entries:
                    raise ValueError(f"Модель '{mid}' не найдена в реестре фильтра.")
                if mid not in targets:
                    targets.append(mid)
        else:
            best_id = project.registry.get_best_model_id_or_none()
            if best_id is None:
                raise ValueError("Нет доступной модели для оценки.")
            targets = [best_id]

        job_id = uuid.uuid4().hex[:12]
        n_samples = int(fold_meta["n_samples"])
        job = {
            "job_id": job_id,
            "filter_id": project.filter_id,
            "fold_id": fold_id,
            "status": "running",
            "model_ids": targets,
            "total_models": len(targets),
            "completed_models": 0,
            "current_model_id": targets[0],
            "current_sample": 0,
            "total_samples": n_samples,
            "results": {},
            "errors": {},
            "started_at": _now_iso(),
            "finished_at": None,
        }
        with self._lock:
            self._jobs[job_id] = job
            snapshot = dict(job)

        def _worker() -> None:
            try:
                f_hz = np.asarray(ds["f_hz"], dtype=np.float64)
                X_val = np.asarray(ds["X"], dtype=np.float64)
                S_val = np.asarray(ds["S_true"], dtype=np.complex128)
                filenames = list(ds["filenames"])
                target_f0_hz = project.target_freq_ghz * 1e9
                passband_window = (project.passband_min_ghz * 1e9, project.passband_max_ghz * 1e9)

                for idx_m, mid in enumerate(targets):
                    with self._lock:
                        cur_job = self._jobs[job_id]
                        cur_job["current_model_id"] = mid
                        cur_job["current_sample"] = 0

                    def _on_progress(done: int, total: int, _mid: str = mid) -> None:
                        with self._lock:
                            j = self._jobs[job_id]
                            if j["current_model_id"] == _mid:
                                j["current_sample"] = int(done)
                                j["total_samples"] = int(total)

                    try:
                        model = project.registry.get_model(mid)
                        existing_diag = self.get_diagnostics(project, fold_id, mid)
                        existing_bench = (
                            existing_diag.get("inference_benchmarks", {})
                            if isinstance(existing_diag, dict)
                            else {}
                        )
                        diag, s_pred = compute_eval_diagnostics(
                            model,
                            X_val,
                            S_val,
                            f_hz,
                            filenames,
                            split_label=fold_id if fold_id != BUILTIN_VAL_FOLD_ID else "fold_0_val",
                            bench_runs=10,
                            target_f0_hz=target_f0_hz,
                            passband_window_hz=passband_window,
                            check_bounds=False,
                            existing_benchmarks=existing_bench,
                            progress_cb=_on_progress,
                        )

                        if fold_id == BUILTIN_VAL_FOLD_ID:
                            entry = project.registry.get_entry(mid)
                            mdir = Path(entry["model_dir"])
                            npz_tmp = mdir / "val_predictions.tmp.npz"
                            np.savez(
                                npz_tmp,
                                S_pred=s_pred,
                                val_idx=np.arange(len(filenames), dtype=np.int64),
                            )
                            npz_tmp.replace(mdir / "val_predictions.npz")
                            _write_json_atomic(mdir / "eval_diagnostics.json", diag)
                            project.registry.sync(force=True)
                        else:
                            eval_dir = self._evals_dir(project.filter_id, fold_id) / mid
                            eval_dir.mkdir(parents=True, exist_ok=True)
                            npz_tmp = eval_dir / "predictions.tmp.npz"
                            np.savez(npz_tmp, S_pred=s_pred)
                            npz_tmp.replace(eval_dir / "predictions.npz")
                            _write_json_atomic(eval_dir / "eval_diagnostics.json", diag)

                        with self._lock:
                            self._evict_fold_caches_locked(project.filter_id, fold_id)
                            j = self._jobs[job_id]
                            j["results"][mid] = {
                                "val_r2": diag["val_r2"],
                                "val_magnitude_mae": diag["val_magnitude_mae"],
                                "verdict": diag["verdict"],
                            }
                    except Exception as exc:
                        with self._lock:
                            self._jobs[job_id]["errors"][mid] = str(exc)

                    with self._lock:
                        j = self._jobs[job_id]
                        j["completed_models"] = idx_m + 1
            finally:
                with self._lock:
                    j = self._jobs[job_id]
                    all_failed = len(j["results"]) == 0 and len(j["errors"]) > 0
                    j["status"] = "error" if all_failed else "done"
                    j["current_model_id"] = None
                    j["finished_at"] = _now_iso()

        thread = threading.Thread(target=_worker, name=f"eval_{job_id}", daemon=True)
        thread.start()
        return snapshot

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return {
                **job,
                "results": dict(job["results"]),
                "errors": dict(job["errors"]),
            }

    def list_jobs(self, filter_id: str, fold_id: str | None = None) -> list[dict]:
        with self._lock:
            out: list[dict] = []
            for job in self._jobs.values():
                if job["filter_id"] != filter_id:
                    continue
                if fold_id is not None and job["fold_id"] != fold_id:
                    continue
                out.append(
                    {
                        **job,
                        "results": dict(job["results"]),
                        "errors": dict(job["errors"]),
                    }
                )
            out.sort(key=lambda j: j["started_at"], reverse=True)
            return out
