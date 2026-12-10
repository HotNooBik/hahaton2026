"""Реестр проектов СВЧ-фильтров и генератор параметрических моделей (Этап 1)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import threading
from typing import Any

import numpy as np

from ml.reference import case01_reference as ref
from src.model_registry import ModelRegistry

DEFAULT_FILTER_ID = "case01_u12_ku"

BUILTIN_PARAMETER_METADATA_DEFS: dict[str, tuple[str, str, str]] = {
    "cavity_l1": ("Длина полости 1 (и 12)", "cavities", "Длины полостей (6)"),
    "cavity_l2": ("Длина полости 2 (и 11)", "cavities", "Длины полостей (6)"),
    "cavity_l3": ("Длина полости 3 (и 10)", "cavities", "Длины полостей (6)"),
    "cavity_l4": ("Длина полости 4 (и 9)", "cavities", "Длины полостей (6)"),
    "cavity_l5": ("Длина полости 5 (и 8)", "cavities", "Длины полостей (6)"),
    "cavity_l6": ("Длина полости 6 (и 7)", "cavities", "Длины полостей (6)"),
    "iris_h01": ("Высота входной/выходной диафрагмы (0–1, 12–0)", "main_irises", "Основные диафрагмы (7)"),
    "iris_h12": ("Высота диафрагмы связи 1–2 (и 11–12)", "main_irises", "Основные диафрагмы (7)"),
    "iris_h23": ("Высота диафрагмы связи 2–3 (и 10–11)", "main_irises", "Основные диафрагмы (7)"),
    "iris_h34": ("Высота диафрагмы связи 3–4 (и 9–10)", "main_irises", "Основные диафрагмы (7)"),
    "iris_h45": ("Высота диафрагмы связи 4–5 (и 8–9)", "main_irises", "Основные диафрагмы (7)"),
    "iris_h56": ("Высота диафрагмы связи 5–6 (и 7–8)", "main_irises", "Основные диафрагмы (7)"),
    "iris_h67": ("Высота диафрагмы торцевой связи 6–7", "main_irises", "Основные диафрагмы (7)"),
    "iris_h211": ("Высота перекрёстной диафрагмы 2–11", "cross_irises", "Перекрёстные диафрагмы (4)"),
    "iris_h310": ("Высота перекрёстной диафрагмы 3–10", "cross_irises", "Перекрёстные диафрагмы (4)"),
    "iris_h49": ("Высота перекрёстной диафрагмы 4–9", "cross_irises", "Перекрёстные диафрагмы (4)"),
    "iris_h58": ("Высота перекрёстной диафрагмы 5–8", "cross_irises", "Перекрёстные диафрагмы (4)"),
}


def validate_symmetric_u_topology(
    n_cavities: int,
    cross_couplings: list[list[int]] | list[tuple[int, int]],
) -> tuple[int, list[list[int]]]:
    """Проверяет топологию симметричного U-образного фильтра и нормализует пары перекрёстной связи."""
    if n_cavities < 4 or n_cavities > 20 or n_cavities % 2 != 0:
        raise ValueError("Число резонаторов (n_cavities) должно быть чётным от 4 до 20.")
    half = n_cavities // 2
    seen: set[tuple[int, int]] = set()
    normalized: list[list[int]] = []
    for pair in cross_couplings:
        if len(pair) != 2:
            raise ValueError(f"Некорректная пара перекрёстной связи: {pair}")
        a, b = int(pair[0]), int(pair[1])
        if a > b:
            a, b = b, a
        if not (1 <= a < half and a + b == n_cavities + 1):
            raise ValueError(
                f"Недопустимая перекрёстная диафрагма ({a}, {b}) для {n_cavities}-полостного U-фильтра "
                f"(ожидается 1 ≤ a < {half} и a + b = {n_cavities + 1})."
            )
        if (a, b) not in seen:
            seen.add((a, b))
            normalized.append([a, b])
    normalized.sort(key=lambda item: item[0])
    return half, normalized


def build_symmetric_u_parameters(
    *,
    n_cavities: int,
    cross_couplings: list[list[int]] | list[tuple[int, int]],
    target_freq_ghz: float = 12.73,
    max_deviation_mm: float = 0.05,
    base_values_override: dict[str, float] | None = None,
) -> tuple[tuple[str, ...], list[float], list[dict[str, Any]]]:
    """Генерирует список параметров, базовые размеры (мм) и метаданные для U-фильтра."""
    half, norm_cross = validate_symmetric_u_topology(n_cavities, cross_couplings)
    if target_freq_ghz <= 0.5 or target_freq_ghz > 100.0:
        raise ValueError("Целевая частота должна быть в диапазоне (0.5, 100.0] ГГц.")

    scale = 12.73 / float(target_freq_ghz)
    names: list[str] = []
    defaults: dict[str, float] = {}
    meta_defs: dict[str, tuple[str, str, str]] = {}

    cav_group_label = f"Длины полостей ({half})"
    for i in range(1, half + 1):
        name = f"cavity_l{i}"
        mirror = n_cavities + 1 - i
        label = f"Длина полости {i} (и {mirror})"
        base_len = (14.4 if i == 1 else 15.65 - 0.1 * ((i - 2) % 3)) * scale
        names.append(name)
        defaults[name] = round(base_len, 4)
        meta_defs[name] = (label, "cavities", cav_group_label)

    main_count = half + 1
    main_group_label = f"Основные диафрагмы ({main_count})"
    for i in range(0, half + 1):
        if i == 0:
            name = "iris_h01"
            label = f"Высота входной/выходной диафрагмы (0–1, {n_cavities}–0)"
            height = 10.15 * scale
        elif i < half:
            name = f"iris_h{i}{i + 1}"
            m_left = n_cavities - i
            m_right = m_left + 1
            label = f"Высота диафрагмы связи {i}–{i + 1} (и {m_left}–{m_right})"
            height = max(4.2, 8.2 - 0.5 * (i - 1)) * scale
        else:
            name = f"iris_h{half}{half + 1}"
            label = f"Высота диафрагмы торцевой связи {half}–{half + 1}"
            height = max(4.2, 7.6 - 0.35 * max(0, half - 2)) * scale
        names.append(name)
        defaults[name] = round(height, 4)
        meta_defs[name] = (label, "main_irises", main_group_label)

    cross_group_label = f"Перекрёстные диафрагмы ({len(norm_cross)})"
    for idx, (a, b) in enumerate(norm_cross):
        name = f"iris_h{a}{b}"
        label = f"Высота перекрёстной диафрагмы {a}–{b}"
        height = max(1.6, 3.3 - 0.2 * idx) * scale
        names.append(name)
        defaults[name] = round(height, 4)
        meta_defs[name] = (label, "cross_irises", cross_group_label)

    if base_values_override:
        allowed = set(names)
        unknown = [k for k in base_values_override if k not in allowed]
        if unknown:
            raise ValueError("Неизвестные параметры в base_values_mm: " + ", ".join(unknown))
        for k, raw_val in base_values_override.items():
            val = float(raw_val)
            if not np.isfinite(val) or val <= 0.1:
                raise ValueError(f"Базовый размер '{k}' должен быть > 0.1 мм (получено {raw_val}).")
            defaults[k] = round(val, 4)

    base_values: list[float] = []
    param_metas: list[dict[str, Any]] = []
    for name in names:
        base = float(defaults[name])
        label_ru, group, group_label_ru = meta_defs[name]
        base_values.append(base)
        param_metas.append(
            {
                "name": name,
                "label_ru": label_ru,
                "group": group,
                "group_label_ru": group_label_ru,
                "base_mm": round(base, 6),
                "min_mm": round(base - max_deviation_mm, 6),
                "max_mm": round(base + max_deviation_mm, 6),
                "step_mm": 0.0005,
            }
        )

    return tuple(names), base_values, param_metas


def _build_builtin_parameter_metas() -> list[dict[str, Any]]:
    metas: list[dict[str, Any]] = []
    for name, base_val in zip(ref.PARAMETER_NAMES, ref.BASE_VALUES_MM):
        label_ru, group, group_label_ru = BUILTIN_PARAMETER_METADATA_DEFS[name]
        base = float(base_val)
        metas.append(
            {
                "name": name,
                "label_ru": label_ru,
                "group": group,
                "group_label_ru": group_label_ru,
                "base_mm": round(base, 6),
                "min_mm": round(base - ref.MAX_DEVIATION_MM, 6),
                "max_mm": round(base + ref.MAX_DEVIATION_MM, 6),
                "step_mm": 0.0005,
            }
        )
    return metas


_TRANSLIT_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def _slugify(name: str, fallback_prefix: str = "filter") -> str:
    lowered = name.strip().lower()
    translit = "".join(_TRANSLIT_MAP.get(ch, ch) for ch in lowered)
    slug = re.sub(r"[^a-z0-9]+", "_", translit).strip("_")
    if not slug:
        slug = fallback_prefix
    return slug[:40]


class FilterProject:
    """Изолированный проект СВЧ-фильтра с собственной геометрией, частотной сеткой и реестром моделей."""

    def __init__(
        self,
        *,
        filter_id: str,
        name: str,
        description: str,
        is_builtin: bool,
        created_at: str,
        topology: dict[str, Any],
        target_freq_ghz: float,
        bandwidth_mhz: float,
        f_hz: np.ndarray,
        max_deviation_mm: float,
        parameter_names: tuple[str, ...],
        base_values_mm: list[float],
        parameter_metas: list[dict[str, Any]],
        engineering_notes: str,
        project_dir: Path | None,
        models_dir: Path,
        registry: ModelRegistry,
        val_data: dict[str, Any] | None = None,
        svd_audit: dict[str, Any] | None = None,
    ) -> None:
        self.filter_id = filter_id
        self.name = name
        self.description = description
        self.is_builtin = is_builtin
        self.created_at = created_at
        self.topology = topology
        self.target_freq_ghz = float(target_freq_ghz)
        self.bandwidth_mhz = float(bandwidth_mhz)
        self.f_hz = np.asarray(f_hz, dtype=np.float64)
        self.f_ghz = (self.f_hz / 1e9).tolist()
        self.f_min_hz = float(self.f_hz[0])
        self.f_max_hz = float(self.f_hz[-1])
        self.n_frequencies = int(len(self.f_hz))
        half_bw_ghz = self.bandwidth_mhz / 2000.0
        self.passband_min_ghz = round(self.target_freq_ghz - half_bw_ghz, 6)
        self.passband_max_ghz = round(self.target_freq_ghz + half_bw_ghz, 6)
        self.max_deviation_mm = float(max_deviation_mm)
        self.parameter_names = parameter_names
        self.base_values_mm = [float(v) for v in base_values_mm]
        self.parameter_metas = parameter_metas
        self.engineering_notes = engineering_notes
        self.project_dir = project_dir
        self.models_dir = models_dir
        self.registry = registry
        self.val_data = val_data
        self.svd_audit = svd_audit
        self.http_sweep_cancel = None

    def to_spec(self) -> dict[str, Any]:
        return {
            "filter_id": self.filter_id,
            "name": self.name,
            "description": self.description,
            "is_builtin": self.is_builtin,
            "created_at": self.created_at,
            "topology": self.topology,
            "target_freq_ghz": self.target_freq_ghz,
            "bandwidth_mhz": self.bandwidth_mhz,
            "passband_min_ghz": self.passband_min_ghz,
            "passband_max_ghz": self.passband_max_ghz,
            "f_min_ghz": round(self.f_min_hz / 1e9, 6),
            "f_max_ghz": round(self.f_max_hz / 1e9, 6),
            "n_frequencies": self.n_frequencies,
            "n_parameters": len(self.parameter_names),
            "max_deviation_mm": self.max_deviation_mm,
            "engineering_notes": self.engineering_notes,
        }

    def to_summary(self) -> dict[str, Any]:
        self.registry.sync()
        models = self.registry.list_models()
        best_id = self.registry.get_best_model_id_or_none()
        best_entry = next((m for m in models if m["model_id"] == best_id), None) if best_id else None
        return {
            **self.to_spec(),
            "models_count": len(models),
            "best_model_id": best_id,
            "best_model_name": best_entry["display_name"] if best_entry else None,
            "best_r2": best_entry["val_r2"] if best_entry else None,
            "has_dataset": self.val_data is not None,
        }


class ProjectManager:
    """Управляет встроенным и пользовательскими проектами СВЧ-фильтров."""

    def __init__(
        self,
        *,
        projects_dir: Path,
        builtin_models_dir: Path,
        artifacts_dir: Path,
        fold0_dir: Path,
        max_loaded_models: int = 8,
        max_pred_cache: int = 128,
    ) -> None:
        self.projects_dir = projects_dir
        self.builtin_models_dir = builtin_models_dir
        self.artifacts_dir = artifacts_dir
        self.fold0_dir = fold0_dir
        self.max_loaded_models = max_loaded_models
        self.max_pred_cache = max_pred_cache
        self._lock = threading.Lock()
        self._projects: dict[str, FilterProject] = {}
        self._init_builtin_project()
        self._load_custom_projects()

    def _init_builtin_project(self) -> None:
        registry = ModelRegistry(
            models_dir=self.builtin_models_dir,
            max_loaded=self.max_loaded_models,
            max_pred_cache=self.max_pred_cache,
        )
        best_id = registry.get_best_model_id_or_none()
        if best_id is not None:
            best_model = registry.get_model(best_id)
            best_model.predict(ref.BASE_VALUES_MM)
            try:
                registry.get_diagnostics(best_id)
            except FileNotFoundError:
                pass
        for entry in registry.list_models():
            if entry["has_history"]:
                registry.get_history(entry["model_id"])

        svd_audit_path = self.fold0_dir / "svd_audit.json"
        svd_audit = (
            json.loads(svd_audit_path.read_text(encoding="utf-8"))
            if svd_audit_path.exists()
            else None
        )

        f_hz = np.linspace(ref.F_MIN_HZ, ref.F_MAX_HZ, ref.N_FREQUENCIES, dtype=np.float64)
        val_data: dict[str, Any] | None = None
        splits_path = self.artifacts_dir / "splits.json"
        dataset_path = self.artifacts_dir / "dataset.npz"
        val_dataset_path = self.artifacts_dir / "val_dataset.npz"
        if splits_path.exists() and dataset_path.exists():
            splits = json.loads(splits_path.read_text(encoding="utf-8"))
            val_idx = np.asarray(splits["folds"]["fold_0"]["val"], dtype=np.int64)
            with np.load(dataset_path) as ds:
                f_hz = ds["f_hz"].astype(np.float64)
                X_val = ds["X"][val_idx].astype(np.float64)
                S_val = ds["S"][val_idx]
                val_filenames = [str(x) for x in ds["filenames"][val_idx]]
            val_data = {
                "f_hz": f_hz,
                "f_ghz": (f_hz / 1e9).tolist(),
                "X": X_val,
                "S_true": S_val,
                "filenames": val_filenames,
            }
        elif val_dataset_path.exists():
            with np.load(val_dataset_path) as ds:
                f_hz = ds["f_hz"].astype(np.float64)
                X_val = ds["X"].astype(np.float64)
                S_val = ds["S"]
                val_filenames = [str(x) for x in ds["filenames"]]
            val_data = {
                "f_hz": f_hz,
                "f_ghz": (f_hz / 1e9).tolist(),
                "X": X_val,
                "S_true": S_val,
                "filenames": val_filenames,
            }

        topology = {
            "kind": "symmetric_u",
            "n_cavities": 12,
            "half_cavities": 6,
            "cross_couplings": [[2, 11], [3, 10], [4, 9], [5, 8]],
            "waveguide_w_mm": 19.05,
            "waveguide_h_mm": 9.525,
        }
        builtin = FilterProject(
            filter_id=DEFAULT_FILTER_ID,
            name="12-полостный U-образный волноводный фильтр (Ku-band)",
            description=(
                "Симметричный H-плоскостной волноводный полосовой фильтр ИФ СО РАН с четырьмя "
                "перекрёстными связями (2–11, 3–10, 4–9, 5–8), формирующими управляемые нули передачи (TZ)."
            ),
            is_builtin=True,
            created_at="2026-01-01T00:00:00Z",
            topology=topology,
            target_freq_ghz=12.73,
            bandwidth_mhz=100.0,
            f_hz=f_hz,
            max_deviation_mm=ref.MAX_DEVIATION_MM,
            parameter_names=ref.PARAMETER_NAMES,
            base_values_mm=list(ref.BASE_VALUES_MM),
            parameter_metas=_build_builtin_parameter_metas(),
            engineering_notes="WR-75 Ku-диапазон · Полоса 12.68–12.78 ГГц · Допуск ±50 мкм · 17 параметров симметрии.",
            project_dir=None,
            models_dir=self.builtin_models_dir,
            registry=registry,
            val_data=val_data,
            svd_audit=svd_audit,
        )
        self._projects[DEFAULT_FILTER_ID] = builtin

    def _load_project_dir(self, project_dir: Path) -> FilterProject | None:
        manifest_path = project_dir / "filter.json"
        if not manifest_path.is_file():
            return None
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        filter_id = str(raw["filter_id"])
        topology = raw["topology"]
        n_cavities = int(topology["n_cavities"])
        cross_couplings = topology.get("cross_couplings", [])
        target_freq_ghz = float(raw["target_freq_ghz"])
        bandwidth_mhz = float(raw["bandwidth_mhz"])
        max_dev = float(raw.get("max_deviation_mm", ref.MAX_DEVIATION_MM))
        base_override = raw.get("base_values_mm_map")

        names, base_values, metas = build_symmetric_u_parameters(
            n_cavities=n_cavities,
            cross_couplings=cross_couplings,
            target_freq_ghz=target_freq_ghz,
            max_deviation_mm=max_dev,
            base_values_override=base_override,
        )
        f_min_hz = float(raw["f_min_hz"])
        f_max_hz = float(raw["f_max_hz"])
        n_freqs = int(raw.get("n_frequencies", ref.N_FREQUENCIES))
        f_hz = np.linspace(f_min_hz, f_max_hz, n_freqs, dtype=np.float64)

        models_dir = project_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        registry = ModelRegistry(
            models_dir=models_dir,
            max_loaded=self.max_loaded_models,
            max_pred_cache=self.max_pred_cache,
        )
        return FilterProject(
            filter_id=filter_id,
            name=str(raw["name"]),
            description=str(raw.get("description", "")),
            is_builtin=False,
            created_at=str(raw.get("created_at", "")),
            topology=topology,
            target_freq_ghz=target_freq_ghz,
            bandwidth_mhz=bandwidth_mhz,
            f_hz=f_hz,
            max_deviation_mm=max_dev,
            parameter_names=names,
            base_values_mm=base_values,
            parameter_metas=metas,
            engineering_notes=str(raw.get("engineering_notes", "")),
            project_dir=project_dir,
            models_dir=models_dir,
            registry=registry,
            val_data=None,
            svd_audit=None,
        )

    def _load_custom_projects(self) -> None:
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        for child in sorted(self.projects_dir.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            try:
                proj = self._load_project_dir(child)
            except Exception as exc:
                print(f"[project_registry] Пропущен проект {child.name}: {exc}")
                continue
            if proj is not None and proj.filter_id != DEFAULT_FILTER_ID:
                self._projects[proj.filter_id] = proj

    def list_filters(self) -> list[dict[str, Any]]:
        with self._lock:
            ordered = list(self._projects.values())
        return [p.to_summary() for p in ordered]

    def get_filter(self, filter_id: str | None = None) -> FilterProject:
        fid = (filter_id or "").strip() or DEFAULT_FILTER_ID
        with self._lock:
            proj = self._projects.get(fid)
        if proj is None:
            raise KeyError(fid)
        return proj

    def create_filter(
        self,
        *,
        name: str,
        description: str = "",
        filter_type: str = "symmetric_u",
        n_cavities: int,
        cross_couplings: list[list[int]] | list[tuple[int, int]],
        target_freq_ghz: float,
        bandwidth_mhz: float,
        base_values_mm: dict[str, float] | None = None,
    ) -> FilterProject:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Укажите название СВЧ-фильтра.")
        if filter_type != "symmetric_u":
            raise ValueError(f"Неподдерживаемый тип топологии: '{filter_type}'.")
        if bandwidth_mhz <= 1.0 or bandwidth_mhz > 5000.0:
            raise ValueError("Ширина полосы должна быть в диапазоне (1, 5000] МГц.")

        half, norm_cross = validate_symmetric_u_topology(n_cavities, cross_couplings)
        names, base_list, _ = build_symmetric_u_parameters(
            n_cavities=n_cavities,
            cross_couplings=norm_cross,
            target_freq_ghz=target_freq_ghz,
            max_deviation_mm=ref.MAX_DEVIATION_MM,
            base_values_override=base_values_mm,
        )

        scale = 12.73 / float(target_freq_ghz)
        waveguide_w = round(19.05 * scale, 4)
        waveguide_h = round(waveguide_w / 2.0, 4)
        topology = {
            "kind": "symmetric_u",
            "n_cavities": int(n_cavities),
            "half_cavities": half,
            "cross_couplings": norm_cross,
            "waveguide_w_mm": waveguide_w,
            "waveguide_h_mm": waveguide_h,
        }

        f_center_hz = float(target_freq_ghz) * 1e9
        span_hz = max(float(bandwidth_mhz) * 2.05, 60.0) * 1e6
        f_min_hz = f_center_hz - span_hz / 2.0
        f_max_hz = f_center_hz + span_hz / 2.0

        cross_str = ", ".join(f"{a}–{b}" for a, b in norm_cross) if norm_cross else "без перекрёстных связей"
        notes = (
            f"Симметричный U-фильтр · {n_cavities} полостей · {len(names)} геом. параметров · "
            f"Связи: {cross_str}"
        )

        with self._lock:
            base_slug = _slugify(clean_name, f"u{n_cavities}_filter")
            candidate = base_slug
            idx = 2
            while candidate in self._projects or (self.projects_dir / candidate).exists():
                candidate = f"{base_slug}_{idx}"
                idx += 1

            project_dir = self.projects_dir / candidate
            models_dir = project_dir / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            manifest = {
                "filter_id": candidate,
                "name": clean_name,
                "description": description.strip(),
                "created_at": created_at,
                "topology": topology,
                "target_freq_ghz": round(float(target_freq_ghz), 4),
                "bandwidth_mhz": round(float(bandwidth_mhz), 2),
                "f_min_hz": f_min_hz,
                "f_max_hz": f_max_hz,
                "n_frequencies": ref.N_FREQUENCIES,
                "max_deviation_mm": ref.MAX_DEVIATION_MM,
                "base_values_mm_map": dict(zip(names, base_list)),
                "engineering_notes": notes,
            }
            tmp_path = project_dir / "filter.json.tmp"
            tmp_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_path.replace(project_dir / "filter.json")

            project = self._load_project_dir(project_dir)
            assert project is not None
            self._projects[candidate] = project
            return project

    def delete_filter(self, filter_id: str) -> None:
        with self._lock:
            proj = self._projects.get(filter_id)
            if proj is None:
                raise KeyError(filter_id)
            if proj.is_builtin:
                raise ValueError("Базовый проект фильтра из кейса нельзя удалить.")
            if proj.project_dir is not None and proj.project_dir.exists():
                shutil.rmtree(proj.project_dir)
            del self._projects[filter_id]
