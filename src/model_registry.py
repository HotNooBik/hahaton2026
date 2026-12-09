"""Dynamic isolated ModelRegistry for scanning, caching, and running models/<id>/."""

from __future__ import annotations

from collections import OrderedDict
import importlib.util
import json
from pathlib import Path
import re
import sys
import types

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_interface import BaseSurrogateModel  # noqa: E402


def _safe_pkg_name(model_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", model_id)
    return f"hackathon_models.{cleaned}"


def load_model_from_dir(model_dir: Path, device: str = "auto") -> BaseSurrogateModel:
    """Dynamically import models/<id>/model.py in an isolated package namespace and call load()."""
    model_dir = Path(model_dir).resolve()
    model_py = model_dir / "model.py"
    if not model_py.exists():
        raise FileNotFoundError(f"model.py not found in {model_dir}")

    meta_path = model_dir / "train_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    model_id = str(meta.get("model_id", model_dir.name))

    parent_pkg = "hackathon_models"
    if parent_pkg not in sys.modules:
        root_mod = types.ModuleType(parent_pkg)
        root_mod.__path__ = [str(model_dir.parent)]
        sys.modules[parent_pkg] = root_mod

    pkg_name = _safe_pkg_name(model_id)
    pkg_mod = types.ModuleType(pkg_name)
    pkg_mod.__path__ = [str(model_dir)]
    sys.modules[pkg_name] = pkg_mod

    full_mod_name = f"{pkg_name}.model"
    # Remove cached sub-modules from previous reload of same model_id
    for key in list(sys.modules.keys()):
        if key == full_mod_name or key.startswith(f"{pkg_name}."):
            del sys.modules[key]

    spec = importlib.util.spec_from_file_location(
        full_mod_name,
        model_py,
        submodule_search_locations=[str(model_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {model_py}")

    module = importlib.util.module_from_spec(spec)
    module.__package__ = pkg_name
    sys.modules[full_mod_name] = module
    spec.loader.exec_module(module)

    model_cls = getattr(module, "Model", None)
    if model_cls is None:
        raise AttributeError(f"{model_py} must define class 'Model(BaseSurrogateModel)'")
    instance = model_cls()
    if not isinstance(instance, BaseSurrogateModel):
        raise TypeError(f"{model_py}: Model must inherit from BaseSurrogateModel")

    instance.model_id = model_id
    instance.display_name = str(meta.get("display_name", model_id))
    instance.author = str(meta.get("author", instance.author))
    instance.model_type = str(meta.get("model_type", instance.model_type))
    instance.architecture = str(meta.get("architecture", instance.architecture))
    instance.load(model_dir, device=device)
    instance.is_loaded = True
    return instance


class ModelRegistry:
    """Scans models/*/, maintains leaderboard metadata, and caches loaded model instances."""

    def __init__(
        self,
        models_dir: Path | str = PROJECT_ROOT / "models",
        max_loaded: int = 4,
        max_pred_cache: int = 3,
    ) -> None:
        self.models_dir = Path(models_dir)
        if not self.models_dir.is_absolute():
            self.models_dir = PROJECT_ROOT / self.models_dir
        self.max_loaded = max_loaded
        self.max_pred_cache = max_pred_cache
        self._entries: dict[str, dict] = {}
        self._loaded: OrderedDict[str, BaseSurrogateModel] = OrderedDict()
        self._val_preds: OrderedDict[str, np.ndarray] = OrderedDict()
        self.reload()

    def reload(self) -> list[dict]:
        """Rescan models/ directory and clear cached instances."""
        self._entries.clear()
        self._loaded.clear()
        self._val_preds.clear()

        if not self.models_dir.exists():
            return []

        raw_entries: list[dict] = []
        for sub in sorted(self.models_dir.iterdir()):
            if not sub.is_dir() or sub.name.startswith("_") or sub.name.startswith("."):
                continue
            if not (sub / "model.py").exists():
                continue

            meta_path = sub / "train_meta.json"
            diag_path = sub / "eval_diagnostics.json"
            hist_path = sub / "history.json"
            preds_path = sub / "val_predictions.npz"

            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else None

            model_id = str(meta.get("model_id", sub.name))
            phys = diag.get("physics_checks", {}) if diag else {}
            verdict = diag.get("verdict", {}) if diag else {"status": "PENDING", "reason": "Не пройдена оценка evaluate_model.py"}
            benchmarks = diag.get("inference_benchmarks", {}) if diag else {}

            entry = {
                "model_id": model_id,
                "dir_name": sub.name,
                "model_dir": str(sub),
                "display_name": str(meta.get("display_name", model_id)),
                "author": str(meta.get("author", "unknown")),
                "model_type": str(meta.get("model_type", "neural")),
                "architecture": str(meta.get("architecture", "custom")),
                "description": str(meta.get("description", "")),
                "fold": str(meta.get("fold", "fold_0")),
                "seed": meta.get("seed", 42),
                "n_params": meta.get("n_params"),
                "train_time_sec": meta.get("train_time_sec"),
                "created_at": meta.get("created_at"),
                "hardware": meta.get("hardware", {}),
                "extra": meta.get("extra", {}),
                "is_evaluated": diag is not None and preds_path.exists(),
                "has_history": hist_path.exists(),
                "has_model_card": (sub / "MODEL_CARD.md").exists(),
                "val_r2": None if diag is None else float(diag["val_r2"]),
                "val_magnitude_mae": None if diag is None else float(diag["val_magnitude_mae"]),
                "sse_median": phys.get("sse_median"),
                "sse_p95": phys.get("sse_p95"),
                "sse_max": phys.get("sse_max"),
                "max_sigma_max": phys.get("max_sigma_max_pred"),
                "passband_edge_median_mhz": phys.get("passband_edge_median_mhz"),
                "tz_median_mismatch_mhz": phys.get("tz_median_mismatch_mhz"),
                "verdict": verdict,
                "inference_benchmarks": benchmarks,
                "is_best": False,
            }
            raw_entries.append(entry)

        # Sort evaluated models first by descending val_r2
        raw_entries.sort(
            key=lambda e: (1 if e["is_evaluated"] and e["val_r2"] is not None else 0, e["val_r2"] if e["val_r2"] is not None else -1e9),
            reverse=True,
        )
        for item in raw_entries:
            if item["is_evaluated"]:
                item["is_best"] = True
                break

        for item in raw_entries:
            self._entries[item["model_id"]] = item
        return self.list_models()

    def list_models(self) -> list[dict]:
        return [dict(v) for v in self._entries.values()]

    def has_model(self, model_id: str) -> bool:
        return model_id in self._entries

    def get_entry(self, model_id: str) -> dict:
        if model_id not in self._entries:
            raise KeyError(f"Unknown model_id: {model_id}")
        return self._entries[model_id]

    def get_best_model_id(self) -> str:
        if not self._entries:
            raise RuntimeError(f"No models found in {self.models_dir}")
        for mid, entry in self._entries.items():
            if entry["is_best"]:
                return mid
        return next(iter(self._entries))

    def get_model(self, model_id: str | None = None, device: str = "auto") -> BaseSurrogateModel:
        mid = model_id or self.get_best_model_id()
        entry = self.get_entry(mid)
        if mid in self._loaded:
            self._loaded.move_to_end(mid)
            return self._loaded[mid]

        model = load_model_from_dir(Path(entry["model_dir"]), device=device)
        self._loaded[mid] = model
        while len(self._loaded) > self.max_loaded:
            self._loaded.popitem(last=False)
        return model

    def get_diagnostics(self, model_id: str | None = None) -> dict:
        mid = model_id or self.get_best_model_id()
        entry = self.get_entry(mid)
        diag_path = Path(entry["model_dir"]) / "eval_diagnostics.json"
        if not diag_path.exists():
            raise FileNotFoundError(f"eval_diagnostics.json missing for model '{mid}'. Run src/evaluate_model.py.")
        return json.loads(diag_path.read_text(encoding="utf-8"))

    def get_history(self, model_id: str | None = None) -> list[dict] | None:
        mid = model_id or self.get_best_model_id()
        entry = self.get_entry(mid)
        hist_path = Path(entry["model_dir"]) / "history.json"
        if not hist_path.exists():
            return None
        return json.loads(hist_path.read_text(encoding="utf-8"))

    def get_model_card(self, model_id: str | None = None) -> str | None:
        mid = model_id or self.get_best_model_id()
        entry = self.get_entry(mid)
        card_path = Path(entry["model_dir"]) / "MODEL_CARD.md"
        if not card_path.exists():
            return None
        return card_path.read_text(encoding="utf-8")

    def get_val_predictions(self, model_id: str | None = None) -> np.ndarray:
        mid = model_id or self.get_best_model_id()
        entry = self.get_entry(mid)
        if mid in self._val_preds:
            self._val_preds.move_to_end(mid)
            return self._val_preds[mid]
        preds_path = Path(entry["model_dir"]) / "val_predictions.npz"
        if not preds_path.exists():
            raise FileNotFoundError(f"val_predictions.npz missing for model '{mid}'. Run src/evaluate_model.py.")
        with np.load(preds_path) as vp:
            s_pred = vp["S_pred"].copy()
        self._val_preds[mid] = s_pred
        while len(self._val_preds) > self.max_pred_cache:
            self._val_preds.popitem(last=False)
        return s_pred
