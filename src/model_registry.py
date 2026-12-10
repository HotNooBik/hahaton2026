"""Dynamic isolated ModelRegistry for scanning, caching, and running models/<id>/."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import importlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
import types

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_interface import BaseSurrogateModel  # noqa: E402

logger = logging.getLogger(__name__)

FAVORITE_MODEL_FILENAME = ".favorite_model.json"


def _safe_pkg_name(model_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", model_id)
    return f"hackathon_models.{cleaned}"


def _evict_model_modules(model_id: str) -> None:
    pkg_name = _safe_pkg_name(model_id)
    for key in list(sys.modules.keys()):
        if key == pkg_name or key.startswith(f"{pkg_name}."):
            del sys.modules[key]


def _safe_read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Failed to parse JSON %s (maybe mid-write): %s", path, exc)
        return None


def _compute_dir_fingerprint(model_dir: Path) -> tuple[tuple[str, int, int], ...]:
    """Return sorted (rel_path, mtime_ns, size) across model_dir and 1 level of subdirs."""
    items: list[tuple[str, int, int]] = []
    try:
        entries = list(os.scandir(model_dir))
    except OSError:
        return ()

    for entry in entries:
        if entry.name.startswith(".") or entry.name == "__pycache__" or entry.name.endswith(".pyc"):
            continue
        try:
            if entry.is_file(follow_symlinks=True):
                st = entry.stat(follow_symlinks=True)
                items.append((entry.name, st.st_mtime_ns, st.st_size))
            elif entry.is_dir(follow_symlinks=True):
                try:
                    sub_entries = list(os.scandir(entry.path))
                except OSError:
                    continue
                for sub_entry in sub_entries:
                    if sub_entry.name.startswith(".") or sub_entry.name == "__pycache__" or sub_entry.name.endswith(".pyc"):
                        continue
                    try:
                        if sub_entry.is_file(follow_symlinks=True):
                            st = sub_entry.stat(follow_symlinks=True)
                            items.append((f"{entry.name}/{sub_entry.name}", st.st_mtime_ns, st.st_size))
                    except OSError:
                        continue
        except OSError:
            continue

    items.sort()
    return tuple(items)


def _short_hash(obj: object) -> str:
    payload = repr(obj).encode("utf-8", errors="replace")
    return hashlib.sha1(payload).hexdigest()[:12]


def load_model_from_dir(model_dir: Path, device: str = "auto") -> BaseSurrogateModel:
    """Dynamically import models/<id>/model.py in an isolated package namespace and call load()."""
    model_dir = Path(model_dir).resolve()
    model_py = model_dir / "model.py"
    if not model_py.exists():
        raise FileNotFoundError(f"model.py not found in {model_dir}")

    meta = _safe_read_json(model_dir / "train_meta.json") or {}
    model_id = str(meta.get("model_id", model_dir.name))

    parent_pkg = "hackathon_models"
    if parent_pkg not in sys.modules:
        root_mod = types.ModuleType(parent_pkg)
        root_mod.__path__ = [str(model_dir.parent)]
        sys.modules[parent_pkg] = root_mod

    pkg_name = _safe_pkg_name(model_id)
    _evict_model_modules(model_id)

    pkg_mod = types.ModuleType(pkg_name)
    pkg_mod.__path__ = [str(model_dir)]
    sys.modules[pkg_name] = pkg_mod

    importlib.invalidate_caches()

    full_mod_name = f"{pkg_name}.model"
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
    """Scans models/*/, auto-syncs changes, maintains leaderboard metadata, and caches models."""

    def __init__(
        self,
        models_dir: Path | str = PROJECT_ROOT / "models",
        max_loaded: int | None = None,
        max_pred_cache: int | None = None,
        min_scan_interval_sec: float = 2.0,
    ) -> None:
        self.models_dir = Path(models_dir)
        if not self.models_dir.is_absolute():
            self.models_dir = PROJECT_ROOT / self.models_dir
        self.max_loaded = max_loaded if (max_loaded is None or max_loaded > 0) else None
        self.max_pred_cache = max_pred_cache if (max_pred_cache is None or max_pred_cache > 0) else None
        self.min_scan_interval_sec = float(min_scan_interval_sec)

        self._lock = threading.RLock()
        self._dir_fingerprints: dict[str, tuple[tuple[str, int, int], ...]] = {}
        self._parsed_by_dir: dict[str, dict] = {}
        self._entries: dict[str, dict] = {}
        self._loaded: OrderedDict[str, BaseSurrogateModel] = OrderedDict()
        self._val_preds: OrderedDict[str, np.ndarray] = OrderedDict()
        self._diagnostics_cache: dict[str, dict] = {}
        self._history_cache: dict[str, list[dict] | None] = {}
        self._model_card_cache: dict[str, str | None] = {}
        self._last_scan_ts: float = 0.0
        self._version: str = ""
        self._favorite_model_id: str | None = None
        self._favorite_file_sig: tuple[bool, int, int] = (False, 0, 0)
        self.sync(force=True)

    @property
    def version(self) -> str:
        with self._lock:
            return self._version

    @staticmethod
    def _parse_model_dir(sub: Path, fp: tuple[tuple[str, int, int], ...]) -> dict:
        meta = _safe_read_json(sub / "train_meta.json") or {}
        diag = _safe_read_json(sub / "eval_diagnostics.json")
        hist_path = sub / "history.json"
        preds_path = sub / "val_predictions.npz"

        model_id = str(meta.get("model_id", sub.name))

        val_r2 = None
        val_mag_mae = None
        has_valid_diag = False
        if diag is not None and "val_r2" in diag and "val_magnitude_mae" in diag:
            try:
                val_r2 = float(diag["val_r2"])
                val_mag_mae = float(diag["val_magnitude_mae"])
                has_valid_diag = True
            except (TypeError, ValueError):
                has_valid_diag = False
                val_r2 = None
                val_mag_mae = None

        phys = diag.get("physics_checks", {}) if has_valid_diag and diag else {}
        verdict = (
            diag.get("verdict", {})
            if has_valid_diag and diag
            else {"status": "PENDING", "reason": "Не пройдена оценка evaluate_model.py"}
        )
        benchmarks = diag.get("inference_benchmarks", {}) if has_valid_diag and diag else {}

        return {
            "model_id": model_id,
            "dir_name": sub.name,
            "model_dir": str(sub),
            "version": _short_hash(fp),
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
            "is_evaluated": has_valid_diag and preds_path.exists(),
            "has_history": hist_path.exists(),
            "has_model_card": (sub / "MODEL_CARD.md").exists(),
            "val_r2": val_r2,
            "val_magnitude_mae": val_mag_mae,
            "sse_median": phys.get("sse_median"),
            "sse_p95": phys.get("sse_p95"),
            "sse_max": phys.get("sse_max"),
            "max_sigma_max": phys.get("max_sigma_max_pred"),
            "passband_edge_median_mhz": phys.get("passband_edge_median_mhz"),
            "tz_median_mismatch_mhz": phys.get("tz_median_mismatch_mhz"),
            "verdict": verdict,
            "inference_benchmarks": benchmarks,
            "is_best": False,
            "is_favorite": False,
        }

    def _favorite_path(self) -> Path:
        return self.models_dir / FAVORITE_MODEL_FILENAME

    def _read_favorite_file(self) -> tuple[str | None, tuple[bool, int, int]]:
        fav_path = self._favorite_path()
        try:
            st = fav_path.stat()
        except OSError:
            return None, (False, 0, 0)
        sig = (True, st.st_mtime_ns, st.st_size)
        data = _safe_read_json(fav_path)
        if not data:
            return None, sig
        raw_id = data.get("model_id")
        if isinstance(raw_id, str) and raw_id.strip():
            return raw_id.strip(), sig
        return None, sig

    def _apply_best_flags_locked(self) -> None:
        active_fav = self._favorite_model_id if self._favorite_model_id in self._entries else None
        r2_best_id: str | None = None
        for mid, entry in self._entries.items():
            if entry["is_evaluated"]:
                r2_best_id = mid
                break
        if r2_best_id is None and self._entries:
            r2_best_id = next(iter(self._entries))

        effective_best_id = active_fav if active_fav is not None else r2_best_id
        for mid, item in self._entries.items():
            item["is_favorite"] = mid == active_fav
            item["is_best"] = mid == effective_best_id

        self._version = _short_hash((sorted(self._dir_fingerprints.items()), active_fav))

    def sync(self, force: bool = False) -> bool:
        """Incrementally rescan models/ if min_scan_interval_sec elapsed or force=True.

        Returns True if the registry state changed (models added/updated/removed or forced).
        """
        with self._lock:
            now = time.monotonic()
            if not force and self._last_scan_ts > 0.0 and (now - self._last_scan_ts) < self.min_scan_interval_sec:
                return False

            fav_id, fav_sig = self._read_favorite_file()

            if not self.models_dir.exists():
                had_entries = bool(self._entries or self._dir_fingerprints)
                self._entries.clear()
                self._loaded.clear()
                self._val_preds.clear()
                self._diagnostics_cache.clear()
                self._history_cache.clear()
                self._model_card_cache.clear()
                self._dir_fingerprints.clear()
                self._parsed_by_dir.clear()
                self._favorite_model_id = fav_id
                self._favorite_file_sig = fav_sig
                self._version = _short_hash(((), None))
                self._last_scan_ts = now
                return had_entries or force

            current_dirs: dict[str, Path] = {}
            try:
                subdirs = sorted(self.models_dir.iterdir())
            except OSError:
                return False

            for sub in subdirs:
                if not sub.is_dir() or sub.name.startswith("_") or sub.name.startswith("."):
                    continue
                if not (sub / "model.py").is_file():
                    continue
                current_dirs[sub.name] = sub

            new_fingerprints: dict[str, tuple[tuple[str, int, int], ...]] = {
                dir_name: _compute_dir_fingerprint(sub)
                for dir_name, sub in current_dirs.items()
            }

            if not force and new_fingerprints == self._dir_fingerprints:
                if fav_sig == self._favorite_file_sig:
                    self._last_scan_ts = now
                    return False
                self._favorite_model_id = fav_id
                self._favorite_file_sig = fav_sig
                self._apply_best_flags_locked()
                self._last_scan_ts = time.monotonic()
                return True

            old_names = set(self._dir_fingerprints.keys())
            new_names = set(new_fingerprints.keys())
            removed_dirs = old_names - new_names
            added_dirs = new_names - old_names
            changed_dirs = {
                name
                for name in (old_names & new_names)
                if new_fingerprints[name] != self._dir_fingerprints[name]
            }

            evict_dirs = old_names if force else (removed_dirs | changed_dirs)
            for dir_name in evict_dirs:
                old_entry = self._parsed_by_dir.get(dir_name)
                if old_entry is not None:
                    old_mid = old_entry["model_id"]
                    self._loaded.pop(old_mid, None)
                    self._val_preds.pop(old_mid, None)
                    self._diagnostics_cache.pop(old_mid, None)
                    self._history_cache.pop(old_mid, None)
                    self._model_card_cache.pop(old_mid, None)
                    _evict_model_modules(old_mid)
                if dir_name in removed_dirs:
                    self._parsed_by_dir.pop(dir_name, None)

            parse_targets = new_names if force else (added_dirs | changed_dirs)
            for dir_name in sorted(parse_targets):
                self._parsed_by_dir[dir_name] = self._parse_model_dir(
                    current_dirs[dir_name],
                    new_fingerprints[dir_name],
                )

            raw_entries = [dict(self._parsed_by_dir[name]) for name in sorted(new_names)]
            raw_entries.sort(
                key=lambda e: (
                    1 if e["is_evaluated"] and e["val_r2"] is not None else 0,
                    e["val_r2"] if e["val_r2"] is not None else -1e9,
                ),
                reverse=True,
            )

            self._entries = {item["model_id"]: item for item in raw_entries}
            self._favorite_model_id = fav_id
            self._favorite_file_sig = fav_sig
            self._dir_fingerprints = new_fingerprints
            self._apply_best_flags_locked()
            self._last_scan_ts = time.monotonic()

            if added_dirs or changed_dirs or removed_dirs:
                logger.info(
                    "ModelRegistry synced (version=%s): added=%s changed=%s removed=%s total=%d",
                    self._version,
                    sorted(added_dirs),
                    sorted(changed_dirs),
                    sorted(removed_dirs),
                    len(self._entries),
                )
            return True

    def reload(self) -> list[dict]:
        """Force full rescan of models/ directory and clear cached instances."""
        with self._lock:
            self.sync(force=True)
            return self.list_models()

    def list_models(self) -> list[dict]:
        with self._lock:
            return [dict(v) for v in self._entries.values()]

    def has_model(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._entries

    def get_entry(self, model_id: str) -> dict:
        with self._lock:
            if model_id not in self._entries:
                raise KeyError(f"Unknown model_id: {model_id}")
            return dict(self._entries[model_id])

    def get_best_model_id_or_none(self) -> str | None:
        with self._lock:
            if not self._entries:
                return None
            for mid, entry in self._entries.items():
                if entry["is_best"]:
                    return mid
            return next(iter(self._entries))

    def get_best_model_id(self) -> str:
        mid = self.get_best_model_id_or_none()
        if mid is None:
            raise RuntimeError(f"No models found in {self.models_dir}")
        return mid

    def get_favorite_model_id(self) -> str | None:
        with self._lock:
            if self._favorite_model_id and self._favorite_model_id in self._entries:
                return self._favorite_model_id
            return None

    def set_favorite_model_id(self, model_id: str | None) -> str | None:
        with self._lock:
            normalized = model_id.strip() if isinstance(model_id, str) and model_id.strip() else None
            if normalized is not None and normalized not in self._entries:
                self.sync(force=True)
                if normalized not in self._entries:
                    raise KeyError(f"Unknown model_id: {normalized}")

            fav_path = self._favorite_path()
            if normalized is None:
                fav_path.unlink(missing_ok=True)
            else:
                self.models_dir.mkdir(parents=True, exist_ok=True)
                tmp_path = fav_path.with_name(f"{FAVORITE_MODEL_FILENAME}.tmp")
                tmp_path.write_text(
                    json.dumps({"model_id": normalized}, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                os.replace(tmp_path, fav_path)

            fav_id, fav_sig = self._read_favorite_file()
            self._favorite_model_id = fav_id
            self._favorite_file_sig = fav_sig
            self._apply_best_flags_locked()
            self._last_scan_ts = time.monotonic()
            return self.get_favorite_model_id()

    def is_model_loaded(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._loaded

    def warmup_model(
        self,
        model_id: str | None = None,
        sample_x: np.ndarray | list[float] | None = None,
    ) -> tuple[str, bool, float]:
        """Load model into memory (if not cached) and optionally run 1 warmup forward pass."""
        t0 = time.perf_counter()
        with self._lock:
            mid = model_id or self.get_best_model_id()
            was_loaded = mid in self._loaded
        model = self.get_model(mid)
        if not was_loaded and sample_x is not None:
            model.predict(sample_x)
            if model.device == "cuda":
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                except ImportError:
                    pass
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return mid, was_loaded, elapsed_ms

    def get_model(self, model_id: str | None = None, device: str = "auto") -> BaseSurrogateModel:
        with self._lock:
            mid = model_id or self.get_best_model_id()
            entry = self.get_entry(mid)
            if mid in self._loaded:
                self._loaded.move_to_end(mid)
                return self._loaded[mid]

            model = load_model_from_dir(Path(entry["model_dir"]), device=device)
            self._loaded[mid] = model
            if self.max_loaded is not None:
                while len(self._loaded) > self.max_loaded:
                    self._loaded.popitem(last=False)
            return model

    def get_diagnostics(self, model_id: str | None = None) -> dict:
        with self._lock:
            mid = model_id or self.get_best_model_id()
            if mid in self._diagnostics_cache:
                return self._diagnostics_cache[mid]
            entry = self.get_entry(mid)
            entry_ver = entry.get("version")
            diag_path = Path(entry["model_dir"]) / "eval_diagnostics.json"

        if not diag_path.exists():
            raise FileNotFoundError(f"eval_diagnostics.json missing for model '{mid}'. Run src/evaluate_model.py.")
        diag = _safe_read_json(diag_path)
        if diag is None:
            raise FileNotFoundError(f"eval_diagnostics.json unreadable for model '{mid}'.")

        with self._lock:
            cur_entry = self._entries.get(mid)
            if cur_entry is not None and cur_entry.get("version") == entry_ver:
                self._diagnostics_cache[mid] = diag
            return diag

    def get_history(self, model_id: str | None = None) -> list[dict] | None:
        with self._lock:
            mid = model_id or self.get_best_model_id()
            if mid in self._history_cache:
                return self._history_cache[mid]
            entry = self.get_entry(mid)
            entry_ver = entry.get("version")
            hist_path = Path(entry["model_dir"]) / "history.json"

        if not hist_path.exists():
            parsed: list[dict] | None = None
        else:
            try:
                data = json.loads(hist_path.read_text(encoding="utf-8"))
                parsed = data if isinstance(data, list) else None
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                logger.warning("Failed to parse history.json for '%s': %s", mid, exc)
                return None

        with self._lock:
            cur_entry = self._entries.get(mid)
            if cur_entry is not None and cur_entry.get("version") == entry_ver:
                self._history_cache[mid] = parsed
            return parsed

    def get_model_card(self, model_id: str | None = None) -> str | None:
        with self._lock:
            mid = model_id or self.get_best_model_id()
            if mid in self._model_card_cache:
                return self._model_card_cache[mid]
            entry = self.get_entry(mid)
            entry_ver = entry.get("version")
            card_path = Path(entry["model_dir"]) / "MODEL_CARD.md"

        if not card_path.exists():
            text: str | None = None
        else:
            try:
                text = card_path.read_text(encoding="utf-8")
            except OSError:
                return None

        with self._lock:
            cur_entry = self._entries.get(mid)
            if cur_entry is not None and cur_entry.get("version") == entry_ver:
                self._model_card_cache[mid] = text
            return text

    def get_val_predictions(self, model_id: str | None = None) -> np.ndarray:
        with self._lock:
            mid = model_id or self.get_best_model_id()
            if mid in self._val_preds:
                self._val_preds.move_to_end(mid)
                return self._val_preds[mid]
            entry = self.get_entry(mid)
            entry_ver = entry.get("version")
            preds_path = Path(entry["model_dir"]) / "val_predictions.npz"

        if not preds_path.exists():
            raise FileNotFoundError(f"val_predictions.npz missing for model '{mid}'. Run src/evaluate_model.py.")
        with np.load(preds_path) as vp:
            s_pred = vp["S_pred"].astype(np.complex64, copy=True)

        with self._lock:
            cur_entry = self._entries.get(mid)
            if cur_entry is not None and cur_entry.get("version") == entry_ver:
                if mid in self._val_preds:
                    self._val_preds.move_to_end(mid)
                    return self._val_preds[mid]
                self._val_preds[mid] = s_pred
                if self.max_pred_cache is not None:
                    while len(self._val_preds) > self.max_pred_cache:
                        self._val_preds.popitem(last=False)
            return s_pred
