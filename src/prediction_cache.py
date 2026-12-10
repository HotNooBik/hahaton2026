"""Потокобезопасный серверный LRU-кеш результатов предсказания S-параметров."""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Sequence

CacheKey = tuple[str, str, bool, tuple[int, ...]]
_METADATA_OVERHEAD_BYTES = 3072


def make_params_key(vec: Sequence[float]) -> tuple[int, ...]:
    """Квантует вектор геометрии в целые нанометры для устойчивого хеширования."""
    return tuple(round(float(v) * 1_000_000) for v in vec)


class PredictionCache:
    """LRU-кеш сериализованных бинарных ответов `(meta_dict, payload_bytes)` с ограничением по памяти и числу записей."""

    def __init__(self, max_entries: int | None = None, *, max_bytes: int | None = None) -> None:
        self._max_entries = max(1, int(max_entries)) if max_entries is not None else None
        if max_bytes is None and self._max_entries is None:
            self._max_bytes: int | None = 2048 * 1024 * 1024
        else:
            self._max_bytes = max(1, int(max_bytes)) if max_bytes is not None else None
        self._entries: OrderedDict[CacheKey, tuple[dict[str, object], bytes, int]] = OrderedDict()
        self._current_bytes = 0
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _estimate_entry_bytes(payload_bytes: bytes) -> int:
        return len(payload_bytes) + _METADATA_OVERHEAD_BYTES

    def _evict_if_needed(self) -> None:
        while self._entries:
            over_entries = self._max_entries is not None and len(self._entries) > self._max_entries
            over_bytes = (
                self._max_bytes is not None and self._current_bytes > self._max_bytes and len(self._entries) > 1
            )
            if not over_entries and not over_bytes:
                break
            _, (_, _, evicted_bytes) = self._entries.popitem(last=False)
            self._current_bytes = max(0, self._current_bytes - evicted_bytes)

    def get(self, key: CacheKey) -> tuple[dict[str, object], bytes] | None:
        with self._lock:
            val = self._entries.get(key)
            if val is None:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return val[0], val[1]

    def has(self, key: CacheKey) -> bool:
        with self._lock:
            return key in self._entries

    def put(self, key: CacheKey, value: tuple[dict[str, object], bytes]) -> None:
        meta, payload_bytes = value
        entry_bytes = self._estimate_entry_bytes(payload_bytes)
        with self._lock:
            prev = self._entries.get(key)
            if prev is not None:
                self._current_bytes = max(0, self._current_bytes - prev[2])
            self._entries[key] = (meta, payload_bytes, entry_bytes)
            self._current_bytes += entry_bytes
            self._entries.move_to_end(key)
            self._evict_if_needed()

    def put_many(self, items: Sequence[tuple[CacheKey, tuple[dict[str, object], bytes]]]) -> int:
        inserted = 0
        with self._lock:
            for key, (meta, payload_bytes) in items:
                entry_bytes = self._estimate_entry_bytes(payload_bytes)
                prev = self._entries.get(key)
                if prev is None:
                    inserted += 1
                else:
                    self._current_bytes = max(0, self._current_bytes - prev[2])
                self._entries[key] = (meta, payload_bytes, entry_bytes)
                self._current_bytes += entry_bytes
                self._entries.move_to_end(key)
            self._evict_if_needed()
        return inserted

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._current_bytes = 0

    def delete_prefix(self, prefix: str) -> int:
        with self._lock:
            to_delete = [key for key in self._entries if key[0].startswith(prefix)]
            for key in to_delete:
                _, _, entry_bytes = self._entries.pop(key)
                self._current_bytes = max(0, self._current_bytes - entry_bytes)
            return len(to_delete)

    def stats(self) -> dict[str, int | float | None]:
        with self._lock:
            return {
                "size": len(self._entries),
                "max_entries": self._max_entries,
                "used_mb": round(self._current_bytes / (1024 * 1024), 2),
                "max_mb": round(self._max_bytes / (1024 * 1024), 1) if self._max_bytes is not None else None,
                "hits": self._hits,
                "misses": self._misses,
            }
