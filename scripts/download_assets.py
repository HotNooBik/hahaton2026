#!/usr/bin/env python3
"""Скачивает веса суррогатных моделей и val_dataset.npz из GitHub Releases после git clone.

Не требует внешних библиотек (только стандартная библиотека Python 3).

Примеры:
    python3 scripts/download_assets.py                # все модели + валидационная выборка
    python3 scripts/download_assets.py --best-only    # быстрый старт: только лучшая модель + val-выборка
    python3 scripts/download_assets.py --weights-only # без val_dataset.npz (только 3D-симулятор)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "scripts" / "release_manifest.json"


def _format_mb(n_bytes: int) -> str:
    return f"{n_bytes / (1024 * 1024):.1f} МБ"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _download_with_progress(url: str, dest: Path, expected_size: int | None, token: str | None) -> None:
    headers = {"User-Agent": "hahaton2026-asset-downloader"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)
    tmp_path = dest.with_name(f"{dest.name}.part")
    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            total_header = resp.headers.get("Content-Length")
            total = int(total_header) if total_header and total_header.isdigit() else expected_size
            downloaded = 0
            last_pct = -1
            with tmp_path.open("wb") as out:
                while chunk := resp.read(1024 * 1024):
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total and total > 0:
                        pct = min(100, int(downloaded * 100 / total))
                        if pct != last_pct:
                            last_pct = pct
                            bar_len = 24
                            filled = int(bar_len * pct / 100)
                            bar = "#" * filled + "-" * (bar_len - filled)
                            sys.stdout.write(
                                f"\r  [{bar}] {pct:3d}% ({_format_mb(downloaded)} / {_format_mb(total)})"
                            )
                            sys.stdout.flush()
                    else:
                        sys.stdout.write(f"\r  Загружено {_format_mb(downloaded)}…")
                        sys.stdout.flush()
            sys.stdout.write("\n")
        tmp_path.replace(dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _safe_extract_tar_gz(archive_path: Path, target_dir: Path) -> int:
    root = target_dir.resolve()
    extracted = 0
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            member_path = (root / member.name).resolve()
            if not member_path.is_relative_to(root):
                raise RuntimeError(f"Небезопасный путь в архиве: {member.name}")
            member_path.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            tmp = member_path.with_name(f"{member_path.name}.tmp")
            with tmp.open("wb") as out:
                while chunk := src.read(1024 * 1024):
                    out.write(chunk)
            tmp.replace(member_path)
            extracted += 1
    return extracted


def _resolve_url(base_url: str | None, repo: str, tag: str, filename: str) -> str:
    if base_url:
        return f"{base_url.rstrip('/')}/{filename}"
    return f"https://github.com/{repo}/releases/download/{tag}/{filename}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Скачивание весов моделей и val_dataset.npz из GitHub Releases."
    )
    parser.add_argument(
        "--best-only",
        action="store_true",
        help="Быстрое демо: скачать только лучшую модель вместо всех моделей лидерборда",
    )
    parser.add_argument(
        "--weights-only",
        action="store_true",
        help="Не скачивать artifacts/val_dataset.npz (хватит для 3D-симулятора, без графиков True vs Pred)",
    )
    parser.add_argument("--repo", default=None, help="Переопределить GitHub owner/repo из манифеста")
    parser.add_argument("--tag", default=None, help="Переопределить тег релиза из манифеста")
    parser.add_argument(
        "--base-url",
        default=None,
        help="Произвольный базовый URL зеркала (вместо github.com/.../releases/download/<tag>)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST_PATH,
        help="Путь к release_manifest.json",
    )
    parser.add_argument(
        "--target-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Корневая директория проекта для распаковки",
    )
    parser.add_argument("--force", action="store_true", help="Перескачать файлы, даже если они уже есть")
    parser.add_argument("--skip-verify", action="store_true", help="Пропустить проверку контрольной суммы SHA-256")
    args = parser.parse_args()

    if not args.manifest.is_file():
        raise FileNotFoundError(
            f"Не найден манифест {args.manifest}. Убедитесь, что выполнен scripts/pack_release_assets.py."
        )

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    repo = args.repo or manifest["repo"]
    tag = args.tag or manifest["tag"]
    target_root: Path = args.target_root.resolve()
    token = os.getenv("GITHUB_TOKEN", "").strip() or None

    keys_to_fetch: list[str] = []
    if not args.weights_only:
        keys_to_fetch.append("val_dataset")
    keys_to_fetch.append("best_model" if args.best_only else "all_models")

    print(f"Репозиторий: {repo} | релиз: {tag}")
    print(f"Режим: {'только лучшая модель (--best-only)' if args.best_only else 'полный набор (все модели)'}")

    assets_map: dict = manifest["assets"]
    with tempfile.TemporaryDirectory(prefix="dl_assets_") as td:
        tmp_dir = Path(td)
        for key in keys_to_fetch:
            meta = assets_map[key]
            filename = str(meta["filename"])
            expected_sha = str(meta.get("sha256", ""))
            expected_size = int(meta.get("size_bytes", 0)) or None
            kind = str(meta["kind"])
            url = _resolve_url(args.base_url, repo, tag, filename)

            if kind == "file":
                dest_path = target_root / str(meta["target"])
                if not args.force and dest_path.is_file():
                    if args.skip_verify or (expected_sha and _sha256_file(dest_path) == expected_sha):
                        print(f"[SKIP] {dest_path.relative_to(target_root)} уже скачан и проверен.")
                        continue
                print(f"[GET] {filename} ({_format_mb(expected_size or 0)}) -> {meta['target']}")
                try:
                    _download_with_progress(url, dest_path, expected_size, token)
                except urllib.error.HTTPError as exc:
                    raise SystemExit(
                        f"\nОшибка HTTP {exc.code} при скачивании {url}.\n"
                        f"Проверьте, опубликован ли релиз '{tag}' в https://github.com/{repo}/releases "
                        "(для приватного репо передайте GITHUB_TOKEN)."
                    ) from exc
                if not args.skip_verify and expected_sha:
                    actual_sha = _sha256_file(dest_path)
                    if actual_sha != expected_sha:
                        dest_path.unlink(missing_ok=True)
                        raise SystemExit(
                            f"Контрольная сумма SHA-256 не совпала для {filename}!\n"
                            f"  Ожидалось: {expected_sha}\n  Получено:  {actual_sha}"
                        )
                print(f"  ✓ Сохранено в {dest_path.relative_to(target_root)}")
            elif kind == "tar.gz":
                dl_path = tmp_dir / filename
                print(f"[GET] {filename} ({_format_mb(expected_size or 0)}) — {meta.get('description', '')}")
                try:
                    _download_with_progress(url, dl_path, expected_size, token)
                except urllib.error.HTTPError as exc:
                    raise SystemExit(
                        f"\nОшибка HTTP {exc.code} при скачивании {url}.\n"
                        f"Проверьте, опубликован ли релиз '{tag}' в https://github.com/{repo}/releases "
                        "(для приватного репо передайте GITHUB_TOKEN)."
                    ) from exc
                if not args.skip_verify and expected_sha:
                    actual_sha = _sha256_file(dl_path)
                    if actual_sha != expected_sha:
                        raise SystemExit(
                            f"Контрольная сумма SHA-256 не совпала для {filename}!\n"
                            f"  Ожидалось: {expected_sha}\n  Получено:  {actual_sha}"
                        )
                extract_dir = target_root / str(meta.get("target", "."))
                print(f"  Распаковка {filename}…")
                count = _safe_extract_tar_gz(dl_path, extract_dir)
                print(f"  ✓ Распаковано файлов: {count}")
            else:
                raise ValueError(f"Неизвестный тип ассета: {kind}")

    print("\nГотово! Теперь можно запускать веб-приложение:")
    print("  docker compose up -d --build")
    print("  # или локально: uv run uvicorn app.main:app --host 127.0.0.1 --port 8000")


if __name__ == "__main__":
    main()
