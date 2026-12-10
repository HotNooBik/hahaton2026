"""Упаковывает веса моделей и компактный val_dataset.npz в release_assets/ для GitHub Releases.

Использование:
    ./.venv/bin/python scripts/pack_release_assets.py
    ./.venv/bin/python scripts/pack_release_assets.py --tag v1.0-assets
    GITHUB_TOKEN=ghp_... ./.venv/bin/python scripts/pack_release_assets.py --upload
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_registry import ModelRegistry  # noqa: E402

BINARY_SUFFIXES = {
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".cbm",
    ".pkl",
    ".joblib",
    ".safetensors",
    ".npz",
    ".npy",
    ".h5",
    ".bin",
}

DEFAULT_REPO = "HotNooBik/hahaton2026"
DEFAULT_TAG = "v1.0-assets"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _format_mb(n_bytes: int) -> str:
    return f"{n_bytes / (1024 * 1024):.1f} МБ"


def _collect_model_binary_files(model_dir: Path) -> list[Path]:
    files: list[Path] = []
    for p in sorted(model_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in BINARY_SUFFIXES:
            files.append(p)
    return files


def _build_val_dataset(artifacts_dir: Path, out_path: Path) -> int:
    splits_path = artifacts_dir / "splits.json"
    dataset_path = artifacts_dir / "dataset.npz"
    if not splits_path.is_file() or not dataset_path.is_file():
        raise FileNotFoundError(
            f"Не найдены {splits_path} или {dataset_path}. Сначала выполните подготовку датасета."
        )

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    val_idx = np.asarray(splits["folds"]["fold_0"]["val"], dtype=np.int64)

    with np.load(dataset_path) as ds:
        f_hz = ds["f_hz"].astype(np.float64)
        X_val = ds["X"][val_idx].astype(np.float64)
        S_val = ds["S"][val_idx].astype(np.complex64)
        val_filenames = np.asarray([str(x) for x in ds["filenames"][val_idx]], dtype=str)

    tmp = out_path.with_name(f"{out_path.stem}.tmp.npz")
    np.savez_compressed(tmp, f_hz=f_hz, X=X_val, S=S_val, filenames=val_filenames)
    tmp.replace(out_path)
    return int(len(val_idx))


def _add_model_files_to_tar(
    tf: tarfile.TarFile,
    model_dir: Path,
    tmp_dir: Path,
    *,
    downcast_val_preds: bool = True,
) -> int:
    added = 0
    for file_path in _collect_model_binary_files(model_dir):
        arcname = str(file_path.relative_to(PROJECT_ROOT).as_posix())
        if downcast_val_preds and file_path.name == "val_predictions.npz":
            with np.load(file_path) as vp:
                s_pred = vp["S_pred"]
                if s_pred.dtype != np.complex64:
                    conv_path = tmp_dir / f"{model_dir.name}_val_predictions.npz"
                    save_kwargs = {"S_pred": s_pred.astype(np.complex64)}
                    for key in vp.files:
                        if key != "S_pred":
                            save_kwargs[key] = vp[key]
                    np.savez_compressed(conv_path, **save_kwargs)
                    tf.add(conv_path, arcname=arcname)
                    conv_path.unlink(missing_ok=True)
                    added += 1
                    continue
        tf.add(file_path, arcname=arcname)
        added += 1
    return added


def _pack_models_tar(
    model_dirs: list[Path],
    out_tar: Path,
    *,
    downcast_val_preds: bool = True,
) -> int:
    tmp_tar = out_tar.with_name(f"{out_tar.name}.tmp")
    total_files = 0
    with tempfile.TemporaryDirectory(prefix="pack_rel_") as td:
        tmp_dir = Path(td)
        with tarfile.open(tmp_tar, "w:gz", compresslevel=6) as tf:
            for mdir in model_dirs:
                total_files += _add_model_files_to_tar(
                    tf, mdir, tmp_dir, downcast_val_preds=downcast_val_preds
                )
    tmp_tar.replace(out_tar)
    return total_files


def _github_api_json(url: str, token: str, *, method: str = "GET", payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "hahaton2026-release-packer",
            **({"Content-Type": "application/json"} if data is not None else {}),
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _upload_to_github_release(repo: str, tag: str, asset_paths: list[Path], token: str) -> None:
    api_base = f"https://api.github.com/repos/{repo}/releases"
    try:
        release = _github_api_json(f"{api_base}/tags/{urllib.parse.quote(tag)}", token)
        print(f"[GitHub] Найден существующий релиз {tag}: {release['html_url']}")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        release = _github_api_json(
            api_base,
            token,
            method="POST",
            payload={
                "tag_name": tag,
                "name": f"Demo Model Weights & Val Dataset ({tag})",
                "body": (
                    "Бинарные веса суррогатных моделей и компактная валидационная выборка (`fold_0 val`) "
                    "для запуска веб-приложения командой `python3 scripts/download_assets.py`."
                ),
                "draft": False,
                "prerelease": False,
            },
        )
        print(f"[GitHub] Создан релиз {tag}: {release['html_url']}")

    existing_assets = {a["name"]: a["id"] for a in release.get("assets", [])}
    upload_url_template = str(release["upload_url"]).split("{", 1)[0]

    for path in asset_paths:
        if path.name in existing_assets:
            del_url = f"https://api.github.com/repos/{repo}/releases/assets/{existing_assets[path.name]}"
            req_del = urllib.request.Request(
                del_url,
                method="DELETE",
                headers={
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {token}",
                    "User-Agent": "hahaton2026-release-packer",
                },
            )
            urllib.request.urlopen(req_del, timeout=60).close()

        print(f"[GitHub] Загрузка {path.name} ({_format_mb(path.stat().st_size)})…")
        upload_url = f"{upload_url_template}?name={urllib.parse.quote(path.name)}"
        file_size = path.stat().st_size
        with path.open("rb") as f_in:
            req_up = urllib.request.Request(
                upload_url,
                data=f_in,
                method="POST",
                headers={
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(file_size),
                    "User-Agent": "hahaton2026-release-packer",
                },
            )
            with urllib.request.urlopen(req_up, timeout=600) as resp:
                info = json.loads(resp.read().decode("utf-8"))
                print(f"  ✓ {info['browser_download_url']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Упаковка весов и val-датасета для GitHub Releases")
    parser.add_argument("--repo", default=DEFAULT_REPO, help=f"GitHub owner/repo (по умолчанию {DEFAULT_REPO})")
    parser.add_argument("--tag", default=DEFAULT_TAG, help=f"Тег релиза (по умолчанию {DEFAULT_TAG})")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "release_assets",
        help="Папка для выходных файлов (игнорируется git)",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Автоматически создать релиз и загрузить файлы на GitHub (требуется переменная GITHUB_TOKEN)",
    )
    parser.add_argument(
        "--upload-only",
        action="store_true",
        help="Загрузить уже собранные файлы из --out-dir без повторной упаковки (требуется GITHUB_TOKEN)",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    val_ds_out = out_dir / "val_dataset.npz"
    best_tar_out = out_dir / "best_model_weights.tar.gz"
    all_tar_out = out_dir / "all_models_bundle.tar.gz"

    if args.upload_only:
        token = os.getenv("GITHUB_TOKEN", "").strip()
        if not token:
            raise RuntimeError("Для --upload-only задайте переменную окружения GITHUB_TOKEN.")
        missing = [p for p in (val_ds_out, best_tar_out, all_tar_out) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "Отсутствуют собранные файлы в release_assets/: " + ", ".join(p.name for p in missing)
            )
        _upload_to_github_release(args.repo, args.tag, [val_ds_out, best_tar_out, all_tar_out], token)
        return

    models_dir = PROJECT_ROOT / "models"
    artifacts_dir = PROJECT_ROOT / "artifacts"

    registry = ModelRegistry(models_dir=models_dir)
    entries = registry.list_models()
    if not entries:
        raise RuntimeError(f"В {models_dir} не найдено ни одной модели.")

    best_id = registry.get_best_model_id()
    all_model_dirs = [Path(e["model_dir"]) for e in entries]
    best_model_dir = Path(registry.get_entry(best_id)["model_dir"])

    print(f"Найдено моделей: {len(all_model_dirs)} | лучшая по умолчанию: {best_id}")

    print("1/3 Сборка компактного artifacts/val_dataset.npz (fold_0 val, complex64)…")
    n_val = _build_val_dataset(artifacts_dir, val_ds_out)
    print(f"  ✓ {val_ds_out.name}: {n_val} примеров, {_format_mb(val_ds_out.stat().st_size)}")

    print(f"2/3 Упаковка лучшей модели ({best_id}) -> {best_tar_out.name}…")
    n_best_files = _pack_models_tar([best_model_dir], best_tar_out, downcast_val_preds=True)
    print(f"  ✓ {best_tar_out.name}: {n_best_files} файлов, {_format_mb(best_tar_out.stat().st_size)}")

    print(f"3/3 Упаковка всех {len(all_model_dirs)} моделей -> {all_tar_out.name}…")
    n_all_files = _pack_models_tar(all_model_dirs, all_tar_out, downcast_val_preds=True)
    print(f"  ✓ {all_tar_out.name}: {n_all_files} файлов, {_format_mb(all_tar_out.stat().st_size)}")

    max_gh_bytes = 2 * 1024 * 1024 * 1024
    for p in (val_ds_out, best_tar_out, all_tar_out):
        if p.stat().st_size >= max_gh_bytes:
            raise RuntimeError(f"Файл {p.name} превышает лимит GitHub Releases (2 ГБ)!")

    manifest = {
        "repo": args.repo,
        "tag": args.tag,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "best_model_id": best_id,
        "models_included": [e["model_id"] for e in entries],
        "assets": {
            "val_dataset": {
                "filename": val_ds_out.name,
                "kind": "file",
                "target": "artifacts/val_dataset.npz",
                "size_bytes": val_ds_out.stat().st_size,
                "sha256": _sha256_file(val_ds_out),
                "description": f"Валидационная выборка fold_0 val ({n_val} примеров) для страницы результатов",
            },
            "best_model": {
                "filename": best_tar_out.name,
                "kind": "tar.gz",
                "target": ".",
                "size_bytes": best_tar_out.stat().st_size,
                "sha256": _sha256_file(best_tar_out),
                "description": f"Веса и предсказания лучшей модели ({best_id}) для быстрого демо (--best-only)",
            },
            "all_models": {
                "filename": all_tar_out.name,
                "kind": "tar.gz",
                "target": ".",
                "size_bytes": all_tar_out.stat().st_size,
                "sha256": _sha256_file(all_tar_out),
                "description": f"Веса и предсказания всех {len(all_model_dirs)} суррогатных моделей лидерборда",
            },
        },
    }

    manifest_repo_path = PROJECT_ROOT / "scripts" / "release_manifest.json"
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    manifest_repo_path.write_text(manifest_text, encoding="utf-8")
    (out_dir / "release_manifest.json").write_text(manifest_text, encoding="utf-8")
    print(f"\nМанифест записан в {manifest_repo_path.relative_to(PROJECT_ROOT)} (добавьте его в git!).")

    if args.upload:
        token = os.getenv("GITHUB_TOKEN", "").strip()
        if not token:
            raise RuntimeError("Для --upload задайте переменную окружения GITHUB_TOKEN (Personal Access Token).")
        _upload_to_github_release(args.repo, args.tag, [val_ds_out, best_tar_out, all_tar_out], token)
    else:
        print("\nСледующий шаг — загрузить 3 файла из release_assets/ в GitHub Release:")
        print(f"  1) Откройте: https://github.com/{args.repo}/releases/new?tag={args.tag}")
        print(f"  2) Перетащите файлы из {out_dir}:")
        for p in (val_ds_out, best_tar_out, all_tar_out):
            print(f"     - {p.name} ({_format_mb(p.stat().st_size)})")
        print("  3) Или выполните загрузку из консоли с токеном:")
        print(f"     GITHUB_TOKEN=<ваш_токен> ./.venv/bin/python scripts/pack_release_assets.py --tag {args.tag} --upload")
        print("  4) Закоммитьте и запушьте scripts/release_manifest.json в git.")


if __name__ == "__main__":
    main()
