"""Publish a locally trained & evaluated model folder from a laptop to the central PC-server."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate_model import verify_contract  # noqa: E402


def _load_env_file() -> None:
    env_file = PROJECT_ROOT / ".publish.env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = (part.strip() for part in line.split("=", 1))
        os.environ.setdefault(k, v.strip("'\""))


def _run_checked(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    _load_env_file()
    parser = argparse.ArgumentParser(description="Publish models/<model_id>/ to the central PC-server")
    parser.add_argument("model_dir", type=Path, help="Local path to models/<model_id>")
    parser.add_argument(
        "--host",
        default=os.getenv("HACKATHON_SSH_HOST", "hotnoob-pc"),
        help="SSH host alias or user@ip (default: hotnoob-pc)",
    )
    parser.add_argument(
        "--remote-dir",
        default=os.getenv("HACKATHON_REMOTE_DIR", "/home/team/work_space/hahaton2026"),
        help="Repository path on PC-server",
    )
    parser.add_argument(
        "--web-url",
        default=os.getenv("HACKATHON_WEB_URL", ""),
        help="Optional local forwarded URL (if empty/unreachable, reloads directly via SSH on server:8000)",
    )
    parser.add_argument("--skip-verify", action="store_true", help="Skip pre-upload verify_contract check")
    args = parser.parse_args()

    model_dir = args.model_dir.resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    required = ["model.py", "train_meta.json", "MODEL_CARD.md", "eval_diagnostics.json", "val_predictions.npz"]
    missing = [name for name in required if not (model_dir / name).exists()]
    if missing:
        raise RuntimeError(
            f"Missing required files in {model_dir}: {', '.join(missing)}. "
            "Run src/evaluate_model.py and fill MODEL_CARD.md (see models/_template/MODEL_CARD.md) first!"
        )
    card_text = (model_dir / "MODEL_CARD.md").read_text(encoding="utf-8").strip()
    if len(card_text) < 100 or "<model_id>" in card_text:
        raise RuntimeError(
            f"{model_dir / 'MODEL_CARD.md'} looks empty or unfilled template. "
            "Describe architecture, design choices, metrics, and conclusions before publishing."
        )

    if not args.skip_verify:
        verify_contract(model_dir, device="auto")

    if not args.host:
        raise RuntimeError(
            "SSH host is not specified. Pass --host user@server or create .publish.env "
            "(see TEAM_WORKFLOW.md)."
        )

    model_name = model_dir.name
    remote_models_dir = f"{args.remote_dir.rstrip('/')}/models"
    _run_checked(["ssh", args.host, f"mkdir -p '{remote_models_dir}'"])

    if shutil.which("rsync"):
        _run_checked(
            [
                "rsync",
                "-avz",
                "--delete",
                "--exclude",
                "__pycache__",
                "--exclude",
                "*.pyc",
                f"{model_dir}/",
                f"{args.host}:{remote_models_dir}/{model_name}/",
            ]
        )
    else:
        # Cross-platform fallback (e.g., Windows OpenSSH without rsync)
        _run_checked(["scp", "-r", str(model_dir), f"{args.host}:{remote_models_dir}/"])

    # Normalize permissions (Windows scp creates 0700 dirs) and CRLF -> LF on text files
    remote_model_dir = f"{remote_models_dir}/{model_name}"
    norm_py = (
        "from pathlib import Path; import os; "
        f"d = Path({remote_model_dir!r}); "
        "os.chmod(d, 0o755); "
        "\nfor p in d.rglob('*'):\n"
        "    if '__pycache__' in p.parts: continue\n"
        "    if p.is_dir(): os.chmod(p, 0o755)\n"
        "    elif p.is_file():\n"
        "        os.chmod(p, 0o644)\n"
        "        if p.suffix in {'.py', '.md', '.json'}:\n"
        "            raw = p.read_bytes().replace(b'\\r\\n', b'\\n')\n"
        "            if raw and not raw.endswith(b'\\n'): raw += b'\\n'\n"
        "            p.write_bytes(raw)\n"
    )
    subprocess.run(["ssh", args.host, f"python3 -c {shlex.quote(norm_py)}"], check=False)

    reloaded = False
    if args.web_url:
        reload_url = f"{args.web_url.rstrip('/')}/api/models/reload"
        try:
            req = urllib.request.Request(reload_url, data=b"", method="POST")
            with urllib.request.urlopen(req, timeout=5) as resp:
                print(f"[RELOAD OK] {reload_url} -> {resp.read().decode('utf-8')}")
                reloaded = True
        except (urllib.error.URLError, TimeoutError):
            pass

    if not reloaded:
        # Reload directly on the PC-server via SSH (works regardless of local VS Code forwarded port)
        remote_cmd = (
            "python3 -c \"import urllib.request; "
            "r = urllib.request.Request('http://127.0.0.1:8000/api/models/reload', data=b'', method='POST'); "
            "print(urllib.request.urlopen(r, timeout=5).read().decode())\""
        )
        try:
            res = subprocess.run(
                ["ssh", args.host, remote_cmd],
                capture_output=True,
                text=True,
                check=True,
            )
            print(f"[RELOAD OK via SSH {args.host}] {res.stdout.strip()}")
        except subprocess.CalledProcessError as exc:
            print(
                f"[PUBLISHED] Files uploaded to {args.host}:{remote_models_dir}/{model_name}, "
                f"but auto-reload failed ({exc.stderr.strip() or exc}). "
                "Click '↻ Обновить' in the web UI."
            )


if __name__ == "__main__":
    main()
