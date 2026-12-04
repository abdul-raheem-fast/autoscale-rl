"""Package the Phase 2 submission zip.

Usage:  python scripts/package_phase2.py
Output: 23L-0588_23L-0727_23L-0757_Phase2.zip (repo root)

Excludes raw data, model weights, generated reports, .git, virtualenvs, caches,
and the previous zip. The architecture diagram and PDF report are included.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "23L-0588_23L-0727_23L-0757_Phase2.zip"

EXCLUDE_DIRS = {
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache",
    ".ruff_cache", ".mypy_cache", "data", "models", "reports", "mlruns",
    "mlartifacts", ".ipynb_checkpoints", "node_modules",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".zip", ".log", ".pt", ".pth", ".ckpt"}
EXCLUDE_NAMES = {
    ".env", ".env.local", "Thumbs.db", ".DS_Store",
    "milestone1_submission_report.md",  # empty leftover, not part of Phase 2
}


def keep(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    # Keep .dvc/config (DVC remote definition) but never the local cache or
    # config.local, which holds each member's DagsHub credentials.
    if ".dvc" in rel.parts:
        if path.name == "config.local":
            return False
        return not any(part in {"cache", "tmp"} for part in rel.parts)
    # Keep the tracked placeholder so a clean extract still passes `docker build`.
    if rel.as_posix() == "models/.gitkeep":
        return True
    if any(part in EXCLUDE_DIRS or part.endswith(".egg-info") for part in rel.parts[:-1]):
        return False
    if path.name in EXCLUDE_NAMES:
        return False
    if path.suffix.lower() in EXCLUDE_SUFFIXES:
        return False
    return True


def main() -> None:
    if OUT.exists():
        OUT.unlink()

    files = [p for p in ROOT.rglob("*") if p.is_file() and keep(p)]
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT).as_posix())

    size_mb = OUT.stat().st_size / (1024 * 1024)
    print(f"wrote {OUT.name}: {len(files)} files, {size_mb:.2f} MB")
    for required in ("Dockerfile", "docker-compose.yml", "README.md",
                     "docs/architecture.png", "docs/Phase2_Report.pdf"):
        print(f"  {'OK ' if (ROOT / required).exists() else 'MISSING'} {required}")


if __name__ == "__main__":
    main()
