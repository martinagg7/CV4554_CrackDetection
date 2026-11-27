"""Load YAML configs and resolve paths relative to the repository root."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve(path) -> Path:
    """Return `path` as absolute; relative paths are taken from the repo root."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path) -> dict:
    with open(resolve(path), encoding="utf-8") as f:
        return yaml.safe_load(f)
