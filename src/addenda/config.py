"""Load local, per-person settings from config.yaml (never committed).

Usage:
    from addenda.config import load_config
    cfg = load_config()
    radiology = cfg.mimic_note / "note" / "radiology.csv.gz"
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config.yaml"


@dataclass(frozen=True)
class Config:
    mimic_note: Path
    mimic_iv: Path | None
    processed: Path
    seed: int


def _is_inside_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(REPO_ROOT)
        return True
    except ValueError:
        return False


def load_config(path: Path = CONFIG_PATH) -> Config:
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found. Copy config.example.yaml to config.yaml "
            "and set your local MIMIC paths."
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    paths = raw.get("paths", {})

    def _p(key: str, required: bool = True) -> Path | None:
        value = paths.get(key)
        if not value or str(value).startswith("/path/to"):
            if required:
                raise ValueError(f"Set paths.{key} in config.yaml")
            return None
        p = Path(value).expanduser()
        if _is_inside_repo(p):
            raise ValueError(
                f"paths.{key} points inside the git repository ({p}). "
                "Keep MIMIC data and derived files OUTSIDE the repo."
            )
        return p

    cfg = Config(
        mimic_note=_p("mimic_note"),
        mimic_iv=_p("mimic_iv", required=False),
        processed=_p("processed"),
        seed=int(raw.get("seed", 42)),
    )
    cfg.processed.mkdir(parents=True, exist_ok=True)
    return cfg
