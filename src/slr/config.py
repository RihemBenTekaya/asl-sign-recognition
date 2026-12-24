"""Chargement de la configuration YAML et utilitaires de chemins."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


class Config(dict):
    """Dictionnaire accessible aussi par attribut : cfg.data.seq_len."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc
        return Config(value) if isinstance(value, dict) and not isinstance(value, Config) else value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Config({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def load_config(path: str | Path | None = None) -> Config:
    """Charge le fichier de configuration (config.yaml à la racine par défaut)."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = _wrap(yaml.safe_load(f))
    if cfg.inference.window != cfg.data.seq_len:
        raise ValueError("inference.window doit être égal à data.seq_len")
    # YAML interprète yes/no/on/off comme booléens s'ils ne sont pas entre guillemets.
    bad = [s for s in cfg["signs"] if not isinstance(s, str)]
    if bad:
        raise ValueError(f"Mettez ces signes entre guillemets dans {path.name} : {bad}")
    return cfg


def resolve(path: str | Path) -> Path:
    """Résout un chemin relatif par rapport à la racine du projet."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def set_seed(seed: int) -> None:
    """Fixe toutes les graines pour la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass
