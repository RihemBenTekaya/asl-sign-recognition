"""Chargement du guide des signes (signs_guide.yaml) pour les interfaces."""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

import yaml

from .config import resolve


@dataclass
class SignGuide:
    descriptions: dict[str, str] = field(default_factory=dict)
    tip: str = ""

    def items(self, signs: list[str]) -> list[tuple[str, str]]:
        """(glose, description) dans l'ordre du vocabulaire, sans la classe de rejet."""
        return [(s, self.descriptions.get(s, "")) for s in signs if s != "nothing"]


def load_guide(path: str = "signs_guide.yaml") -> SignGuide:
    p = resolve(path)
    if not p.exists():
        return SignGuide()
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    desc = {str(k): str(v) for k, v in (data.get("signes") or {}).items()}
    return SignGuide(desc, str(data.get("conseil", "")))


def ascii_text(text: str) -> str:
    """Retire les accents : les polices d'OpenCV (cv2.putText) ne les affichent pas."""
    text = text.replace("’", "'").replace("œ", "oe")
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
