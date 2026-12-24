"""Suivi temporel des landmarks : lissage One Euro + comblement des pertes courtes.

MediaPipe fournit des landmarks frame par frame, avec deux défauts :
  1. du tremblement (jitter) même quand la main est immobile ;
  2. des pertes ponctuelles de détection (flou de mouvement, main qui sort du champ).

``LandmarkTracker`` corrige les deux de façon *causale* (sans regarder le futur),
donc utilisable en temps réel :
  * filtre One Euro (Casiez et al., CHI 2012) : lissage adaptatif, fort quand le
    point est lent, faible quand il est rapide -> peu de latence sur les gestes ;
  * si une main (ou le corps) disparaît pendant <= ``max_gap`` frames, on conserve
    sa dernière position connue ; au-delà, elle est considérée absente.

Le même traitement est appliqué aux séquences d'entraînement
(:func:`clean_sequence`) et au flux temps réel, pour éviter tout décalage de
distribution entre entraînement et inférence.
"""
from __future__ import annotations

import math

import numpy as np

from .landmarks import LH_SLICE, POSE_SLICE, RAW_DIM, RH_SLICE


class OneEuroFilter:
    """Filtre One Euro vectorisé (une instance filtre un vecteur entier)."""

    def __init__(self, freq: float = 30.0, min_cutoff: float = 1.5, beta: float = 0.3, d_cutoff: float = 1.0):
        self.freq, self.min_cutoff, self.beta, self.d_cutoff = freq, min_cutoff, beta, d_cutoff
        self.x_prev: np.ndarray | None = None
        self.dx_prev: np.ndarray | None = None

    @staticmethod
    def _alpha(cutoff, freq):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau * freq)

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            return x.copy()
        dx = (x - self.x_prev) * self.freq
        a_d = self._alpha(self.d_cutoff, self.freq)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, self.freq)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev = x_hat, dx_hat
        return x_hat


class _PartTracker:
    """Suivi d'une partie (corps, main gauche ou main droite)."""

    def __init__(self, sl: slice, smoothing: bool, max_gap: int, **filter_kw):
        self.sl = sl
        self.max_gap = max_gap
        self.filter = OneEuroFilter(**filter_kw) if smoothing else None
        self.last: np.ndarray | None = None
        self.missing = 0

    def reset(self):
        self.last = None
        self.missing = 0
        if self.filter:
            self.filter.reset()

    def update(self, part: np.ndarray) -> np.ndarray:
        if np.any(part != 0):
            self.missing = 0
            out = self.filter(part) if self.filter else part
            self.last = out
            return out
        # partie absente sur cette frame
        self.missing += 1
        if self.last is not None and self.missing <= self.max_gap:
            return self.last  # on « tient » la dernière position connue
        self.reset()
        return np.zeros_like(part)


class LandmarkTracker:
    """Nettoie un flux de vecteurs bruts (258,) frame par frame."""

    def __init__(self, smoothing: bool = True, min_cutoff: float = 1.5, beta: float = 0.3,
                 max_gap: int = 5, freq: float = 30.0):
        kw = dict(freq=freq, min_cutoff=min_cutoff, beta=beta)
        self.parts = [_PartTracker(sl, smoothing, max_gap, **kw) for sl in (POSE_SLICE, LH_SLICE, RH_SLICE)]

    @classmethod
    def from_config(cls, tracking_cfg) -> "LandmarkTracker":
        return cls(smoothing=tracking_cfg.smoothing, min_cutoff=tracking_cfg.min_cutoff,
                   beta=tracking_cfg.beta, max_gap=tracking_cfg.max_gap)

    def reset(self) -> None:
        for p in self.parts:
            p.reset()

    def update(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, np.float32)
        assert raw.shape == (RAW_DIM,), raw.shape
        out = np.empty_like(raw)
        for p in self.parts:
            out[p.sl] = p.update(raw[p.sl])
        return out


def clean_sequence(seq: np.ndarray, tracking_cfg) -> np.ndarray:
    """Applique le tracker à une séquence complète (T, 258) -> (T, 258)."""
    tracker = LandmarkTracker.from_config(tracking_cfg)
    return np.stack([tracker.update(f) for f in seq]).astype(np.float32)
