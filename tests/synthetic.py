"""Génération de landmarks synthétiques pour les tests (aucune caméra nécessaire)."""
from __future__ import annotations

import numpy as np

from slr.landmarks import N_HAND, N_POSE, join_raw

# main « au repos » : forme approximative (offsets par rapport au poignet, hauteurs d'image)
_HAND_SHAPE = np.array(
    [[0, 0, 0]] + [[0.01 * f - 0.02, -0.02 - 0.012 * j, 0.0] for f in range(5) for j in range(4)], np.float32
)


def make_pose(cx=0.67, cy=0.55, shoulder=0.25) -> np.ndarray:
    k = shoulder / 0.25  # tous les décalages suivent l'échelle du corps
    offsets = {0: (0, -0.25), 2: (0.03, -0.28), 5: (-0.03, -0.28), 9: (0.02, -0.2), 10: (-0.02, -0.2),
               11: (0.125, 0), 12: (-0.125, 0), 13: (0.175, 0.15), 14: (-0.175, 0.15),
               15: (0.125, 0.3), 16: (-0.125, 0.3)}
    pose = np.zeros((N_POSE, 4), np.float32)
    pose[:, 3] = 1.0
    for i, (dx, dy) in offsets.items():
        pose[i, :2] = [cx + k * dx, cy + k * dy]
    return pose


def make_sequence(label: int, n_classes: int, T: int = 30, rng=None, cx=0.67, cy=0.55, shoulder=0.25,
                  noise=0.003) -> np.ndarray:
    """Séquence (T, 258) : la main droite décrit une trajectoire propre à la classe.

    La classe 0 (« nothing ») = mains absentes la plupart du temps.
    """
    rng = rng or np.random.default_rng()
    pose = make_pose(cx, cy, shoulder)
    seqs = []
    angle0 = 2 * np.pi * label / n_classes
    for t in range(T):
        p = pose.copy()
        lh = np.zeros((N_HAND, 3), np.float32)
        rh = np.zeros((N_HAND, 3), np.float32)
        if label != 0 or t % 7 == 0:
            phase = t / T
            r = shoulder * (0.3 + 0.3 * phase)
            ang = angle0 + 0.5 * np.pi * phase * (1 if label % 2 else -1)
            wrist = np.array([cx - shoulder / 2 + r * np.cos(ang), cy + 0.05 * shoulder / 0.25 + r * np.sin(ang), 0], np.float32)
            rh = wrist + _HAND_SHAPE * (shoulder / 0.25) * (1 + 0.3 * (label % 3))
            rh[:, :2] += rng.normal(0, noise, (N_HAND, 2))
        p[:, :2] += rng.normal(0, noise, (N_POSE, 2))
        seqs.append(join_raw(p, lh, rh))
    return np.stack(seqs).astype(np.float32)
