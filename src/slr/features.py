"""Transformation des landmarks bruts en features invariantes.

Pour chaque frame :
  * corps (11 points du haut du corps, x/y) normalisé : origine = milieu des
    épaules, échelle = largeur des épaules -> invariance à la position du
    signeur dans l'image et à sa distance à la caméra ;
  * position des 2 mains dans ce même repère corporel (x/y) -> où le signe est
    fait (menton, poitrine, front...) ;
  * forme de chaque main (x/y/z) : origine = poignet, échelle = taille de la
    main -> configuration des doigts indépendamment de la position ;
  * présence de chaque main (0/1) ;
  * vitesses (différences entre frames) du corps et des mains, si activé.

Dimension : 22 + 84 + 126 + 2 (+ 106 vitesses) = 234 (340).
"""
from __future__ import annotations

import numpy as np

from .landmarks import POSE_L_SHOULDER, POSE_R_SHOULDER, hand_presence, split_raw

# nez, yeux, coins de la bouche, épaules, coudes, poignets
UPPER_BODY = [0, 2, 5, 9, 10, 11, 12, 13, 14, 15, 16]
N_BODY = len(UPPER_BODY)

STATIC_DIM = N_BODY * 2 + 2 * 21 * 2 + 2 * 21 * 3 + 2
VELOCITY_DIM = N_BODY * 2 + 2 * 21 * 2
EPS = 1e-6

# Valeurs de repli si le corps n'est pas détecté (en hauteurs d'image)
_FALLBACK_CENTER = np.array([0.67, 0.6], np.float32)
_FALLBACK_SCALE = 0.3


def feature_dim(use_velocity: bool = True) -> int:
    return STATIC_DIM + (VELOCITY_DIM if use_velocity else 0)


def _body_frame(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre (T,2), échelle (T,1) et présence (T,) du repère corporel."""
    ls, rs = pose[:, POSE_L_SHOULDER, :2], pose[:, POSE_R_SHOULDER, :2]
    present = np.any(pose[:, :, :2] != 0, axis=(1, 2))
    center = (ls + rs) / 2
    scale = np.linalg.norm(ls - rs, axis=-1, keepdims=True)
    ok = present & (scale[:, 0] > 1e-3)

    # Si le corps manque sur certaines frames : on reprend la frame valide la plus proche.
    if ok.any() and not ok.all():
        idx = np.where(ok)[0]
        nearest = idx[np.abs(np.arange(len(ok))[:, None] - idx[None, :]).argmin(axis=1)]
        center, scale = center[nearest], scale[nearest]
    elif not ok.any():
        center = np.broadcast_to(_FALLBACK_CENTER, center.shape).copy()
        scale = np.full_like(scale, _FALLBACK_SCALE)
    return center, scale, present


def _hand_local(hand: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Forme de la main : relative au poignet, mise à l'échelle par la taille de la main."""
    rel = hand - hand[:, :1, :]
    size = np.linalg.norm(rel[:, 9, :2], axis=-1)  # poignet -> base du majeur
    rel = rel / (size[:, None, None] + EPS)
    rel[~present] = 0
    return rel.reshape(len(hand), -1)


def sequence_features(raw_seq: np.ndarray, use_velocity: bool = True) -> np.ndarray:
    """(T, 258) landmarks bruts -> (T, D) features."""
    raw_seq = np.asarray(raw_seq, np.float32)
    if raw_seq.ndim != 2:
        raise ValueError(f"attendu (T, 258), reçu {raw_seq.shape}")
    pose, lh, rh = split_raw(raw_seq)
    T = len(raw_seq)
    center, scale, body_ok = _body_frame(pose)
    pres = hand_presence(raw_seq)  # (T, 2)

    body = (pose[:, UPPER_BODY, :2] - center[:, None, :]) / scale[:, None, :]
    body[~body_ok] = 0

    hands_body, hands_local = [], []
    for k, hand in enumerate((lh, rh)):
        hb = (hand[:, :, :2] - center[:, None, :]) / scale[:, None, :]
        hb[~pres[:, k]] = 0
        hands_body.append(hb.reshape(T, -1))
        hands_local.append(_hand_local(hand, pres[:, k]))

    body = body.reshape(T, -1)
    pos = np.concatenate([body, *hands_body], axis=1)  # éléments utilisés pour les vitesses
    feats = [pos, *hands_local, pres.astype(np.float32)]

    if use_velocity:
        vel = np.zeros_like(pos)
        vel[1:] = pos[1:] - pos[:-1]
        # vitesse nulle si la partie apparaît/disparaît (évite des sauts artificiels)
        nb = N_BODY * 2
        valid = [body_ok, pres[:, 0], pres[:, 1]]
        bounds = [(0, nb), (nb, nb + 42), (nb + 42, nb + 84)]
        for (a, b), v in zip(bounds, valid):
            both = np.zeros(T, bool)
            both[1:] = v[1:] & v[:-1]
            vel[~both, a:b] = 0
        feats.append(vel)

    out = np.concatenate(feats, axis=1).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def resample_sequence(seq: np.ndarray, length: int) -> np.ndarray:
    """Ré-échantillonne une séquence à ``length`` frames (plus proche voisin).

    Le plus proche voisin (et non l'interpolation) évite de créer des landmarks
    fictifs entre une frame où la main est présente et une où elle est absente.
    """
    T = len(seq)
    if T == length:
        return seq.copy()
    idx = np.clip(np.round(np.linspace(0, T - 1, length)).astype(int), 0, T - 1)
    return seq[idx].copy()


def trim_inactive(seq: np.ndarray, margin: int = 2) -> np.ndarray:
    """Retire les frames sans aucune main au début et à la fin d'un clip."""
    active = hand_presence(seq).any(axis=1)
    if not active.any():
        return seq
    idx = np.where(active)[0]
    a, b = max(idx[0] - margin, 0), min(idx[-1] + margin + 1, len(seq))
    return seq[a:b]
