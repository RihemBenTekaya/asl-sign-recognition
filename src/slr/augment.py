"""Augmentation de données sur les landmarks bruts (avant calcul des features).

Les transformations simulent les variations rencontrées sur une vidéo inédite :
inclinaison du signeur / de la caméra, bruit de détection, vitesse d'exécution,
pertes ponctuelles de la main et, en option, signeur gaucher (miroir).
"""
from __future__ import annotations

import numpy as np

from .features import resample_sequence
from .landmarks import (N_HAND, N_POSE, POSE_L_SHOULDER, POSE_R_SHOULDER, hand_presence, join_raw,
                        pose_presence, split_raw)

# paires gauche/droite de MediaPipe Pose (pour le miroir)
_POSE_SWAP = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
              (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
_POSE_PERM = np.arange(N_POSE)
for _a, _b in _POSE_SWAP:
    _POSE_PERM[_a], _POSE_PERM[_b] = _b, _a


def _center(pose: np.ndarray) -> np.ndarray:
    c = (pose[:, POSE_L_SHOULDER, :2] + pose[:, POSE_R_SHOULDER, :2]) / 2
    ok = np.any(c != 0, axis=1)
    return c[ok].mean(axis=0) if ok.any() else np.array([0.67, 0.6], np.float32)


def augment_sequence(seq: np.ndarray, aug_cfg, rng: np.random.Generator) -> np.ndarray:
    """Retourne une copie augmentée d'une séquence brute (T, 258)."""
    T = len(seq)
    seq = seq.copy()

    # 1) vitesse d'exécution : on accélère/ralentit puis on revient à T frames
    lo, hi = aug_cfg.speed
    factor = rng.uniform(lo, hi)
    new_len = max(4, int(round(T / factor)))
    seq = resample_sequence(seq, new_len)
    if new_len > T:  # signe plus lent -> on recadre une fenêtre aléatoire
        start = rng.integers(0, new_len - T + 1)
        seq = seq[start:start + T]
    elif new_len < T:  # signe plus rapide -> on complète par répétition des bords
        pad_before = rng.integers(0, T - new_len + 1)
        pad_after = T - new_len - pad_before
        seq = np.concatenate([np.repeat(seq[:1], pad_before, 0), seq, np.repeat(seq[-1:], pad_after, 0)])

    # 1b) décalage temporel : la fenêtre glissante d'inférence est rarement alignée
    #     sur le début du signe -> on apprend aussi sur des fenêtres décalées
    max_shift = int(round(getattr(aug_cfg, "shift", 0.0) * T))
    if max_shift > 0:
        k = int(rng.integers(-max_shift, max_shift + 1))
        if k > 0:
            seq = np.concatenate([np.repeat(seq[:1], k, 0), seq[:-k]])
        elif k < 0:
            seq = np.concatenate([seq[-k:], np.repeat(seq[-1:], -k, 0)])

    pose, lh, rh = split_raw(seq)
    pose, lh, rh = pose.copy(), lh.copy(), rh.copy()
    p_ok = pose_presence(seq)
    h_ok = hand_presence(seq)
    c = _center(pose)

    # 2) miroir (signeur gaucher)
    if aug_cfg.mirror > 0 and rng.random() < aug_cfg.mirror:
        pose = pose[:, _POSE_PERM]
        lh, rh = rh, lh
        h_ok = h_ok[:, ::-1]
        for arr, ok in ((pose, p_ok), (lh, h_ok[:, 0]), (rh, h_ok[:, 1])):
            arr[ok, :, 0] = 2 * c[0] - arr[ok, :, 0]

    # 3) rotation globale autour du centre des épaules
    theta = np.deg2rad(rng.uniform(-aug_cfg.rotation_deg, aug_cfg.rotation_deg))
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], np.float32)
    for arr, ok in ((pose, p_ok), (lh, h_ok[:, 0]), (rh, h_ok[:, 1])):
        arr[ok, :, :2] = (arr[ok, :, :2] - c) @ rot.T + c

    # 4) bruit de détection (jitter gaussien)
    for arr, ok, n in ((pose, p_ok, N_POSE), (lh, h_ok[:, 0], N_HAND), (rh, h_ok[:, 1], N_HAND)):
        noise = rng.normal(0, aug_cfg.jitter, size=(int(ok.sum()), n, 2)).astype(np.float32)
        arr[ok, :, :2] += noise

    # 5) pertes ponctuelles de la main
    if aug_cfg.hand_dropout > 0:
        for arr in (lh, rh):
            drop = rng.random(T) < aug_cfg.hand_dropout
            arr[drop] = 0

    return join_raw(pose, lh, rh).astype(np.float32)
