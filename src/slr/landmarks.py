"""Extraction des landmarks (mains + corps) avec MediaPipe Tasks.

Format brut d'une frame (vecteur de 258 valeurs, ``RAW_DIM``) :

    [ pose 33 x (x, y, z, visibility) | main gauche 21 x (x, y, z) | main droite 21 x (x, y, z) ]

* « gauche / droite » = côté anatomique du signeur (et non côté de l'image).
* Les coordonnées x et z sont multipliées par (largeur / hauteur) : toutes les
  coordonnées sont donc exprimées en « hauteurs d'image », ce qui rend les
  distances isotropes quel que soit le format de la vidéo (16/9, 4/3, portrait).
* Une main ou un corps non détecté est représenté par des zéros.

Les fichiers de séquences ``.npy`` stockent ces vecteurs bruts (T, 258) : la
normalisation et le calcul des features sont faits ensuite, ce qui permet de
changer les features sans refaire la collecte.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import resolve

# --- Disposition du vecteur brut -------------------------------------------
N_POSE, N_HAND = 33, 21
POSE_DIM = N_POSE * 4
HAND_DIM = N_HAND * 3
POSE_SLICE = slice(0, POSE_DIM)
LH_SLICE = slice(POSE_DIM, POSE_DIM + HAND_DIM)
RH_SLICE = slice(POSE_DIM + HAND_DIM, POSE_DIM + 2 * HAND_DIM)
RAW_DIM = POSE_DIM + 2 * HAND_DIM  # 258

# Indices MediaPipe Pose utiles
POSE_NOSE, POSE_L_SHOULDER, POSE_R_SHOULDER = 0, 11, 12
POSE_L_WRIST, POSE_R_WRIST = 15, 16

MODEL_URLS = {
    "hand": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "pose_full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "pose_heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}


def split_raw(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Découpe un tableau brut (..., 258) en pose (...,33,4), main G (...,21,3), main D (...,21,3)."""
    lead = raw.shape[:-1]
    pose = raw[..., POSE_SLICE].reshape(*lead, N_POSE, 4)
    lh = raw[..., LH_SLICE].reshape(*lead, N_HAND, 3)
    rh = raw[..., RH_SLICE].reshape(*lead, N_HAND, 3)
    return pose, lh, rh


def join_raw(pose: np.ndarray, lh: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Opération inverse de :func:`split_raw`."""
    lead = pose.shape[:-2]
    return np.concatenate(
        [pose.reshape(*lead, POSE_DIM), lh.reshape(*lead, HAND_DIM), rh.reshape(*lead, HAND_DIM)], axis=-1
    )


def hand_presence(raw: np.ndarray) -> np.ndarray:
    """Présence des mains (..., 2) -> [gauche, droite] en booléens."""
    return np.stack([np.any(raw[..., LH_SLICE] != 0, axis=-1), np.any(raw[..., RH_SLICE] != 0, axis=-1)], axis=-1)


def pose_presence(raw: np.ndarray) -> np.ndarray:
    return np.any(raw[..., POSE_SLICE] != 0, axis=-1)


def ensure_model(kind: str, models_dir: str | Path) -> Path:
    """Télécharge le modèle MediaPipe (.task) au premier lancement s'il est absent."""
    models_dir = resolve(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    url = MODEL_URLS[kind]
    path = models_dir / url.rsplit("/", 1)[-1]
    if not path.exists():
        print(f"[MediaPipe] Téléchargement de {path.name} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


@dataclass
class LandmarkFrame:
    raw: np.ndarray            # (258,) vecteur brut
    n_hands_detected: int
    pose_detected: bool


class LandmarkExtractor:
    """Détecte et suit les landmarks mains + corps image par image.

    Utilise le mode VIDEO de MediaPipe : après la première détection, les mains
    et le corps sont *suivis* d'une frame à l'autre (tracking), ce qui est plus
    rapide et plus stable qu'une détection indépendante à chaque image.
    """

    def __init__(self, mp_cfg) -> None:
        import mediapipe as mp

        self._mp = mp
        vision = mp.tasks.vision
        hand_path = ensure_model("hand", mp_cfg.models_dir)
        pose_path = ensure_model(f"pose_{mp_cfg.pose_model}", mp_cfg.models_dir)

        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=mp_cfg.num_hands,
                min_hand_detection_confidence=mp_cfg.min_detection_confidence,
                min_hand_presence_confidence=mp_cfg.min_presence_confidence,
                min_tracking_confidence=mp_cfg.min_tracking_confidence,
            )
        )
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=mp_cfg.min_detection_confidence,
                min_pose_presence_confidence=mp_cfg.min_presence_confidence,
                min_tracking_confidence=mp_cfg.min_tracking_confidence,
            )
        )
        self._last_ts = -1

    def close(self) -> None:
        self.hands.close()
        self.pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> LandmarkFrame:
        """Extrait le vecteur brut d'une image BGR (non retournée en miroir)."""
        # MediaPipe exige des timestamps strictement croissants en mode VIDEO.
        timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = timestamp_ms

        h, w = frame_bgr.shape[:2]
        aspect = w / h
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        pose_res = self.pose.detect_for_video(image, timestamp_ms)
        hand_res = self.hands.detect_for_video(image, timestamp_ms)

        pose = np.zeros((N_POSE, 4), np.float32)
        if pose_res.pose_landmarks:
            pose[:] = [(lm.x * aspect, lm.y, lm.z * aspect, lm.visibility or 0.0) for lm in pose_res.pose_landmarks[0]]

        hands_xyz = [
            np.array([(lm.x * aspect, lm.y, lm.z * aspect) for lm in hand], np.float32)
            for hand in hand_res.hand_landmarks
        ]
        labels = [h[0].category_name for h in hand_res.handedness]
        lh, rh = assign_hands(hands_xyz, labels, pose if pose_res.pose_landmarks else None)

        raw = join_raw(pose, lh, rh).astype(np.float32)
        return LandmarkFrame(raw=raw, n_hands_detected=len(hands_xyz), pose_detected=bool(pose_res.pose_landmarks))


def assign_hands(
    hands: list[np.ndarray], labels: list[str], pose: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Attribue chaque main détectée au côté gauche/droit du signeur.

    Priorité au corps : chaque main est associée au poignet de la pose le plus
    proche (robuste que la vidéo soit en miroir ou non). Sans pose, on utilise
    l'étiquette « handedness » de MediaPipe, qui suppose une image miroir
    (selfie) : sur une image non miroir, « Left » correspond donc à la main
    droite du signeur.
    """
    lh = np.zeros((N_HAND, 3), np.float32)
    rh = np.zeros((N_HAND, 3), np.float32)
    if not hands:
        return lh, rh

    if pose is not None:
        lw, rw = pose[POSE_L_WRIST, :2], pose[POSE_R_WRIST, :2]
        if len(hands) == 1:
            wrist = hands[0][0, :2]
            side_left = np.linalg.norm(wrist - lw) <= np.linalg.norm(wrist - rw)
            (lh if side_left else rh)[:] = hands[0]
        else:
            a, b = hands[0][0, :2], hands[1][0, :2]
            cost_keep = np.linalg.norm(a - lw) + np.linalg.norm(b - rw)
            cost_swap = np.linalg.norm(a - rw) + np.linalg.norm(b - lw)
            if cost_keep <= cost_swap:
                lh[:], rh[:] = hands[0], hands[1]
            else:
                lh[:], rh[:] = hands[1], hands[0]
        return lh, rh

    for hand, label in zip(hands[:2], labels[:2]):
        # image non miroir : label "Left" => main droite du signeur
        (rh if label == "Left" else lh)[:] = hand
    return lh, rh
