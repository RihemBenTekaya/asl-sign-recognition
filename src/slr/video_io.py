"""Lecture de flux (webcam ou fichier vidéo) et écriture de vidéos annotées."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


def parse_source(source: str | int) -> str | int:
    """« 0 » -> webcam 0 ; sinon chemin de fichier."""
    if isinstance(source, int):
        return source
    return int(source) if str(source).isdigit() else str(source)


def open_capture(source: str | int, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    src = parse_source(source)
    cap = cv2.VideoCapture(src)
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la source vidéo : {source}")
    return cap


def iter_frames(source: str | int, max_width: int = 1280) -> Iterator[tuple[np.ndarray, int, bool]]:
    """Itère sur (image BGR, timestamp_ms, est_webcam).

    Pour un fichier, le timestamp vient du numéro de frame et du FPS de la vidéo
    (traitement déterministe et reproductible) ; pour la webcam, de l'horloge.
    """
    src = parse_source(source)
    is_cam = isinstance(src, int)
    cap = open_capture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    t_start, i = time.perf_counter(), 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] > max_width:
                scale = max_width / frame.shape[1]
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ts = int((time.perf_counter() - t_start) * 1000) if is_cam else int(i * 1000 / fps)
            yield frame, ts, is_cam
            i += 1
    finally:
        cap.release()


def video_fps(path: str | Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps


def video_frame_count(path: str | Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


class VideoWriter:
    """Écrit une vidéo MP4 ; essaie le codec H.264 (lisible dans un navigateur) puis mp4v."""

    def __init__(self, path: str | Path, fps: float):
        self.path, self.fps, self.writer = str(path), fps, None
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    def write(self, frame: np.ndarray) -> None:
        if self.writer is None:
            h, w = frame.shape[:2]
            for codec in ("avc1", "mp4v"):
                self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*codec), self.fps, (w, h))
                if self.writer.isOpened():
                    break
        self.writer.write(frame)

    def release(self) -> None:
        if self.writer is not None:
            self.writer.release()
