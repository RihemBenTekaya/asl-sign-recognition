"""Fonctions de haut niveau partagées par les applications et les scripts."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .inference import FrameResult, SignRecognizer
from .landmarks import LandmarkExtractor, hand_presence
from .sentence import SignEvent
from .video_io import VideoWriter, iter_frames, video_fps, video_frame_count
from .sign_help import SignGuide
from .visualization import draw_help, draw_landmarks, draw_panel


def build_recognizer(checkpoint: str | Path, cfg) -> SignRecognizer:
    extractor = LandmarkExtractor(cfg.mediapipe)
    return SignRecognizer(str(checkpoint), cfg, extractor=extractor)


def annotate(frame: np.ndarray, res: FrameResult, rec: SignRecognizer, fps: float,
             mirror: bool = False, last_word: str | None = None,
             guide: SignGuide | None = None) -> np.ndarray:
    """Image annotée : landmarks nettoyés + (guide des signes) + panneau de résultats."""
    out = draw_landmarks(frame.copy(), res.clean)
    if mirror:
        out = cv2.flip(out, 1)
    if guide is not None:
        current = res.top_label if res.state == "SIGNE EN COURS" else None
        draw_help(out, rec.signs, guide, current=current, accepted=last_word)
    return draw_panel(out, rec.signs, res.probs, res.state, rec.sentence.text(),
                      rec.sentence.gloss_string(), fps, rec.icfg.conf_threshold, last_word)


@dataclass
class VideoRun:
    events: list[SignEvent]
    glosses: list[str]
    text: str
    n_frames: int
    fps_processing: float
    hand_detection_rate: float
    prob_track: np.ndarray        # (N, C) probabilités lissées (NaN si pas de prédiction)
    times: np.ndarray             # (N,) secondes


def run_on_video(rec: SignRecognizer, path: str | Path, out_video: str | Path | None = None,
                 progress: Callable[[float], None] | None = None) -> VideoRun:
    """Traite une vidéo complète hors ligne et renvoie la transcription."""
    import time

    rec.reset()
    if rec.extractor is not None:
        # le mode VIDEO de MediaPipe impose des timestamps croissants : on garde
        # le même extracteur mais on décale les timestamps à chaque nouvelle vidéo
        offset = rec.extractor._last_ts + 1
    else:
        offset = 0
    fps_in = video_fps(path)
    total = max(video_frame_count(path), 1)
    writer = VideoWriter(out_video, fps_in) if out_video else None
    probs, times, hands = [], [], []
    last_word, last_word_ttl = None, 0
    t0 = time.perf_counter()
    n = 0
    for frame, ts, _ in iter_frames(path):
        res = rec.process_frame(frame, offset + ts, time_s=ts / 1000)
        probs.append(res.probs if res.probs is not None else np.full(len(rec.signs), np.nan))
        times.append(ts / 1000)
        hands.append(bool(hand_presence(res.raw).any()))
        if res.emitted:
            last_word, last_word_ttl = res.emitted, int(fps_in)
        if writer:
            elapsed = time.perf_counter() - t0
            writer.write(annotate(frame, res, rec, (n + 1) / max(elapsed, 1e-6),
                                  last_word=last_word if last_word_ttl > 0 else None))
        last_word_ttl -= 1
        n += 1
        if progress and n % 5 == 0:
            progress(min(n / total, 1.0))
    if writer:
        writer.release()
    elapsed = time.perf_counter() - t0
    return VideoRun(
        events=list(rec.sentence.events),
        glosses=rec.sentence.glosses,
        text=rec.sentence.text(),
        n_frames=n,
        fps_processing=n / max(elapsed, 1e-6),
        hand_detection_rate=float(np.mean(hands)) if hands else 0.0,
        prob_track=np.array(probs) if probs else np.zeros((0, len(rec.signs))),
        times=np.array(times),
    )
