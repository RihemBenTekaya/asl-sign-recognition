"""Moteur de reconnaissance continue (temps réel ou vidéo).

Chaîne de traitement, frame par frame ::

    image -> MediaPipe (mains + corps, mode tracking)
          -> LandmarkTracker (lissage One Euro + comblement des pertes)
          -> tampon glissant des ``window`` dernières frames
          -> features -> modèle -> probabilités
          -> lissage temporel des probabilités + règles de validation
          -> mot émis -> SentenceBuilder -> texte

Règles de validation d'un mot (la « logique métier » du projet) :
  * confiance moyenne >= ``conf_threshold`` sur les ``smooth_window`` dernières prédictions ;
  * même classe prédite ``min_stable`` fois de suite ;
  * classe différente de « nothing » ;
  * pas de répétition du même mot sans pause (main baissée / « nothing ») entre les deux ;
  * période réfractaire de ``cooldown_frames`` après chaque mot (la fenêtre glissante
    contient encore le signe précédent pendant ce temps).
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch

from .dataset import FeatureStandardizer
from .features import sequence_features
from .landmarks import hand_presence
from .models import load_checkpoint
from .sentence import SentenceBuilder
from .tracking import LandmarkTracker

IDLE, WAITING, SIGNING, ACCEPTED = "REPOS", "REMPLISSAGE", "SIGNE EN COURS", "MOT VALIDE"


@dataclass
class FrameResult:
    frame_idx: int
    time_s: float
    raw: np.ndarray
    clean: np.ndarray
    state: str
    probs: np.ndarray | None = None
    top_label: str | None = None
    top_conf: float = 0.0
    emitted: str | None = None
    timings_ms: dict = field(default_factory=dict)


class SignRecognizer:
    def __init__(self, checkpoint: str, cfg, extractor=None, device: str = "cpu"):
        self.cfg = cfg
        self.icfg = cfg.inference
        self.model, ckpt = load_checkpoint(checkpoint, device)
        self.device = device
        self.signs: list[str] = ckpt["signs"]
        self.nothing_idx = self.signs.index("nothing") if "nothing" in self.signs else -1
        self.std = FeatureStandardizer.from_state(ckpt["standardizer"])
        self.use_velocity = ckpt["use_velocity"]
        self.window = ckpt["seq_len"]
        self.extractor = extractor  # LandmarkExtractor (None si on fournit directement les landmarks)
        self.tracker = LandmarkTracker.from_config(cfg.tracking)
        self.sentence = SentenceBuilder(dict(cfg.display_text))
        self.reset()

    # ------------------------------------------------------------------ état
    def reset(self) -> None:
        self.tracker.reset()
        self.buffer: deque[np.ndarray] = deque(maxlen=self.window)
        self.times: deque[float] = deque(maxlen=self.window)
        self.prob_hist: deque[np.ndarray] = deque(maxlen=self.icfg.smooth_window)
        self.frame_idx = 0
        self.no_hand = 0
        self.candidate, self.stable = -1, 0
        self.cooldown = 0
        self.last_emitted: str | None = None
        self.pause_since_emit = True
        self.candidate_start_s = 0.0
        self.sentence.clear()

    def set_params(self, **kw) -> None:
        """Ajuste les paramètres de décision à chaud (ex. depuis l'interface)."""
        for k, v in kw.items():
            self.icfg[k] = v
        self.prob_hist = deque(self.prob_hist, maxlen=self.icfg.smooth_window)

    # --------------------------------------------------------------- traitement
    def process_frame(self, frame_bgr: np.ndarray, timestamp_ms: int, time_s: float | None = None) -> FrameResult:
        if self.extractor is None:
            raise RuntimeError("Aucun LandmarkExtractor fourni")
        t0 = time.perf_counter()
        lf = self.extractor.process(frame_bgr, timestamp_ms)
        t_mp = (time.perf_counter() - t0) * 1000
        res = self.process_raw(lf.raw, timestamp_ms / 1000 if time_s is None else time_s)
        res.timings_ms["mediapipe"] = t_mp
        return res

    @torch.no_grad()
    def process_raw(self, raw: np.ndarray, time_s: float) -> FrameResult:
        """Traite un vecteur de landmarks bruts (258,) — utilisable sans caméra (tests)."""
        icfg = self.icfg
        clean = self.tracker.update(raw)
        self.buffer.append(clean)
        self.times.append(time_s)
        idx = self.frame_idx
        self.frame_idx += 1
        res = FrameResult(idx, time_s, raw, clean, WAITING)

        if self.cooldown > 0:
            self.cooldown -= 1

        hands = hand_presence(clean).any()
        self.no_hand = 0 if hands else self.no_hand + 1
        if self.no_hand >= icfg.idle_no_hand_frames:
            # mains baissées : pause entre deux mots
            res.state = IDLE
            self.prob_hist.clear()
            self.candidate, self.stable = -1, 0
            self.pause_since_emit = True
            return res

        if len(self.buffer) < self.window:
            return res

        if idx % icfg.predict_every == 0:
            t0 = time.perf_counter()
            feats = self.std(sequence_features(np.stack(self.buffer), self.use_velocity))
            logits = self.model(torch.from_numpy(feats)[None].to(self.device))
            self.prob_hist.append(torch.softmax(logits, -1)[0].cpu().numpy())
            res.timings_ms["model"] = (time.perf_counter() - t0) * 1000

            avg = np.mean(self.prob_hist, axis=0)
            top = int(avg.argmax())
            if top == self.candidate:
                self.stable += 1
            else:
                self.candidate, self.stable = top, 1
                self.candidate_start_s = self.times[0]
        if not self.prob_hist:
            return res

        avg = np.mean(self.prob_hist, axis=0)
        top = int(avg.argmax())
        res.probs, res.top_label, res.top_conf = avg, self.signs[top], float(avg[top])
        res.state = SIGNING

        confident = res.top_conf >= icfg.conf_threshold
        if top == self.nothing_idx:
            if confident:
                self.pause_since_emit = True
            return res

        label = self.signs[top]
        repeat_ok = label != self.last_emitted or self.pause_since_emit
        if confident and self.stable >= icfg.min_stable and self.cooldown == 0 and repeat_ok:
            self.sentence.add(label, self.candidate_start_s, time_s, res.top_conf)
            res.emitted, res.state = label, ACCEPTED
            self.last_emitted = label
            self.pause_since_emit = False
            self.cooldown = icfg.cooldown_frames
            self.prob_hist.clear()
            self.candidate, self.stable = -1, 0
        return res
