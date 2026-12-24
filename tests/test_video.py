"""Teste l'extracteur (MediaPipe simulé) et le traitement d'une vidéo complète."""
from types import SimpleNamespace

import cv2
import numpy as np
from synthetic import make_pose, make_sequence

from slr.landmarks import LandmarkExtractor, hand_presence, split_raw
from slr.metrics import word_error_rate
from slr.pipeline import run_on_video


def _lm(x, y, z=0.0, v=1.0):
    return SimpleNamespace(x=x, y=y, z=z, visibility=v, presence=v)


class _FakeTask:
    def __init__(self, result):
        self.result = result

    def detect_for_video(self, image, ts):
        return self.result

    def close(self):
        pass


def _fake_extractor(pose_res, hand_res):
    import mediapipe as mp

    ex = object.__new__(LandmarkExtractor)
    ex._mp, ex._last_ts = mp, -1
    ex.pose, ex.hands = _FakeTask(pose_res), _FakeTask(hand_res)
    return ex


def test_extractor_conversion_and_hand_assignment():
    w, h = 640, 480
    aspect = w / h
    pose = [_lm(0.5, 0.5) for _ in range(33)]
    pose[15] = _lm(0.7, 0.8)   # poignet gauche du signeur (à droite dans l'image)
    pose[16] = _lm(0.3, 0.8)   # poignet droit
    hand_near_right = [_lm(0.31, 0.79) for _ in range(21)]
    pose_res = SimpleNamespace(pose_landmarks=[pose])
    # MediaPipe étiquette "Right" : on vérifie que c'est la proximité au poignet qui décide
    hand_res = SimpleNamespace(hand_landmarks=[hand_near_right],
                               handedness=[[SimpleNamespace(category_name="Right", score=0.9)]])
    ex = _fake_extractor(pose_res, hand_res)
    lf = ex.process(np.zeros((h, w, 3), np.uint8), 0)
    p, lh, rh = split_raw(lf.raw)
    assert lf.pose_detected and lf.n_hands_detected == 1
    assert hand_presence(lf.raw).tolist() == [False, True]
    assert np.isclose(rh[0, 0], 0.31 * aspect) and np.isclose(p[15, 0], 0.7 * aspect)


class _ScriptedExtractor:
    """Renvoie des landmarks synthétiques prédéfinis, frame après frame."""

    def __init__(self, frames):
        self.frames, self.i, self._last_ts = frames, 0, -1

    def process(self, frame, ts):
        raw = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        self._last_ts = ts
        return SimpleNamespace(raw=raw, n_hands_detected=int(hand_presence(raw).sum()), pose_detected=True)


def test_run_on_video(tmp_path):
    from slr.config import _wrap, load_config
    from slr.inference import SignRecognizer
    from slr.train import train_model
    import copy

    cfg = copy.deepcopy(load_config())
    cfg["data"]["raw_dir"] = str(tmp_path / "raw")
    cfg["training"]["split"]["mode"] = "random"  # données synthétiques : 1 à 2 signeurs seulement
    # les classes synthétiques se distinguent par leur sens de rotation : pas de miroir ici
    cfg["training"]["augment"]["mirror"] = 0.0
    cfg["training"]["dropout"], cfg["training"]["weight_decay"] = 0.3, 1e-4
    rng = np.random.default_rng(0)
    n = len(cfg["signs"])
    for k, sign in enumerate(cfg["signs"]):
        d = tmp_path / "raw" / "a" / sign
        d.mkdir(parents=True)
        for i in range(12):
            np.save(d / f"{i:04d}.npy", make_sequence(k, n, rng=rng))
    cfg = _wrap(dict(cfg))
    ckpt = train_model(cfg, "gru", out_dir=tmp_path / "m", epochs=60, verbose=False)

    rest = np.zeros((25, 258), np.float32)
    rest[:, :132] = make_pose().reshape(-1)
    frames = np.concatenate([rest, make_sequence(6, n, rng=rng), rest, make_sequence(9, n, rng=rng), rest])

    video = tmp_path / "test.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(len(frames)):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()

    rec = SignRecognizer(str(ckpt), cfg, extractor=_ScriptedExtractor(frames))
    out = tmp_path / "annotated.mp4"
    run = run_on_video(rec, video, out)
    assert run.n_frames == len(frames)
    assert out.exists() and out.stat().st_size > 0
    assert word_error_rate([cfg.signs[6], cfg.signs[9]], run.glosses) <= 0.5, run.glosses
    assert run.prob_track.shape == (len(frames), n)
