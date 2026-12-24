"""Extrait des séquences d'entraînement à partir de clips vidéo (ex. filmés au téléphone).

Organisation attendue (un clip = une exécution d'un signe) ::

    data/videos/<signeur>/<signe>/<clip>.mp4

    python scripts/extract_from_videos.py
    python scripts/extract_from_videos.py --videos data/videos --no-trim

Chaque clip est passé dans MediaPipe, les frames sans main au début/à la fin
sont retirées (sauf --no-trim, conseillé pour la classe « nothing »), puis la
séquence est ré-échantillonnée à ``seq_len`` frames et sauvegardée dans
data/raw/<signeur>/<signe>/v_<clip>.npy.
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import numpy as np

from slr.config import load_config, resolve
from slr.features import resample_sequence, trim_inactive
from slr.landmarks import LandmarkExtractor, hand_presence
from slr.video_io import iter_frames

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=None, help="dossier racine des clips (défaut : data.videos_dir)")
    ap.add_argument("--no-trim", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = resolve(args.videos or cfg.data.videos_dir)
    clips = sorted(p for p in root.glob("*/*/*") if p.suffix.lower() in VIDEO_EXT)
    if not clips:
        raise SystemExit(f"Aucun clip trouvé dans {root}/<signeur>/<signe>/")

    extractor = LandmarkExtractor(cfg.mediapipe)
    offset = 0
    n_ok = 0
    for clip in clips:
        sign, signer = clip.parent.name, clip.parent.parent.name
        if sign not in cfg.signs:
            print(f"[ignoré] {clip} : signe '{sign}' absent de config.yaml")
            continue
        out = resolve(cfg.data.raw_dir) / signer / sign / f"v_{clip.stem}.npy"
        if out.exists() and not args.overwrite:
            continue
        frames = []
        last_ts = 0
        for frame, ts, _ in iter_frames(clip):
            frames.append(extractor.process(frame, offset + ts).raw)
            last_ts = ts
        offset += last_ts + 1000  # timestamps croissants entre clips
        if not frames:
            print(f"[erreur] {clip} : vidéo illisible")
            continue
        seq = np.stack(frames)
        if not args.no_trim and sign != "nothing":
            seq = trim_inactive(seq)
        rate = hand_presence(seq).any(axis=1).mean()
        seq = resample_sequence(seq, cfg.data.seq_len)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, seq.astype(np.float32))
        n_ok += 1
        print(f"{clip.relative_to(root)} -> {out.name}  ({len(frames)} frames, mains {rate:.0%})")
    extractor.close()
    print(f"{n_ok} séquences extraites.")


if __name__ == "__main__":
    main()
