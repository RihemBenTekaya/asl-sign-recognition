"""Collecte de séquences d'entraînement à la webcam.

    python scripts/collect.py --signer ahmed
    python scripts/collect.py --signer salma --signs hello thank_you --n 20

Pour chaque signe : ESPACE pour démarrer la série, puis l'enregistrement
s'enchaîne automatiquement (compte à rebours -> ``seq_len`` frames enregistrées).
Touches : ESPACE démarrer | p pause | r refaire la dernière séquence | n signe suivant | q quitter.

Chaque séquence est sauvegardée en landmarks bruts :
    data/raw/<signeur>/<signe>/<id>.npy   (seq_len, 258)
Option --save-video : garde aussi le clip .mp4 (utile pour vérifier / documenter).
Seuls les landmarks sont nécessaires à l'entraînement : pensez à la confidentialité.
"""
from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from slr.config import load_config, resolve
from slr.landmarks import LandmarkExtractor, hand_presence
from slr.sign_help import ascii_text, load_guide
from slr.video_io import VideoWriter, open_capture
from slr.visualization import draw_landmarks

FONT = cv2.FONT_HERSHEY_SIMPLEX


def banner(img, lines, color=(255, 255, 255)):
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], 40 + 34 * len(lines)), (0, 0, 0), -1)
    img[:] = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (20, 40 + 34 * i), FONT, 0.85, color, 2, cv2.LINE_AA)


def next_index(folder) -> int:
    ids = [int(p.stem) for p in folder.glob("*.npy") if p.stem.isdigit()]
    return max(ids) + 1 if ids else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", required=True, help="identifiant du signeur (ex: prénom)")
    ap.add_argument("--signs", nargs="*", default=None, help="sous-ensemble de signes (défaut : tous)")
    ap.add_argument("--n", type=int, default=None, help="séquences par signe")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--countdown", type=float, default=1.0, help="secondes de préparation entre séquences")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    signs = args.signs or cfg.signs
    unknown = set(signs) - set(cfg.signs)
    if unknown:
        raise SystemExit(f"Signes absents de config.yaml : {unknown}")
    n_per_sign = args.n or cfg.data.sequences_per_sign
    seq_len = cfg.data.seq_len

    guide = load_guide()
    cap = open_capture(args.camera)
    extractor = LandmarkExtractor(cfg.mediapipe)
    t0 = time.perf_counter()
    win = "Collecte ASL"

    def grab():
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("Lecture caméra impossible")
        lf = extractor.process(frame, int((time.perf_counter() - t0) * 1000))
        return frame, lf

    try:
        for sign in signs:
            folder = resolve(cfg.data.raw_dir) / args.signer / sign
            folder.mkdir(parents=True, exist_ok=True)
            done = len(list(folder.glob("*.npy")))
            # attente du démarrage
            while True:
                frame, lf = grab()
                view = cv2.flip(draw_landmarks(frame.copy(), lf.raw), 1)
                hint = ("gestes neutres / mains baissees / mouvements quelconques" if sign == "nothing"
                        else ascii_text(guide.descriptions.get(sign, "")))
                banner(view, [f"Signe : {sign.upper()}  ({done}/{n_per_sign} deja)",
                              "ESPACE demarrer | n passer | q quitter", hint])
                cv2.imshow(win, view)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    return
                if k == ord("n"):
                    break
                if k == ord(" "):
                    break
            if k == ord("n"):
                continue

            count, last_path = done, None
            while count < n_per_sign:
                # compte à rebours (le signeur revient en position neutre)
                t_cd = time.perf_counter()
                paused = False
                while time.perf_counter() - t_cd < args.countdown or paused:
                    frame, lf = grab()
                    view = cv2.flip(draw_landmarks(frame.copy(), lf.raw), 1)
                    left = max(0.0, args.countdown - (time.perf_counter() - t_cd))
                    msg = "PAUSE (p pour reprendre)" if paused else f"Pret... {left:.1f}s"
                    banner(view, [f"{sign.upper()}  {count + 1}/{n_per_sign}", msg,
                                  ascii_text(guide.descriptions.get(sign, ""))], (0, 200, 255))
                    cv2.imshow(win, view)
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord("q"):
                        return
                    if k == ord("p"):
                        paused = not paused
                        t_cd = time.perf_counter()
                    if k == ord("r") and last_path is not None and last_path.exists():
                        last_path.unlink()
                        last_path.with_suffix(".mp4").unlink(missing_ok=True)
                        count -= 1
                        print(f"  séquence supprimée : {last_path.name}")
                        last_path = None

                # enregistrement
                idx = next_index(folder)
                path = folder / f"{idx:04d}.npy"
                writer = VideoWriter(path.with_suffix(".mp4"), 30) if args.save_video else None
                seq = []
                while len(seq) < seq_len:
                    frame, lf = grab()
                    seq.append(lf.raw)
                    if writer:
                        writer.write(frame)
                    view = cv2.flip(draw_landmarks(frame.copy(), lf.raw), 1)
                    cv2.circle(view, (view.shape[1] - 40, 40), 14, (0, 0, 255), -1)
                    banner(view, [f"ENREGISTREMENT {sign.upper()}  {len(seq)}/{seq_len}"], (0, 0, 255))
                    cv2.imshow(win, view)
                    cv2.waitKey(1)
                if writer:
                    writer.release()
                seq = np.stack(seq).astype(np.float32)
                hand_rate = hand_presence(seq).any(axis=1).mean()
                np.save(path, seq)
                last_path = path
                count += 1
                warn = "  /!\\ peu de mains détectées" if (sign != "nothing" and hand_rate < 0.6) else ""
                print(f"  {sign} {count}/{n_per_sign} -> {path.name} (mains : {hand_rate:.0%}){warn}")
    finally:
        cap.release()
        extractor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
