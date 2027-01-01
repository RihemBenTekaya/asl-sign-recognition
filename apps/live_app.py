"""Application temps réel : webcam ou fichier vidéo -> texte.

    python apps/live_app.py --checkpoint models/transformer/best.pt               # webcam
    python apps/live_app.py --checkpoint models/transformer/best.pt --source video.mp4 --save out.mp4

Touches : q quitter | c effacer la phrase | u annuler le dernier mot
          s lire la phrase à voix haute (pyttsx3) | h afficher/masquer le guide des signes
          espace pause

Le guide des signes (signs_guide.yaml) est affiché par défaut : la personne qui
teste (ex. le jury) sait quels gestes faire. --no-guide pour le masquer au départ.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402

from slr.config import load_config  # noqa: E402
from slr.pipeline import annotate, build_recognizer  # noqa: E402
from slr.sign_help import load_guide  # noqa: E402
from slr.video_io import VideoWriter, iter_frames, parse_source, video_fps  # noqa: E402


def speak(text: str) -> None:
    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception as exc:  # pyttsx3 absent ou pas de moteur vocal
        print(f"[TTS indisponible] {exc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/transformer/best.pt")
    ap.add_argument("--source", default="0", help="index webcam ou chemin vidéo")
    ap.add_argument("--save", default=None, help="enregistre la vidéo annotée (.mp4)")
    ap.add_argument("--no-mirror", action="store_true", help="ne pas afficher la webcam en miroir")
    ap.add_argument("--threshold", type=float, default=None, help="seuil de confiance (écrase config)")
    ap.add_argument("--no-guide", action="store_true", help="masquer le guide des signes au démarrage")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.threshold is not None:
        cfg.inference["conf_threshold"] = args.threshold
    rec = build_recognizer(args.checkpoint, cfg)
    src = parse_source(args.source)
    is_file = not isinstance(src, int)
    writer = VideoWriter(args.save, video_fps(src) if is_file else 20) if args.save else None

    win = "ASL Sign Recognition"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    frame_times = deque(maxlen=30)
    last_word, last_word_until = None, 0.0
    paused = False
    guide = load_guide()
    show_guide = not args.no_guide
    try:
        for frame, ts, is_cam in iter_frames(src):
            res = rec.process_frame(frame, ts)
            now = time.perf_counter()
            frame_times.append(now)
            fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 1 else 0.0
            if res.emitted:
                last_word, last_word_until = res.emitted, now + 1.2
                print(f"[{res.time_s:6.2f}s] {res.emitted:10s} conf {res.top_conf:.2f} -> {rec.sentence.text()}")
            view = annotate(frame, res, rec, fps, mirror=is_cam and not args.no_mirror,
                            last_word=last_word if now < last_word_until else None,
                            guide=guide if show_guide else None)
            if writer:
                writer.write(view)
            cv2.imshow(win, view)

            delay = 1 if is_cam else max(1, int(1000 / 30))
            while True:
                k = cv2.waitKey(delay) & 0xFF
                if k == ord("q"):
                    return
                if k == ord("c"):
                    rec.sentence.clear()
                elif k == ord("u"):
                    rec.sentence.undo()
                elif k == ord("s"):
                    speak(rec.sentence.text())
                elif k == ord("h"):
                    show_guide = not show_guide
                elif k == ord(" "):
                    paused = not paused
                if not paused:
                    break
    finally:
        if writer:
            writer.release()
        rec.extractor.close()
        cv2.destroyAllWindows()
        print("\nGloses :", rec.sentence.gloss_string())
        print("Texte  :", rec.sentence.text())


if __name__ == "__main__":
    main()
