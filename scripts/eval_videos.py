"""Évaluation sur des vidéos continues inédites (protocole de la soutenance).

Fichier d'annotations CSV (séparateur virgule) ::

    video,transcript,condition
    data/test_videos/t01.mp4,hello me help you,lumiere_normale
    data/test_videos/t02.mp4,thank_you more drink,contre_jour

``transcript`` = gloses attendues séparées par des espaces (noms des signes de
config.yaml). ``condition`` est optionnel (lumière, fond, distance, signeur...)
et permet d'analyser la robustesse par condition.

    python scripts/eval_videos.py --checkpoint models/gru/best.pt \
        --annotations data/test_videos/annotations.csv --save-videos

Métriques : WER (taux d'erreur de mots), substitutions / suppressions /
insertions, phrase exacte, FPS de traitement, taux de détection des mains.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401

from slr.config import load_config, resolve
from slr.metrics import edit_operations
from slr.pipeline import build_recognizer, run_on_video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--annotations", default="data/test_videos/annotations.csv")
    ap.add_argument("--out", default="results/video_eval")
    ap.add_argument("--save-videos", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(resolve(args.annotations), newline="", encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    if not items:
        raise SystemExit("Fichier d'annotations vide.")

    rec = build_recognizer(args.checkpoint, cfg)
    rows = []
    tot = defaultdict(int)
    by_cond = defaultdict(lambda: defaultdict(int))
    for it in items:
        video = resolve(it["video"])
        ref = it["transcript"].split()
        unknown = set(ref) - set(cfg.signs)
        if unknown:
            print(f"[attention] {video.name} : gloses inconnues {unknown}")
        out_video = out / f"{video.stem}_annotated.mp4" if args.save_videos else None
        run = run_on_video(rec, video, out_video)
        s, d, i = edit_operations(ref, run.glosses)
        wer = (s + d + i) / max(len(ref), 1)
        cond = it.get("condition") or "-"
        rows.append({
            "video": video.name, "condition": cond, "reference": " ".join(ref),
            "hypothese": " ".join(run.glosses), "texte": run.text, "WER": round(wer, 3),
            "S": s, "D": d, "I": i, "exact": int(ref == run.glosses),
            "fps": round(run.fps_processing, 1), "taux_mains": round(run.hand_detection_rate, 2),
        })
        for agg in (tot, by_cond[cond]):
            agg["N"] += len(ref)
            agg["S"] += s
            agg["D"] += d
            agg["I"] += i
            agg["exact"] += int(ref == run.glosses)
            agg["videos"] += 1
        print(f"{video.name:25s} WER {wer:.2f} | réf : {' '.join(ref)} | hyp : {' '.join(run.glosses)}")

    def summary(a):
        return {
            "videos": a["videos"], "mots_reference": a["N"],
            "WER": round((a["S"] + a["D"] + a["I"]) / max(a["N"], 1), 3),
            "precision_mots": round(1 - (a["S"] + a["D"]) / max(a["N"], 1), 3),
            "substitutions": a["S"], "suppressions": a["D"], "insertions": a["I"],
            "phrases_exactes": round(a["exact"] / max(a["videos"], 1), 3),
        }

    report = {"global": summary(tot), "par_condition": {c: summary(a) for c, a in by_cond.items()},
              "checkpoint": str(args.checkpoint)}
    with open(out / "report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Résultats -> {Path(out)}")


if __name__ == "__main__":
    main()
