"""Interface web moderne : webcam en direct, entraînement, analyse vidéo, comparaison.

    python apps/web_app.py                 # puis ouvrir http://127.0.0.1:8000

Le navigateur filme la webcam et envoie les images au serveur par WebSocket ;
le serveur applique le même moteur que live_app (SignRecognizer) et renvoie
l'état, les probabilités, la phrase et les landmarks à dessiner.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from slr.config import load_config  # noqa: E402
from slr.inference import FrameResult, SignRecognizer  # noqa: E402
from slr.landmarks import split_raw  # noqa: E402
from slr.metrics import parse_glosses, word_error_rate  # noqa: E402
from slr.pipeline import build_recognizer, run_on_video  # noqa: E402
from slr.sign_help import load_guide  # noqa: E402

WEB_DIR = Path(__file__).resolve().parent / "web"
DEFAULT_MODEL = "transformer"
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

app = FastAPI(title="ASL Sign Recognition")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
jobs: dict[str, dict] = {}


def checkpoints() -> dict[str, Path]:
    """Modèles disponibles ; le navigateur ne choisit que parmi ces noms."""
    return {p.parent.name: p for p in sorted((ROOT / "models").glob("*/best.pt"))}


def resolve_model(name: str) -> Path:
    found = checkpoints()
    if not found:
        raise HTTPException(500, "Aucun modèle entraîné (models/<modèle>/best.pt)")
    return found.get(name) or found.get(DEFAULT_MODEL) or next(iter(found.values()))


def frame_payload(res: FrameResult, rec: SignRecognizer, aspect: float) -> dict:
    """Résultat d'une frame au format JSON (coordonnées normalisées 0..1)."""
    pose, lh, rh = split_raw(res.clean)

    def points(arr: np.ndarray) -> list:
        if not np.any(arr):
            return []
        return [[round(float(p[0]) / aspect, 4), round(float(p[1]), 4)] for p in arr]

    top = []
    if res.probs is not None:
        top = [{"sign": rec.signs[i], "p": round(float(res.probs[i]), 3)}
               for i in np.argsort(res.probs)[::-1][:5]]
    return {
        "state": res.state,
        "top": top,
        "emitted": res.emitted,
        "confidence": round(res.top_conf, 3),
        "events": [{"gloss": e.gloss, "confidence": round(e.confidence, 2)} for e in rec.sentence.events],
        "text": rec.sentence.text(),
        "landmarks": {"pose": points(pose), "left": points(lh), "right": points(rh)},
    }


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/info")
def info():
    cfg = load_config()
    guide = load_guide()
    comparison = ROOT / "results" / "comparison.json"
    return {
        "models": list(checkpoints()),
        "default_model": DEFAULT_MODEL,
        "guide": [{"sign": s, "description": d} for s, d in guide.items(cfg.signs)],
        "tip": guide.tip,
        "threshold": cfg.inference.conf_threshold,
        "min_stable": cfg.inference.min_stable,
        "comparison": json.loads(comparison.read_text(encoding="utf-8")) if comparison.exists() else [],
    }


@app.websocket("/ws")
async def live(ws: WebSocket, model: str = DEFAULT_MODEL):
    """Une session webcam : un moteur (et son suivi temporel) par connexion."""
    await ws.accept()
    rec = await asyncio.to_thread(lambda: build_recognizer(resolve_model(model), load_config()))
    start = time.perf_counter()
    try:
        await ws.send_json({"ready": True})
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("text"):
                cmd = json.loads(msg["text"])
                if cmd.get("cmd") == "clear":
                    rec.sentence.clear()
                    rec.last_emitted = None
                elif cmd.get("cmd") == "undo":
                    rec.sentence.undo()
                    rec.last_emitted = None
                elif cmd.get("cmd") == "settings":
                    rec.set_params(conf_threshold=float(cmd["threshold"]), min_stable=int(cmd["min_stable"]))
                continue
            frame = cv2.imdecode(np.frombuffer(msg["bytes"], np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                await ws.send_json({"error": "image illisible"})
                continue
            ts = int((time.perf_counter() - start) * 1000)
            res = await asyncio.to_thread(rec.process_frame, frame, ts)
            await ws.send_json(frame_payload(res, rec, frame.shape[1] / frame.shape[0]))
    except WebSocketDisconnect:
        pass
    finally:
        rec.extractor.close()


def analyze_job(job: dict, video: Path, model: Path, threshold: float, reference: str) -> None:
    rec = None
    try:
        rec = build_recognizer(model, load_config())
        rec.set_params(conf_threshold=threshold)
        run = run_on_video(rec, video, progress=lambda p: job.update(progress=p))
        if not run.n_frames:
            raise ValueError("Vidéo illisible ou vide")
        probs = np.nan_to_num(run.prob_track, nan=0.0)
        step = max(1, len(probs) // 300)  # courbe allégée pour le navigateur
        tracks = {s: [round(float(v), 3) for v in probs[::step, i]]
                  for i, s in enumerate(rec.signs) if s != "nothing" and probs[:, i].max() > 0.3}
        job["result"] = {
            "text": run.text,
            "events": [{"gloss": e.gloss, "start": round(e.start_s, 2), "end": round(e.end_s, 2),
                        "confidence": round(e.confidence, 2)} for e in run.events],
            "fps": round(run.fps_processing, 1),
            "hands": round(run.hand_detection_rate, 3),
            "wer": round(word_error_rate(parse_glosses(reference, rec.signs), run.glosses), 2) if reference.strip() else None,
            "times": [round(float(t), 2) for t in run.times[::step]],
            "tracks": tracks,
        }
    except Exception as exc:
        job["error"] = str(exc)
    finally:
        if rec is not None:
            rec.extractor.close()
        video.unlink(missing_ok=True)


@app.post("/api/analyze")
def analyze(video: UploadFile = File(...), model: str = Form(DEFAULT_MODEL),
            threshold: float = Form(0.7), reference: str = Form("")):
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(400, "Format non pris en charge (mp4, mov, avi, mkv, webm)")
    path = resolve_model(model)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        while chunk := video.file.read(1 << 20):
            tmp.write(chunk)
    job_id = uuid.uuid4().hex
    jobs[job_id] = {"progress": 0.0}
    threading.Thread(target=analyze_job, args=(jobs[job_id], Path(tmp.name), path, threshold, reference),
                     daemon=True).start()
    return {"job": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Analyse inconnue")
    if "result" in job or "error" in job:
        jobs.pop(job_id, None)
    return job


def main():
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    print(f"Ouvrez http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
