"""Interface web : analyse d'une vidéo (ex. la vidéo inédite de la soutenance).

    streamlit run apps/streamlit_app.py

Charger une vidéo -> transcription (gloses + texte), chronologie des signes
reconnus, courbes de confiance, vidéo annotée téléchargeable.
Pour la webcam en temps réel, utiliser apps/live_app.py.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from slr.config import load_config  # noqa: E402
from slr.metrics import parse_glosses, word_error_rate  # noqa: E402
from slr.pipeline import build_recognizer, run_on_video  # noqa: E402
from slr.sign_help import load_guide  # noqa: E402

st.set_page_config(page_title="ASL Sign Recognition", layout="wide")
st.title("ASL Sign Recognition — analyse de vidéo")

cfg = load_config()
ckpts = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "models").glob("*/best.pt"))
if not ckpts:
    st.error("Aucun modèle entraîné trouvé (models/<modèle>/best.pt). Lancez d'abord l'entraînement.")
    st.stop()

with st.sidebar:
    st.header("Modèle")
    ckpt = st.selectbox("Checkpoint", ckpts, index=next((i for i, c in enumerate(ckpts) if "transformer" in c), 0))
    st.header("Décision")
    thr = st.slider("Seuil de confiance", 0.3, 0.99, float(cfg.inference.conf_threshold), 0.01)
    min_stable = st.slider("Prédictions stables requises", 1, 10, int(cfg.inference.min_stable))
    cooldown = st.slider("Période réfractaire (frames)", 0, 40, int(cfg.inference.cooldown_frames))
    st.header("Référence (optionnel)")
    reference = st.text_input("Gloses attendues", placeholder="hello me help you",
                              help="Pour calculer le taux d'erreur de mots (WER)")
    guide = load_guide()
    with st.expander("Guide des signes", expanded=False):
        for gloss, desc in guide.items(cfg.signs):
            st.markdown(f"**{gloss.upper().replace('_', ' ')}** — {desc}")
        if guide.tip:
            st.caption(guide.tip)


@st.cache_resource(show_spinner="Chargement de MediaPipe et du modèle...")
def get_recognizer(path: str):
    return build_recognizer(ROOT / path, load_config())


uploaded = st.file_uploader("Vidéo à analyser", type=["mp4", "mov", "avi", "mkv", "webm"])
if uploaded and st.button("Analyser", type="primary"):
    rec = get_recognizer(ckpt)
    rec.set_params(conf_threshold=thr, min_stable=min_stable, cooldown_frames=cooldown)
    tmp = Path(tempfile.mkdtemp())
    src = tmp / uploaded.name
    src.write_bytes(uploaded.getbuffer())
    out_video = tmp / f"{src.stem}_annotated.mp4"
    bar = st.progress(0.0, text="Analyse en cours...")
    run = run_on_video(rec, src, out_video, progress=lambda p: bar.progress(p, text=f"Analyse {p:.0%}"))
    bar.empty()
    st.session_state["run"] = run
    st.session_state["video"] = out_video.read_bytes() if out_video.exists() else None
    st.session_state["signs"] = rec.signs

run = st.session_state.get("run")
if run:
    signs = st.session_state["signs"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Signes reconnus", len(run.glosses))
    c2.metric("FPS de traitement", f"{run.fps_processing:.1f}")
    c3.metric("Mains détectées", f"{run.hand_detection_rate:.0%}")
    if reference.strip():
        wer = word_error_rate(parse_glosses(reference, signs), run.glosses)
        c4.metric("WER", f"{wer:.2f}")

    st.subheader("Transcription")
    st.markdown(f"**Gloses :** `{' '.join(g.upper() for g in run.glosses) or '—'}`")
    st.markdown(f"### {run.text or '—'}")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Vidéo annotée")
        if st.session_state.get("video"):
            st.video(st.session_state["video"])
            st.download_button("Télécharger la vidéo annotée", st.session_state["video"],
                               file_name="annotated.mp4", mime="video/mp4")
    with right:
        st.subheader("Chronologie")
        st.dataframe(
            [{"#": i + 1, "signe": e.gloss, "début (s)": round(e.start_s, 2), "validé à (s)": round(e.end_s, 2),
              "confiance": round(e.confidence, 2)} for i, e in enumerate(run.events)],
            hide_index=True,
        )

    st.subheader("Confiance par signe au cours du temps")
    probs = np.nan_to_num(run.prob_track, nan=0.0)
    if len(probs):
        used = [i for i, s in enumerate(signs) if probs[:, i].max() > 0.3]
        st.line_chart({signs[i]: probs[:, i] for i in used} | {"t (s)": run.times}, x="t (s)")
else:
    st.info("Chargez une vidéo puis cliquez sur « Analyser ».")
