"""Dessin des landmarks et du panneau d'information (OpenCV)."""
from __future__ import annotations

import cv2
import numpy as np

from .landmarks import split_raw
from .sign_help import SignGuide, ascii_text

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
POSE_CONNECTIONS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (9, 10), (11, 23), (12, 24), (23, 24)]

COL_LEFT = (255, 140, 40)    # main gauche du signeur (BGR)
COL_RIGHT = (60, 80, 255)    # main droite du signeur
COL_POSE = (200, 200, 200)
COL_OK = (80, 200, 80)
COL_WARN = (0, 190, 255)
COL_TEXT = (240, 240, 240)
COL_PANEL = (32, 32, 36)


def _to_px(pts: np.ndarray, w: int, h: int) -> np.ndarray:
    # coordonnées en « hauteurs d'image » -> pixels
    return np.stack([pts[:, 0] * h, pts[:, 1] * h], axis=1).astype(int)


def draw_landmarks(frame: np.ndarray, raw: np.ndarray, thickness: int = 2) -> np.ndarray:
    """Dessine corps (haut) + mains à partir d'un vecteur brut (258,)."""
    h, w = frame.shape[:2]
    pose, lh, rh = split_raw(raw)
    if np.any(pose[:, :2] != 0):
        p = _to_px(pose[:, :2], w, h)
        vis = pose[:, 3]
        for a, b in POSE_CONNECTIONS:
            if vis[a] > 0.5 and vis[b] > 0.5:
                cv2.line(frame, tuple(p[a]), tuple(p[b]), COL_POSE, thickness, cv2.LINE_AA)
    for hand, col in ((lh, COL_LEFT), (rh, COL_RIGHT)):
        if not np.any(hand != 0):
            continue
        p = _to_px(hand[:, :2], w, h)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, tuple(p[a]), tuple(p[b]), col, thickness, cv2.LINE_AA)
        for q in p:
            cv2.circle(frame, tuple(q), 3, (255, 255, 255), -1, cv2.LINE_AA)
    return frame


def _wrap(text: str, max_chars: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        if len(cur) + len(word) + 1 > max_chars:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        lines.append(cur)
    return lines


def draw_panel(frame: np.ndarray, signs: list[str], probs: np.ndarray | None, state: str,
               sentence: str, glosses: str, fps: float, conf_threshold: float,
               last_word: str | None = None, panel_w: int = 380) -> np.ndarray:
    """Ajoute un panneau latéral : état, top-5 des probabilités, phrase construite."""
    h = frame.shape[0]
    panel = np.full((h, panel_w, 3), COL_PANEL, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    y = 34
    cv2.putText(panel, "ASL Sign Recognition", (14, y), font, 0.7, COL_TEXT, 2, cv2.LINE_AA)
    y += 30
    state_col = COL_OK if state == "MOT VALIDE" else COL_WARN if state == "SIGNE EN COURS" else (160, 160, 160)
    cv2.putText(panel, f"Etat : {state}", (14, y), font, 0.55, state_col, 1, cv2.LINE_AA)
    cv2.putText(panel, f"{fps:4.1f} FPS", (panel_w - 100, y), font, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    y += 28

    if probs is not None:
        order = np.argsort(probs)[::-1][:5]
        for i in order:
            bar_w = int((panel_w - 150) * probs[i])
            col = COL_OK if probs[i] >= conf_threshold else (120, 120, 120)
            cv2.putText(panel, signs[i], (14, y + 13), font, 0.5, COL_TEXT, 1, cv2.LINE_AA)
            cv2.rectangle(panel, (120, y), (120 + bar_w, y + 16), col, -1)
            cv2.putText(panel, f"{probs[i]:.2f}", (126 + bar_w, y + 13), font, 0.45, COL_TEXT, 1, cv2.LINE_AA)
            y += 26
        # seuil de confiance
        x_thr = 120 + int((panel_w - 150) * conf_threshold)
        cv2.line(panel, (x_thr, y - 26 * len(order)), (x_thr, y - 6), (0, 0, 255), 1)
    else:
        cv2.putText(panel, "En attente des mains...", (14, y + 13), font, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
        y += 26 * 5
    y += 16

    if last_word:
        cv2.putText(panel, f"+ {last_word.upper()}", (14, y + 12), font, 0.8, COL_OK, 2, cv2.LINE_AA)
    y += 40
    cv2.putText(panel, "Gloses :", (14, y), font, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    y += 22
    for line in _wrap(glosses or "-", 30)[-3:]:
        cv2.putText(panel, line, (14, y), font, 0.5, COL_TEXT, 1, cv2.LINE_AA)
        y += 22
    y += 8
    cv2.putText(panel, "Texte :", (14, y), font, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    y += 26
    for line in _wrap(sentence or "-", 24)[-4:]:
        cv2.putText(panel, line, (14, y), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        y += 30

    help_txt = "q quitter | c effacer | u annuler | s parler | h aide"
    cv2.putText(panel, help_txt, (14, h - 14), font, 0.42, (150, 150, 150), 1, cv2.LINE_AA)
    return np.hstack([frame, panel])


def draw_help(frame: np.ndarray, signs: list[str], guide: SignGuide, current: str | None = None,
              accepted: str | None = None) -> np.ndarray:
    """Superpose le guide des signes sur l'image (coin supérieur gauche).

    Le signe en cours de reconnaissance est surligné en orange, le dernier mot
    validé en vert : la personne qui teste voit ce que le système comprend.
    """
    items = guide.items(signs)
    if not items:
        return frame
    font = cv2.FONT_HERSHEY_SIMPLEX
    h, w = frame.shape[:2]
    scale = max(0.42, min(0.55, h / 1300))
    line_h = int(32 * scale / 0.55)

    def width(t: str, thick: int = 1) -> int:
        return cv2.getTextSize(t, font, scale, thick)[0][0]

    gloss_w = max(width(g.upper().replace("_", " "), 2) for g, _ in items) + 18
    # sur une petite image (640 px), le guide peut prendre presque toute la largeur
    avail = int(w * (0.92 if w < 900 else 0.62)) - gloss_w - 24
    lines = []
    for gloss, desc in items:
        text = ascii_text(desc)
        if width(text) > avail:
            while text and width(text + "...") > avail:
                text = text[:-1]
            text = text.rstrip() + "..."
        lines.append((gloss, text))
    box_w = min(w - 20, gloss_w + 24 + max(width(t) for _, t in lines))
    box_w = max(box_w, width("GUIDE DES SIGNES (h pour masquer)") + 24)
    box_h = line_h * (len(lines) + 2) + 16
    x0, y0 = 10, 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (20, 20, 24), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, dst=frame)

    y = y0 + line_h
    cv2.putText(frame, "GUIDE DES SIGNES (h pour masquer)", (x0 + 12, y), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    for gloss, text in lines:
        y += line_h
        if gloss == accepted:
            col = COL_OK
        elif gloss == current:
            col = COL_WARN
        else:
            col = COL_TEXT
        cv2.putText(frame, gloss.upper().replace("_", " "), (x0 + 12, y), font, scale, col, 2, cv2.LINE_AA)
        cv2.putText(frame, text, (x0 + 12 + gloss_w, y), font, scale, col, 1, cv2.LINE_AA)
    if guide.tip:
        y += line_h
        cv2.putText(frame, ascii_text(guide.tip), (x0 + 12, y), font, scale * 0.95, (170, 210, 255), 1, cv2.LINE_AA)
    return frame
