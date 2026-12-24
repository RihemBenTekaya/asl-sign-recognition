"""Évaluation d'un modèle sur le jeu de test (séquences isolées).

Exemple ::

    python -m slr.evaluate --checkpoint models/gru/best.pt

Produit dans ``results/<modèle>/`` : metrics.json, classification_report.txt,
confusion_matrix.png, errors.csv (séquences mal classées, pour l'analyse d'erreurs).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .config import load_config, resolve
from .dataset import FeatureStandardizer, SignDataset, load_split
from .models import count_parameters, load_checkpoint


@torch.no_grad()
def predict_dataset(model, ds) -> np.ndarray:
    probs = []
    for i in range(len(ds)):
        x, _ = ds[i]
        probs.append(torch.softmax(model(x[None]), -1)[0].numpy())
    return np.stack(probs)


@torch.no_grad()
def measure_latency(model, in_dim: int, seq_len: int, n: int = 50) -> float:
    """Latence moyenne (ms) d'une prédiction sur CPU, batch de 1."""
    x = torch.randn(1, seq_len, in_dim)
    for _ in range(5):
        model(x)
    t0 = time.perf_counter()
    for _ in range(n):
        model(x)
    return (time.perf_counter() - t0) / n * 1000


def plot_confusion(cm: np.ndarray, labels: list[str], path: Path, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(0.6 * len(labels) + 3, 0.6 * len(labels) + 2.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("Prédit"), ax.set_ylabel("Réel"), ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate_checkpoint(ckpt_path: str | Path, cfg, split_name: str = "test",
                        out_dir: str | Path | None = None, verbose: bool = True) -> dict:
    ckpt_path = resolve(ckpt_path)
    model, ckpt = load_checkpoint(ckpt_path)
    split = load_split(ckpt_path.parent / "split.json")
    samples = split[split_name]
    signs = ckpt["signs"]
    out_dir = resolve(out_dir or f"results/{ckpt['model_name']}")
    out_dir.mkdir(parents=True, exist_ok=True)

    std = FeatureStandardizer.from_state(ckpt["standardizer"])
    ds = SignDataset(samples, cfg, std, train=False)
    probs = predict_dataset(model, ds)
    y_true = np.array([s.label for s in samples])
    y_pred = probs.argmax(1)
    top3 = np.mean([y in np.argsort(p)[-3:] for y, p in zip(y_true, probs)])
    labels_idx = list(range(len(signs)))

    metrics = {
        "model": ckpt["model_name"],
        "split": split_name,
        "n_samples": int(len(samples)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels_idx, zero_division=0)),
        "top3_accuracy": float(top3),
        "n_params": count_parameters(model),
        "latency_ms": measure_latency(model, ckpt["in_dim"], ckpt["seq_len"]),
        "best_epoch": ckpt["extra"].get("epoch"),
    }
    report = classification_report(y_true, y_pred, labels=labels_idx, target_names=signs, zero_division=0, digits=3)
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    (out_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    plot_confusion(cm, signs, out_dir / "confusion_matrix.png",
                   title=f"{ckpt['model_name']} — acc {metrics['accuracy']:.3f}")
    with open(out_dir / "errors.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fichier", "signeur", "reel", "predit", "confiance"])
        for s, p, yp in zip(samples, probs, y_pred):
            if yp != s.label:
                w.writerow([s.path, s.signer, s.sign, signs[yp], f"{p[yp]:.3f}"])

    if verbose:
        print(report)
        print(json.dumps(metrics, indent=2))
        print(f"Résultats -> {out_dir}")
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Évaluation d'un modèle sur le jeu de test")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    evaluate_checkpoint(args.checkpoint, load_config(args.config), args.split, args.out)


if __name__ == "__main__":
    main()
