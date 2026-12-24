"""Étude comparative : entraîne et évalue plusieurs architectures sur le même découpage.

    python scripts/compare_models.py
    python scripts/compare_models.py --models mlp gru transformer --epochs 60

Produit results/comparison.md (tableau prêt pour le rapport) et results/comparison.png.
"""
from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from slr.config import load_config, resolve
from slr.evaluate import evaluate_checkpoint
from slr.train import train_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mlp", "lstm", "gru", "cnn1d", "transformer"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    results = []
    for name in args.models:
        print(f"\n===== {name} =====")
        ckpt = train_model(cfg, name, epochs=args.epochs, verbose=False)
        hist = json.loads((ckpt.parent / "history.json").read_text())
        m = evaluate_checkpoint(ckpt, cfg, verbose=False)
        m["train_time_s"] = hist["train_time_s"]
        results.append(m)
        print(f"acc {m['accuracy']:.3f} | F1 {m['macro_f1']:.3f} | {m['latency_ms']:.2f} ms")

    out = resolve("results")
    out.mkdir(exist_ok=True)
    lines = [
        f"Découpage : `{cfg.training.split.mode}` — seed {cfg.training.seed}\n",
        "| Modèle | Accuracy | F1 macro | Top-3 | Paramètres | Latence CPU (ms) | Entraînement (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in results:
        lines.append(f"| {m['model']} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | {m['top3_accuracy']:.3f} "
                     f"| {m['n_params']:,} | {m['latency_ms']:.2f} | {m['train_time_s']:.0f} |")
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "comparison.json").write_text(json.dumps(results, indent=2))

    fig, ax = plt.subplots(figsize=(7, 3.5))
    names = [m["model"] for m in results]
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], [m["accuracy"] for m in results], 0.4, label="Accuracy")
    ax.bar([i + 0.2 for i in x], [m["macro_f1"] for m in results], 0.4, label="F1 macro")
    ax.set_xticks(list(x), names)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Comparaison des modèles (jeu de test)")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=130)
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
