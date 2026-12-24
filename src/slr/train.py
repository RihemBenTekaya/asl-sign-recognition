"""Entraînement d'un classifieur de signes.

Exemple ::

    python -m slr.train --model gru
    python -m slr.train --model transformer --epochs 60

Sorties dans ``models/<modèle>/`` : best.pt, history.json, curves.png, split.json.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import load_config, resolve, set_seed
from .dataset import FeatureStandardizer, SignDataset, save_split, scan_dataset, split_samples
from .features import feature_dim
from .models import build_model, count_parameters, save_checkpoint


def _run_epoch(model, loader, criterion, optimizer=None, device="cpu"):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / max(n, 1), correct / max(n, 1)


def train_model(cfg, model_name: str | None = None, out_dir: str | Path | None = None,
                epochs: int | None = None, verbose: bool = True, split: dict | None = None) -> Path:
    """Entraîne un modèle et renvoie le chemin du meilleur checkpoint."""
    tcfg = cfg.training
    model_name = model_name or tcfg.model
    epochs = epochs or tcfg.epochs
    out_dir = resolve(out_dir or f"models/{model_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(tcfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if split is None:  # sinon : découpage fourni (validation croisée)
        samples = scan_dataset(cfg.data.raw_dir, cfg.signs)
        if not samples:
            raise SystemExit(f"Aucune séquence trouvée dans {resolve(cfg.data.raw_dir)} — lancez d'abord la collecte.")
        split = split_samples(samples, tcfg.split, tcfg.seed)
    samples = [s for part in split.values() for s in part]
    save_split(split, out_dir / "split.json")
    if verbose:
        print(f"Séquences : {len(samples)} | train {len(split['train'])} | val {len(split['val'])} "
              f"| test {len(split['test'])}")
        print("Par classe :", dict(Counter(s.sign for s in samples)))

    train_ds = SignDataset(split["train"], cfg, None, train=True, seed=tcfg.seed)
    # standardisation calculée sur le train non augmenté
    std = FeatureStandardizer().fit(np.stack([train_ds.features(i, augment=False) for i in range(len(train_ds))]))
    train_ds.std = std
    val_ds = SignDataset(split["val"], cfg, std, train=False)

    train_dl = DataLoader(train_ds, batch_size=tcfg.batch_size, shuffle=True, drop_last=len(train_ds) > tcfg.batch_size)
    val_dl = DataLoader(val_ds, batch_size=tcfg.batch_size)

    in_dim = feature_dim(cfg.features.use_velocity)
    model = build_model(model_name, in_dim, len(cfg.signs), tcfg.hidden, tcfg.dropout).to(device)
    if verbose:
        print(f"Modèle {model_name} : {count_parameters(model):,} paramètres — device {device}")

    weight = None
    if tcfg.get("class_weights", False):
        # classes déséquilibrées (ex. beaucoup de « nothing ») : poids ~ 1/sqrt(effectif)
        counts = np.bincount([s.label for s in split["train"]], minlength=len(cfg.signs)).astype(np.float32)
        w = 1.0 / np.sqrt(np.maximum(counts, 1))
        weight = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=tcfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    history, best_val, best_epoch, wait = [], float("inf"), 0, 0
    ckpt_path = out_dir / "best.pt"
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = _run_epoch(model, train_dl, criterion, optimizer, device)
        va_loss, va_acc = _run_epoch(model, val_dl, criterion, None, device)
        scheduler.step(va_loss)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "lr": optimizer.param_groups[0]["lr"]})
        if verbose:
            print(f"[{epoch:3d}/{epochs}] train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
                  f"val loss {va_loss:.3f} acc {va_acc:.3f}")
        if va_loss < best_val - 1e-4:
            best_val, best_epoch, wait = va_loss, epoch, 0
            save_checkpoint(ckpt_path, model, model_name, cfg.signs, in_dim, std.state_dict(), cfg,
                            extra={"epoch": epoch, "val_acc": va_acc, "val_loss": va_loss})
        else:
            wait += 1
            if wait >= tcfg.patience:
                if verbose:
                    print(f"Early stopping (meilleure époque : {best_epoch})")
                break

    with open(out_dir / "history.json", "w") as f:
        json.dump({"history": history, "best_epoch": best_epoch, "train_time_s": time.time() - t0}, f, indent=1)
    plot_history(history, out_dir / "curves.png", title=model_name)
    if verbose:
        print(f"Meilleur modèle -> {ckpt_path}")
    return ckpt_path


def plot_history(history: list[dict], path: Path, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for key, label in (("train", "train"), ("val", "validation")):
        axes[0].plot(ep, [h[f"{key}_loss"] for h in history], label=label)
        axes[1].plot(ep, [h[f"{key}_acc"] for h in history], label=label)
    axes[0].set_title("Loss"), axes[1].set_title("Accuracy")
    for ax in axes:
        ax.set_xlabel("époque"), ax.grid(alpha=0.3), ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Entraînement d'un classifieur de signes ASL")
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None, help="mlp | lstm | gru | cnn1d | transformer")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-eval", action="store_true", help="ne pas évaluer sur le test à la fin")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ckpt = train_model(cfg, args.model, args.out, args.epochs)
    if not args.no_eval:
        from .evaluate import evaluate_checkpoint

        evaluate_checkpoint(ckpt, cfg)


if __name__ == "__main__":
    main()
