"""Validation croisée par signeur : mesure la généralisation (et le surapprentissage)
sans jamais utiliser le jeu de test officiel pour régler les paramètres.

Les signeurs sont répartis en K groupes. Pour chaque pli k : test = groupe k,
validation = groupe k+1 (arrêt anticipé), entraînement = les autres.
Chaque personne sert donc une fois de test, et aucune n'est à la fois en
entraînement et en évaluation.

    python scripts/cross_validate.py --model transformer --tag base
    python scripts/cross_validate.py --model transformer --tag reg \\
        --set training.dropout=0.5 training.weight_decay=0.05

Sorties : results/cv/<tag>.json et results/cv/summary.md (une ligne par réglage).
Indicateurs : accuracy et F1 macro sur les signeurs du pli (moyenne ± écart-type),
accuracy sur l'entraînement SANS augmentation et écart entraînement - test
(= surapprentissage).
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import yaml

from slr.config import _wrap, load_config, resolve
from slr.dataset import scan_dataset
from slr.evaluate import evaluate_checkpoint
from slr.train import train_model


def signer_folds(samples, k: int, seed: int) -> list[set[str]]:
    """Répartit les signeurs en k groupes d'effectifs proches (glouton)."""
    rng = np.random.default_rng(seed)
    counts: dict[str, int] = {}
    for s in samples:
        counts[s.signer] = counts.get(s.signer, 0) + 1
    signers = list(counts)
    rng.shuffle(signers)
    signers.sort(key=lambda sg: -counts[sg])
    folds, load = [set() for _ in range(k)], [0] * k
    for sg in signers:
        i = int(np.argmin(load))
        folds[i].add(sg)
        load[i] += counts[sg]
    return folds


def apply_overrides(cfg: dict, pairs: list[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for p in pairs:
        key, val = p.split("=", 1)
        node = cfg
        *path, last = key.split(".")
        for part in path:
            node = node[part]
        node[last] = yaml.safe_load(val)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="transformer")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="cle=valeur")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    base = load_config(args.config)
    cfg = _wrap(apply_overrides(dict(base), args.set))
    tag = args.tag or f"{args.model}"
    samples = scan_dataset(cfg.data.raw_dir, cfg.signs)
    folds = signer_folds(samples, args.folds, cfg.training.seed)
    work = resolve(f"results/cv/_runs/{tag}")
    out = []
    t0 = time.time()
    for k in range(args.folds):
        test_s, val_s = folds[k], folds[(k + 1) % args.folds]
        split = {
            "test": [s for s in samples if s.signer in test_s],
            "val": [s for s in samples if s.signer in val_s],
            "train": [s for s in samples if s.signer not in test_s | val_s],
        }
        ckpt = train_model(cfg, args.model, work / f"fold{k}", args.epochs, verbose=False, split=split)
        m_test = evaluate_checkpoint(ckpt, cfg, "test", work / f"fold{k}" / "eval_test", verbose=False)
        m_train = evaluate_checkpoint(ckpt, cfg, "train", work / f"fold{k}" / "eval_train", verbose=False)
        row = {"fold": k, "test_signers": sorted(test_s), "n_test": m_test["n_samples"],
               "test_acc": m_test["accuracy"], "test_f1": m_test["macro_f1"],
               "train_acc": m_train["accuracy"], "gap": m_train["accuracy"] - m_test["accuracy"],
               "best_epoch": m_test["best_epoch"]}
        out.append(row)
        print(f"[{tag}] pli {k + 1}/{args.folds} : test acc {row['test_acc']:.3f} F1 {row['test_f1']:.3f} "
              f"| train acc {row['train_acc']:.3f} | écart {row['gap']:+.3f}")
    shutil.rmtree(work, ignore_errors=True)

    def ms(key):
        v = np.array([r[key] for r in out])
        return float(v.mean()), float(v.std())

    summary = {"tag": tag, "model": args.model, "overrides": args.set, "folds": out,
               "test_acc": ms("test_acc"), "test_f1": ms("test_f1"), "train_acc": ms("train_acc"),
               "gap": ms("gap"), "minutes": (time.time() - t0) / 60}
    cv_dir = resolve("results/cv")
    cv_dir.mkdir(parents=True, exist_ok=True)
    (cv_dir / f"{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = cv_dir / "summary.md"
    if not md.exists():
        md.write_text("| Réglage | Modèle | Accuracy (CV) | F1 macro (CV) | Acc. entraînement | Écart | Paramètres modifiés |\n"
                      "|---|---|---|---|---|---|---|\n", encoding="utf-8")
    f = lambda k: f"{summary[k][0]:.3f} ± {summary[k][1]:.3f}"  # noqa: E731
    with open(md, "a", encoding="utf-8") as fh:
        fh.write(f"| {tag} | {args.model} | {f('test_acc')} | {f('test_f1')} | {f('train_acc')} | "
                 f"{summary['gap'][0]:+.3f} | {' '.join(args.set) or '-'} |\n")
    print(f"\n[{tag}] accuracy {f('test_acc')} | F1 {f('test_f1')} | écart entraînement-test {summary['gap'][0]:+.3f}")


if __name__ == "__main__":
    main()
