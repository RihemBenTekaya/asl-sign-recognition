"""Contrôle qualité du dataset (à lancer avant chaque entraînement).

    python scripts/inspect_dataset.py

Produit dans results/dataset/ :
  * summary.csv        nombre de séquences par signeur x signe ;
  * quality.csv        taux de détection des mains / du corps par séquence ;
  * suspects.csv       séquences à vérifier ou réenregistrer (mains peu détectées,
                       séquence quasi immobile pour un signe dynamique) ;
  * trajectories.png   trajectoires moyennes du poignet dominant par signe.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from slr.config import load_config, resolve
from slr.dataset import load_raw, scan_dataset
from slr.features import N_BODY, sequence_features
from slr.landmarks import hand_presence, pose_presence
from slr.tracking import clean_sequence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--min-hand-rate", type=float, default=0.6)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = resolve("results/dataset")
    out.mkdir(parents=True, exist_ok=True)

    samples = scan_dataset(cfg.data.raw_dir, cfg.signs)
    if not samples:
        raise SystemExit("Dataset vide.")

    counts = defaultdict(lambda: defaultdict(int))
    rows, suspects = [], []
    traj = defaultdict(list)
    nb = N_BODY * 2
    for s in samples:
        raw = load_raw(s, cfg.data.raw_dir, cfg.data.seq_len)
        counts[s.signer][s.sign] += 1
        hand_rate = float(hand_presence(raw).any(axis=1).mean())
        pose_rate = float(pose_presence(raw).mean())
        feats = sequence_features(clean_sequence(raw, cfg.tracking), use_velocity=False)
        right = feats[:, nb + 42: nb + 84].reshape(len(feats), 21, 2)[:, 0]  # poignet droit (repère corps)
        left = feats[:, nb: nb + 42].reshape(len(feats), 21, 2)[:, 0]
        # main dominante = celle qui bouge le plus
        motion_r = np.abs(np.diff(right, axis=0)).sum()
        motion_l = np.abs(np.diff(left, axis=0)).sum()
        motion = max(motion_r, motion_l)
        traj[s.sign].append(right if motion_r >= motion_l else left)
        rows.append([s.path, s.signer, s.sign, f"{hand_rate:.2f}", f"{pose_rate:.2f}", f"{motion:.2f}"])
        reasons = []
        if s.sign != "nothing" and hand_rate < args.min_hand_rate:
            reasons.append(f"mains détectées sur {hand_rate:.0%} des frames")
        if pose_rate < 0.8:
            reasons.append(f"corps détecté sur {pose_rate:.0%} des frames")
        if s.sign not in ("nothing",) and motion < 0.3:
            reasons.append("très peu de mouvement")
        if reasons:
            suspects.append([s.path, s.sign, "; ".join(reasons)])

    signers = sorted(counts)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["signe", *signers, "total"])
        for sign in cfg.signs:
            vals = [counts[sg][sign] for sg in signers]
            w.writerow([sign, *vals, sum(vals)])
    with open(out / "quality.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fichier", "signeur", "signe", "taux_mains", "taux_corps", "mouvement"])
        w.writerows(rows)
    with open(out / "suspects.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fichier", "signe", "raison"])
        w.writerows(suspects)

    # trajectoires moyennes
    signs = [s for s in cfg.signs if traj[s]]
    cols = 4
    rows_n = int(np.ceil(len(signs) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.2 * cols, 3.2 * rows_n), squeeze=False,
                             sharex=True, sharey=True)
    for ax, sign in zip(axes.flat, signs):
        for t in traj[sign][:15]:
            m = np.any(t != 0, axis=1)
            ax.plot(t[m, 0], t[m, 1], alpha=0.35)
        ax.scatter([0], [0], c="k", marker="+")  # centre des épaules
        ax.set_title(f"{sign} (n={len(traj[sign])})", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(signs):]:
        ax.axis("off")
    axes[0, 0].invert_yaxis()  # axes partagés : une seule inversion (y vers le bas comme l'image)
    fig.suptitle("Trajectoires du poignet dominant (repère corporel)")
    fig.tight_layout()
    fig.savefig(out / "trajectories.png", dpi=110)

    print(f"{len(samples)} séquences, {len(signers)} signeur(s)")
    for sign in cfg.signs:
        print(f"  {sign:12s} " + " ".join(f"{sg}={counts[sg][sign]:3d}" for sg in signers))
    print(f"{len(suspects)} séquence(s) suspecte(s) -> {out / 'suspects.csv'}")


if __name__ == "__main__":
    main()
