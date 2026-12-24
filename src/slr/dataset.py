"""Chargement du dataset de séquences, découpage train/val/test et Dataset PyTorch.

Organisation attendue sur disque ::

    data/raw/<signeur>/<signe>/<id>.npy      # tableau (seq_len, 258)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .augment import augment_sequence
from .config import resolve
from .features import resample_sequence, sequence_features
from .landmarks import RAW_DIM
from .tracking import clean_sequence


@dataclass
class Sample:
    path: str
    label: int
    sign: str
    signer: str


def scan_dataset(raw_dir: str | Path, signs: list[str]) -> list[Sample]:
    """Liste tous les fichiers .npy dont le dossier de signe appartient au vocabulaire."""
    raw_dir = resolve(raw_dir)
    label_of = {s: i for i, s in enumerate(signs)}
    samples = []
    for f in sorted(raw_dir.glob("*/*/*.npy")):
        sign, signer = f.parent.name, f.parent.parent.name
        if sign in label_of:
            samples.append(Sample(str(f.relative_to(raw_dir)), label_of[sign], sign, signer))
    return samples


def split_samples(samples: list[Sample], split_cfg, seed: int) -> dict[str, list[Sample]]:
    """Découpe train / val / test.

    * ``random`` : découpage stratifié par classe ;
    * ``signer`` : les signeurs listés dans ``test_signers`` forment le test
      (évaluation *inter-signeur*, la plus exigeante pour la généralisation) ;
    * ``signer_random`` : une partie des signeurs, tirés au hasard, forme le test
      (et une autre la validation) — adapté aux datasets publics à nombreux
      signeurs (ASL Citizen) : aucun signeur de test n'est vu à l'entraînement.
    """
    labels = [s.label for s in samples]
    if split_cfg.mode == "signer":
        test_signers = set(split_cfg.test_signers)
        if not test_signers:
            raise ValueError("split.mode=signer nécessite split.test_signers")
        test = [s for s in samples if s.signer in test_signers]
        rest = [s for s in samples if s.signer not in test_signers]
        train, val = train_test_split(rest, test_size=split_cfg.val, random_state=seed,
                                      stratify=[s.label for s in rest])
    elif split_cfg.mode == "signer_random":
        rng = np.random.default_rng(seed)
        signers = sorted({s.signer for s in samples})
        rng.shuffle(signers)
        n = len(samples)
        count = {sg: sum(1 for s in samples if s.signer == sg) for sg in signers}
        groups, acc, target = {"test": set(), "val": set()}, 0, split_cfg.test * n
        it = iter(signers)
        for name, frac in (("test", split_cfg.test), ("val", split_cfg.val)):
            acc, target = 0, frac * n
            for sg in it:
                groups[name].add(sg)
                acc += count[sg]
                if acc >= target:
                    break
        test = [s for s in samples if s.signer in groups["test"]]
        val = [s for s in samples if s.signer in groups["val"]]
        train = [s for s in samples if s.signer not in groups["test"] | groups["val"]]
    elif split_cfg.mode == "random":
        rest, test = train_test_split(samples, test_size=split_cfg.test, random_state=seed, stratify=labels)
        val_frac = split_cfg.val / (1 - split_cfg.test)
        train, val = train_test_split(rest, test_size=val_frac, random_state=seed,
                                      stratify=[s.label for s in rest])
    else:
        raise ValueError(f"split.mode inconnu : {split_cfg.mode}")
    return {"train": train, "val": val, "test": test}


def save_split(split: dict[str, list[Sample]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: [asdict(s) for s in v] for k, v in split.items()}, f, indent=1)


def load_split(path: Path) -> dict[str, list[Sample]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {k: [Sample(**s) for s in v] for k, v in data.items()}


def load_raw(sample: Sample, raw_dir: str | Path, seq_len: int) -> np.ndarray:
    arr = np.load(resolve(raw_dir) / sample.path).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] != RAW_DIM:
        raise ValueError(f"{sample.path}: forme {arr.shape}, attendu (T, {RAW_DIM})")
    return resample_sequence(arr, seq_len) if len(arr) != seq_len else arr


class FeatureStandardizer:
    """Standardisation (x - mu) / sigma calculée sur le train uniquement."""

    def __init__(self, mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.mean, self.std = mean, std

    def fit(self, feats: np.ndarray) -> "FeatureStandardizer":
        flat = feats.reshape(-1, feats.shape[-1])
        self.mean = flat.mean(0).astype(np.float32)
        self.std = (flat.std(0) + 1e-6).astype(np.float32)
        return self

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, state: dict) -> "FeatureStandardizer":
        return cls(np.asarray(state["mean"], np.float32), np.asarray(state["std"], np.float32))


try:
    import torch
    from torch.utils.data import Dataset

    class SignDataset(Dataset):
        """Dataset PyTorch : séquence brute -> (augmentation) -> features -> standardisation."""

        def __init__(self, samples: list[Sample], cfg, standardizer: FeatureStandardizer | None,
                     train: bool = False, seed: int = 0):
            self.samples, self.cfg, self.std = samples, cfg, standardizer
            self.train = train and cfg.training.augment.enabled
            self.rng = np.random.default_rng(seed)
            # séquences nettoyées (tracking) gardées en mémoire : le dataset est petit
            self.raw = [clean_sequence(load_raw(s, cfg.data.raw_dir, cfg.data.seq_len), cfg.tracking)
                        for s in samples]
            # indices utiles aux « négatifs partiels » (voir __getitem__)
            self.nothing_label = cfg.signs.index("nothing") if "nothing" in cfg.signs else None
            self.nothing_ids = [i for i, s in enumerate(samples) if s.label == self.nothing_label]
            self.p_partial = cfg.training.augment.get("partial_negative", 0.0) if self.train else 0.0

        def __len__(self) -> int:
            return len(self.samples)

        def features(self, i: int, augment: bool) -> np.ndarray:
            raw = self.raw[i]
            if augment:
                raw = augment_sequence(raw, self.cfg.training.augment, self.rng)
            return sequence_features(raw, self.cfg.features.use_velocity)

        def partial_negative(self, i: int) -> np.ndarray:
            """Fenêtre ne contenant qu'un petit morceau (15-45 %) d'un signe, le reste
            étant une séquence « nothing ». Étiquetée « nothing » : le modèle apprend
            à ne pas se déclencher quand la fenêtre glissante ne couvre que le début
            ou la fin d'un signe (principale source de faux mots en flux continu)."""
            sign = self.raw[i]
            rest = self.raw[self.rng.choice(self.nothing_ids)]
            T = len(sign)
            L = int(T * self.rng.uniform(0.15, 0.45))
            if self.rng.random() < 0.5:   # début du signe en fin de fenêtre
                seq = np.concatenate([rest[L:], sign[:L]])
            else:                          # fin du signe en début de fenêtre
                seq = np.concatenate([sign[-L:], rest[: T - L]])
            seq = augment_sequence(seq, self.cfg.training.augment, self.rng)
            return sequence_features(seq, self.cfg.features.use_velocity)

        def __getitem__(self, i: int):
            label = self.samples[i].label
            if (self.p_partial > 0 and self.nothing_ids and label != self.nothing_label
                    and self.rng.random() < self.p_partial):
                x, label = self.partial_negative(i), self.nothing_label
            else:
                x = self.features(i, self.train)
            if self.std is not None:
                x = self.std(x)
            return torch.from_numpy(x), label

except ImportError:  # pragma: no cover - torch absent (ex: inspection de données seule)
    pass
