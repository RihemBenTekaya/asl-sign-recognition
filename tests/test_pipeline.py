"""Test de bout en bout sur données synthétiques : entraînement -> évaluation -> inférence continue."""
import copy

import numpy as np
import pytest
import torch
from synthetic import make_pose, make_sequence

from slr.augment import augment_sequence
from slr.config import load_config
from slr.dataset import scan_dataset, split_samples
from slr.evaluate import evaluate_checkpoint
from slr.features import feature_dim
from slr.inference import SignRecognizer
from slr.metrics import edit_operations, word_error_rate
from slr.models import MODELS, build_model
from slr.sentence import SentenceBuilder
from slr.train import train_model


@pytest.fixture(scope="module")
def synthetic_project(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    cfg = copy.deepcopy(load_config())
    cfg["data"]["raw_dir"] = str(root / "raw")
    cfg["training"]["split"]["mode"] = "random"  # données synthétiques : 1 à 2 signeurs seulement
    # les classes synthétiques se distinguent par leur sens de rotation : pas de miroir ici
    cfg["training"]["augment"]["mirror"] = 0.0
    cfg["training"]["dropout"], cfg["training"]["weight_decay"] = 0.3, 1e-4
    rng = np.random.default_rng(0)
    n = len(cfg["signs"])
    for signer in ("a", "b"):
        for k, sign in enumerate(cfg["signs"]):
            d = root / "raw" / signer / sign
            d.mkdir(parents=True)
            for i in range(10):
                np.save(d / f"{i:04d}.npy", make_sequence(k, n, rng=rng))
    return root, load_like(cfg)


def load_like(cfg):
    from slr.config import _wrap

    return _wrap(dict(cfg))


@pytest.mark.parametrize("name", list(MODELS))
def test_models_forward(name):
    m = build_model(name, feature_dim(True), 13)
    assert m(torch.randn(4, 30, feature_dim(True))).shape == (4, 13)


def test_augment_keeps_shape_and_missing():
    cfg = load_config()
    seq = make_sequence(0, 13)
    aug_cfg = copy.deepcopy(cfg.training.augment)
    aug_cfg["mirror"] = 1.0
    out = augment_sequence(seq, load_like(aug_cfg), np.random.default_rng(0))
    assert out.shape == seq.shape and np.isfinite(out).all()


def test_split_signer(synthetic_project):
    _, cfg = synthetic_project
    samples = scan_dataset(cfg.data.raw_dir, cfg.signs)
    split_cfg = load_like({"mode": "signer", "val": 0.15, "test": 0.15, "test_signers": ["b"]})
    split = split_samples(samples, split_cfg, 0)
    assert {s.signer for s in split["test"]} == {"b"}
    assert "b" not in {s.signer for s in split["train"] + split["val"]}


def test_train_evaluate_and_stream(synthetic_project, tmp_path):
    root, cfg = synthetic_project
    ckpt = train_model(cfg, "gru", out_dir=tmp_path / "gru", epochs=60, verbose=False)
    metrics = evaluate_checkpoint(ckpt, cfg, out_dir=tmp_path / "res", verbose=False)
    assert metrics["accuracy"] > 0.9, metrics
    assert (tmp_path / "res" / "confusion_matrix.png").exists()

    # flux continu : repos, signe 3, repos, signe 5, repos
    rec = SignRecognizer(str(ckpt), cfg)
    rng = np.random.default_rng(42)
    n = len(cfg.signs)
    # repos = corps visible, mains baissées (hors champ)
    rest = np.zeros((25, 258), np.float32)
    rest[:, :132] = make_pose().reshape(-1)
    stream = np.concatenate([rest, make_sequence(3, n, rng=rng), make_sequence(3, n, rng=rng)[-8:], rest,
                             make_sequence(5, n, rng=rng), make_sequence(5, n, rng=rng)[-8:], rest])
    for t, raw in enumerate(stream):
        rec.process_raw(raw, t / 30)
    assert rec.sentence.glosses == [cfg.signs[3], cfg.signs[5]], rec.sentence.glosses


def test_parse_glosses():
    from slr.metrics import parse_glosses

    signs = ["nothing", "hello", "thank_you", "me", "you"]
    assert parse_glosses("Hello, THANK-YOU  me", signs) == ["hello", "thank_you", "me"]
    assert parse_glosses("thank you you", signs) == ["thank_you", "you"]
    assert parse_glosses("thank_you", signs) == ["thank_you"]


def test_wer():
    assert word_error_rate(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert edit_operations(["a", "b", "c"], ["a", "x", "c", "d"]) == (1, 0, 1)
    assert edit_operations(["a", "b"], []) == (0, 2, 0)


def test_sentence_builder():
    sb = SentenceBuilder({"me": "me", "help": "help", "you": "you", "thank_you": "thank you"})
    for g in ("me", "help", "you"):
        sb.add(g, 0, 0, 1)
    assert sb.text() == "I help you."
    assert sb.gloss_string() == "ME HELP YOU"
    sb.undo()
    sb.add("thank_you", 0, 0, 1)
    assert sb.gloss_string() == "ME HELP THANK-YOU"


def test_split_signer_random(synthetic_project):
    _, cfg = synthetic_project
    samples = scan_dataset(cfg.data.raw_dir, cfg.signs)
    split_cfg = load_like({"mode": "signer_random", "val": 0.3, "test": 0.3, "test_signers": []})
    split = split_samples(samples, split_cfg, 0)
    sets = {k: {s.signer for s in v} for k, v in split.items()}
    assert not (sets["train"] & sets["test"]) and not (sets["train"] & sets["val"])
    assert sum(len(v) for v in split.values()) == len(samples)
