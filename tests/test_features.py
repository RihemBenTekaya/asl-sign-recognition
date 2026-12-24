import numpy as np
from synthetic import make_sequence

from slr.config import load_config
from slr.features import feature_dim, resample_sequence, sequence_features, trim_inactive
from slr.landmarks import RAW_DIM, assign_hands, hand_presence, join_raw, split_raw
from slr.tracking import LandmarkTracker, OneEuroFilter


def test_raw_layout_roundtrip():
    raw = np.random.rand(5, RAW_DIM).astype(np.float32)
    assert np.allclose(join_raw(*split_raw(raw)), raw)


def test_feature_dims():
    seq = make_sequence(3, 13)
    assert sequence_features(seq, True).shape == (30, feature_dim(True))
    assert sequence_features(seq, False).shape == (30, feature_dim(False))


def test_features_invariant_to_position_and_scale():
    rng = np.random.default_rng(0)
    a = make_sequence(4, 13, rng=np.random.default_rng(1), noise=0)
    b = make_sequence(4, 13, rng=np.random.default_rng(1), noise=0, cx=1.0, cy=0.4, shoulder=0.4)
    fa, fb = sequence_features(a), sequence_features(b)
    assert np.allclose(fa, fb, atol=1e-4), np.abs(fa - fb).max()
    del rng


def test_missing_hand_gives_zero_and_flag():
    seq = make_sequence(0, 13)  # classe nothing : main absente sur la plupart des frames
    f = sequence_features(seq, use_velocity=False)
    pres = hand_presence(seq)
    assert (f[~pres[:, 1], -1] == 0).all()
    assert (f[pres[:, 1], -1] == 1).all()
    assert np.isfinite(f).all()


def test_resample_and_trim():
    seq = make_sequence(2, 13, T=50)
    assert resample_sequence(seq, 30).shape == (30, RAW_DIM)
    seq[:10, 132:] = 0
    assert len(trim_inactive(seq, margin=0)) == 40


def test_one_euro_smooths_noise():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    x = 0.5 + rng.normal(0, 0.01, (200, 3))
    y = np.stack([f(v) for v in x])
    assert y[50:].std() < x[50:].std() / 2


def test_tracker_fills_short_gaps_only():
    cfg = load_config()
    tr = LandmarkTracker.from_config(cfg.tracking)
    seq = make_sequence(5, 13, T=30)
    seq[10:13, 195:] = 0          # main droite perdue 3 frames (<= max_gap)
    seq[20:30, 195:] = 0          # perdue 10 frames (> max_gap)
    out = np.stack([tr.update(f) for f in seq])
    pres = hand_presence(out)[:, 1]
    assert pres[10:13].all()
    assert not pres[20 + cfg.tracking.max_gap:].any()


def test_assign_hands_uses_body():
    seq = make_sequence(5, 13, T=1)
    pose, lh, rh = split_raw(seq[0])
    # main proche du poignet droit (16) -> droite, quel que soit le label MediaPipe
    hand = rh.copy()
    hand[:, :2] += pose[16, :2] - hand[0, :2]
    new_lh, new_rh = assign_hands([hand], ["Right"], pose)
    assert np.any(new_rh != 0) and not np.any(new_lh != 0)
