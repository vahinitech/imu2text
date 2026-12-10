"""Distilling a seed ensemble into one model: targets, rescaling, teacher files."""

import numpy as np
import pytest

from imu2text import distill as D
from imu2text import models as M

CLASSES = ["a", "b", "c", "d", "e"]
META = {"split": "s", "split_seed": 0, "maxlen": 20, "rnn_units": 64, "rnn_layers": 1}


def _raw(n=12, seed=0):
    rng = np.random.default_rng(seed)
    return [
        rng.normal(50.0, 20.0, size=(int(rng.integers(8, 20)), M.N_CHANNELS))
        for _ in range(n)
    ]


def test_normalize_and_pad_returns_the_train_scaler():
    x = _raw()
    tr = np.arange(8)
    X, (mean, scale) = M.normalize_and_pad(x, tr, 20, return_stats=True)
    stacked = np.vstack([x[i] for i in tr])
    assert np.allclose(mean, stacked.mean(0)) and np.allclose(scale, stacked.std(0))
    assert np.array_equal(X, M.normalize_and_pad(x, tr, 20))
    assert (
        M.normalize_and_pad(x, tr, 20, mode="per_sample", return_stats=True)[1] is None
    )


def test_rescale_matches_scaling_with_the_other_scaler_and_keeps_padding_zero():
    x = _raw()
    own_X, own = M.normalize_and_pad(x, np.arange(6), 20, return_stats=True)
    other_X, other = M.normalize_and_pad(x, np.arange(6, 12), 20, return_stats=True)
    assert not np.allclose(own_X, other_X, atol=1e-3)
    moved = D.rescale(own_X, own, other)
    assert np.allclose(moved, other_X, atol=1e-4)
    for i, seq in enumerate(x):
        assert not moved[i, len(seq) :].any()


def test_soften_flattens_and_stays_a_distribution():
    p = np.array([[0.9, 0.08, 0.02], [0.5, 0.3, 0.2]])
    assert D.soften(p, 1.0) is p
    q = D.soften(p, 2.0)
    assert np.allclose(q.sum(1), 1.0)
    assert (q.max(1) < p.max(1)).all() and (q.argmax(1) == p.argmax(1)).all()
    with pytest.raises(ValueError):
        D.soften(p, 0.0)


def test_distill_targets_mix_labels_with_the_teacher_mean():
    hard = np.eye(3)[[0, 1]]
    t1 = np.array([[0.6, 0.3, 0.1], [0.2, 0.7, 0.1]])
    t2 = np.array([[0.8, 0.1, 0.1], [0.4, 0.5, 0.1]])
    assert np.allclose(D.distill_targets(hard, [t1, t2], 0.0), hard)
    assert np.allclose(D.distill_targets(hard, [t1, t2], 1.0), (t1 + t2) / 2)
    mixed = D.distill_targets(hard, [t1, t2], 0.7)
    assert np.allclose(mixed, 0.3 * hard + 0.7 * (t1 + t2) / 2)
    assert np.allclose(mixed.sum(1), 1.0)
    with pytest.raises(ValueError):
        D.distill_targets(hard, [t1], 1.5)
    with pytest.raises(ValueError):
        D.distill_targets(hard, [], 0.5)


def test_a_saved_teacher_scores_rows_in_its_own_scaling(tmp_path):
    x = _raw()
    teacher_X, teacher_stats = M.normalize_and_pad(
        x, np.arange(6), 20, return_stats=True
    )
    student_X, student_stats = M.normalize_and_pad(
        x, np.arange(6, 12), 20, return_stats=True
    )
    model = M.build_cnn_bilstm_attn(20, len(CLASSES))
    path = str(tmp_path / "t.weights.h5")
    D.save_teacher(
        path,
        model,
        teacher_stats,
        model="cnn_bilstm_attn",
        classes=np.array(CLASSES),
        seed=0,
        **META,
    )
    want = model.predict(teacher_X, verbose=0)
    (got,) = D.teacher_probabilities(
        [path], student_X, student_stats, M.BUILDERS, META, CLASSES
    )
    assert np.allclose(got, want, atol=1e-4)


@pytest.mark.parametrize(
    "key,value", [("split_seed", 1), ("maxlen", 30), ("split", "x")]
)
def test_a_teacher_from_another_split_or_shape_is_refused(tmp_path, key, value):
    x = _raw()
    X, stats = M.normalize_and_pad(x, np.arange(6), 20, return_stats=True)
    path = str(tmp_path / "t.weights.h5")
    D.save_teacher(
        path,
        M.build_cnn_bilstm_attn(20, len(CLASSES)),
        stats,
        model="cnn_bilstm_attn",
        classes=np.array(CLASSES),
        seed=0,
        **META,
    )
    with pytest.raises(SystemExit):
        D.teacher_probabilities(
            [path], X, stats, M.BUILDERS, META | {key: value}, CLASSES
        )
    with pytest.raises(SystemExit):
        D.teacher_probabilities([path], X, stats, M.BUILDERS, META, CLASSES[::-1])


def test_train_eval_fits_soft_targets_and_scores_against_labels():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 20, M.N_CHANNELS)).astype(np.float32)
    y = rng.integers(0, 3, size=30)
    Y = np.eye(3, dtype=np.float32)[y]
    split = (np.arange(20), np.arange(20, 25), np.arange(25, 30))
    soft = np.full((20, 3), 1 / 3, dtype=np.float32)
    row = M.train_eval("cnn", X, Y, split, epochs=1, batch=8, fit_targets=soft)
    assert row["test_true"].tolist() == y[25:].tolist()
    assert row["keras_model"].output_shape == (None, 3)
