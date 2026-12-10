"""Distil a seed ensemble into one model.

A vote over several seeds beats any one of them, but it costs one forward
pass per member. Distillation (Hinton, Vinyals and Dean, "Distilling the
Knowledge in a Neural Network", 2015) trains a single student on the
ensemble's averaged class probabilities instead of the one-hot labels, so
the student learns which wrong letters the ensemble finds plausible.

The teachers are runs of ``imu2text.models`` saved with ``--save-weights``.
The student is a normal run with ``--distill`` naming those files. Only the
training rows get soft targets; validation and test keep their labels, and
the teachers must share the student's split so no teacher has trained on a
row the student validates on.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

Stats = Tuple[np.ndarray, np.ndarray]

#: Sidecar fields that must match between a teacher and the student run.
MUST_MATCH = ("split", "split_seed", "maxlen", "rnn_units", "rnn_layers")


def meta_path(weights_path: str) -> str:
    """The sidecar written next to a ``--save-weights`` file."""
    return weights_path + ".meta.npz"


def save_teacher(weights_path: str, network, stats: Stats, **meta) -> None:
    """Write a network's weights and what is needed to reuse it as a teacher.

    ``meta`` must name the builder as ``model`` and carry ``classes`` and
    every field in ``MUST_MATCH``.
    """
    network.save_weights(weights_path)
    mean, scale = stats
    np.savez(
        meta_path(weights_path),
        mean=np.asarray(mean, dtype=np.float64),
        scale=np.asarray(scale, dtype=np.float64),
        **meta,
    )


def rescale(X: np.ndarray, own: Stats, other: Stats) -> np.ndarray:
    """Re-express a padded, standardised tensor in another run's scaling.

    Each run fits its scaler on its own training rows, augmented copies
    included, so two seeds standardise the same recording slightly
    differently. A teacher must see the scaling it was trained with. Padded
    steps are all-zero rows and stay zero.
    """
    (own_mean, own_scale), (other_mean, other_scale) = own, other
    real = np.any(X != 0, axis=-1, keepdims=True)
    out = (X * own_scale + own_mean - other_mean) / other_scale
    return np.where(real, out, 0.0).astype(np.float32)


def soften(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Flatten a distribution: ``p ** (1 / T)``, renormalised.

    This equals dividing the logits by ``T``. ``T = 1`` changes nothing;
    a larger ``T`` moves probability from the top class to the others.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if temperature == 1:
        return proba
    q = np.power(np.clip(proba, 1e-12, 1.0), 1.0 / temperature)
    return q / q.sum(axis=1, keepdims=True)


def distill_targets(
    hard: np.ndarray,
    teacher_probas: Sequence[np.ndarray],
    alpha: float,
    temperature: float = 1.0,
) -> np.ndarray:
    """Mix one-hot labels with the teachers' mean probabilities.

    ``alpha`` is the weight on the teachers: 0 gives the labels back, 1
    trains on the ensemble alone.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if not teacher_probas:
        raise ValueError("at least one teacher is required")
    soft = soften(np.mean(teacher_probas, axis=0), temperature)
    return ((1.0 - alpha) * hard + alpha * soft).astype(np.float32)


def teacher_probabilities(
    weights_paths: Sequence[str],
    X: np.ndarray,
    stats: Stats,
    builders: Dict[str, Callable],
    expected: dict,
    classes: Sequence[str],
) -> List[np.ndarray]:
    """Each saved teacher's class probabilities for the rows of ``X``.

    ``expected`` holds the student's values for ``MUST_MATCH``. A teacher
    from another split, sequence length or network size is refused: a
    different split means it may have trained on the student's validation
    rows, and the others mean its weights do not fit the rebuilt network.
    """
    out = []
    for path in weights_paths:
        with np.load(meta_path(path), allow_pickle=False) as meta:
            for key in MUST_MATCH:
                if str(meta[key]) != str(expected[key]):
                    raise SystemExit(
                        f"{path}: teacher {key} is {meta[key]}, "
                        f"this run has {expected[key]}"
                    )
            if list(meta["classes"].astype(str)) != [str(c) for c in classes]:
                raise SystemExit(f"{path}: teacher classes differ from this run")
            name = str(meta["model"])
            teacher_stats = (meta["mean"], meta["scale"])
        model = builders[name](X.shape[1], len(classes))
        model.load_weights(path)
        out.append(
            model.predict(rescale(X, stats, teacher_stats), batch_size=256, verbose=0)
        )
    return out
