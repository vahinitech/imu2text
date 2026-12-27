"""OnHW character-recognition benchmark models.

This module implements the OnHW-chars classification baselines and the
state-of-the-art **CNN+BiLSTM** architecture, evaluated the way the published
papers do: on a held-out test set, never on the training data.

Models implemented
------------------
- ``cnn``         : convolutional baseline (local features only)
- ``lstm``        : recurrent baseline (temporal only)
- ``bilstm``      : bidirectional recurrent baseline
- ``cnn_bilstm``  : SOTA convolutional-recurrent network (Ott et al., IJDAR 2022)

Why this exists
---------------
``legacy/cnn_gnn.py`` trains and evaluates on the *same*
array, so that number is train-set memorization (held-out accuracy is ~43%).
This script fixes the methodology:

1. A stratified **train / val / test** split (test data is never seen in fit).
2. **Leak-free normalization**: a per-channel StandardScaler fit on the TRAIN
   split only, then applied to val/test.
3. **Early stopping** on validation accuracy with best-weight restore.
4. A side-by-side accuracy table across all architectures.

Augmentation
------------
Stochastic transforms live in ``imu2text/augment.py`` and include the legacy
jitter / scale / magnitude-warp / time-warp policy plus three new physically-
meaningful IMU transforms:

- ``random_rotation``  - small 3D rotation of each Acc/Gyro/Mag triad
                         (simulates pen-grip variation; preserves vector norms)
- ``channel_dropout``  - zero a channel for the whole sample (sensor dropout)
- ``random_crop``      - random sub-window of the stroke (start/end are noisy)

Use ``--augment N`` to append N augmented copies of every training sample.

Writer-independent splits need real writer IDs
-----------------------------------------------
``--split writer`` holds out whole writers, so it needs to know who wrote each
sample: the official archives (``--onhw-chars``) bake the writer partition in,
``--onhw-chars-l`` reads ``list_ids.pkl``, and your own pickles need
``--writers-file``. Guessing writers from label order does not work: in
OnHW-chars_L one writer wrote several alphabets, so the guess put the same
person in train and test (docs/benchmarks.md).

Usage
-----
    python -m imu2text.download onhw_chars --out ./data
    python -m imu2text.models --models cnn_bilstm_attn \
        --onhw-chars data/onhw-chars_2021-06-30 --case both --dependency indep
    python -m imu2text.models --onhw-chars-l data/OnHW-chars_L   # left-handed
    python -m imu2text.models --imu-file my_x.pkl --gt-file my_gt.pkl \
        --writers-file my_writers.pkl                             # your own data
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from tabulate import tabulate
except ImportError:  # optional dependency
    tabulate = None

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical, pad_sequences

from .callbacks import RestoreBest

# Augmentation policy + per-writer normalization live in a dedicated module so
# they can be reused by the seq2seq pipeline and unit-tested independently.
from .augment import AUG_POLICIES, augment_training

N_CHANNELS = 13

#: Below this many samples a per-writer scaler's statistics are too noisy to
#: beat the global one, so that writer falls back to the global train scaler.
MIN_SAMPLES_PER_WRITER_SCALER = 5


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_raw(
    imu_file: str, gt_file: str
) -> Tuple[List[np.ndarray], np.ndarray, List[str]]:
    """Load the IMU sequences and integer-encode the character labels (0..C-1)."""
    with open(imu_file, "rb") as f:
        x = [np.asarray(s, dtype=np.float32) for s in pickle.load(f)]
    with open(gt_file, "rb") as f:
        chars = list(pickle.load(f))
    classes = sorted(set(chars))  # e.g. ['A'..'Z','a'..'z']
    char_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([char_to_idx[c] for c in chars], dtype=np.int64)
    return x, y, classes


def infer_writer_ids(chars: List[str]) -> np.ndarray:
    """Group samples into alphabet runs: a new ID wherever a label repeats.

    This finds where one pass through the alphabet ends, not where one writer
    ends. A writer who wrote several alphabets gets several IDs, so a split on
    these IDs can put the same person in train and test. On OnHW-chars_L it
    finds 45 runs for 9 real writers. Do not use it for a writer-independent
    split; use real writer IDs.
    """
    writer = np.empty(len(chars), dtype=np.int64)
    wid, seen = 0, set()
    for i, c in enumerate(chars):
        if c in seen:  # alphabet cycled -> new writer
            wid += 1
            seen = set()
        writer[i] = wid
        seen.add(c)
    return writer


def load_official_split(
    base_dir: str,
    case: str,
    dependency: str,
    fold: int,
    seed: int,
    val_frac: float = 0.15,
    min_len: int = 1,
):
    """Load one of the 30 official OnHW-chars splits from the .npy release.

    Returns ``(x, y, classes, (train_idx, val_idx, test_idx))``.

    The published splits give train and test only. Early stopping needs a
    third set, so a stratified ``val_frac`` slice is carved out of the
    *training* half; the official test half is never touched. That keeps the
    reported test number comparable to published ones, at the cost of
    training on slightly less data than a published run would.

    ``dependency="indep"`` is the writer-independent protocol the OnHW papers
    report. These archives ship no per-sample writer IDs, so the writer
    partition is whatever the archive baked in - it cannot be re-derived
    here, which is exactly why the official folds are used as-is.
    """
    from .chars import load_onhw_chars

    ds = load_onhw_chars(base_dir, case=case, dependency=dependency, fold=fold)
    if ds.format != "npy":
        raise SystemExit(
            f"{base_dir} is not the .npy OnHW-chars release (found "
            f"'{ds.format}'). The official splits only ship in the .npy "
            "archive - download it with `python -m imu2text.download onhw_chars`."
        )

    x = [np.asarray(s_, dtype=np.float32) for s_ in ds.X_all]
    y = np.asarray(ds.y_all, dtype=np.int64)
    n_train = len(ds.X_train)

    # A handful of recordings in the published archive have zero timesteps
    # (3 of 31,275 in both/indep/fold0). They carry no signal, cannot be
    # normalized, and crash the scaler, so they are dropped - loudly, and with
    # the train/test counts printed, because dropping test samples changes the
    # denominator of any accuracy computed from them.
    keep = np.flatnonzero(np.array([len(s_) for s_ in x]) >= min_len)
    if len(keep) < len(x):
        kept_train = int(np.sum(keep < n_train))
        n_test = len(x) - n_train
        print(
            f"  dropped {len(x) - len(keep)} sample(s) with fewer than "
            f"{min_len} timestep(s): {n_train - kept_train} of {n_train} "
            f"train, {n_test - (len(keep) - kept_train)} of {n_test} test"
        )
        x = [x[i] for i in keep]
        y = y[keep]
        n_train = kept_train

    train_all = np.arange(n_train)
    test_idx = np.arange(n_train, len(x))

    # Stratifying needs at least one validation slot per class; below that
    # sklearn refuses outright, so fall back to an unstratified split rather
    # than failing on a small case or a rare-class subset.
    n_val = max(1, int(round(len(train_all) * val_frac)))
    stratify = y[train_all] if n_val >= len(set(y[train_all].tolist())) else None
    tr, va = train_test_split(
        train_all, test_size=n_val, random_state=seed, stratify=stratify
    )
    return x, y, list(ds.classes), (tr, va, test_idx)


def load_symbols_split(base_dir: str, kind: str, seed: int, val_frac: float = 0.15):
    """Load the official OnHW-symbols or split-equations train/val partition.

    Returns ``(x, y, classes, (train_idx, val_idx, test_idx), writer_indep)``,
    the last read off the data rather than the directory name.

    These archives ship one train/val split, not five folds, and whether it is
    writer-dependent or writer-independent is a property of the archive: the
    ``dep`` release shares all 27 writers across both sides, ``indep`` keeps
    them disjoint. The shipped split becomes our test set, and a stratified
    ``val_frac`` slice of the training half is held out for early stopping.
    """
    from .symbols import SYMBOLS_VOCAB, load_onhw_equations, load_onhw_symbols

    loader = load_onhw_symbols if kind == "symbols" else load_onhw_equations
    ds = loader(base_dir)
    if not ds.has_official_split:
        raise SystemExit(
            f"{base_dir} ships no train/val split (the left-handed archive "
            "does not). Use --imu-file/--gt-file with your own split instead."
        )

    y_train = np.asarray(
        ds.y_train if kind == "symbols" else [seq[0] for seq in ds.Y_train],
        dtype=np.int64,
    )
    y_val = np.asarray(
        ds.y_val if kind == "symbols" else [seq[0] for seq in ds.Y_val],
        dtype=np.int64,
    )
    x = list(ds.X_train) + list(ds.X_val)
    y = np.concatenate([y_train, y_val])

    n_train = len(ds.X_train)
    test_idx = np.arange(n_train, len(x))
    train_all = np.arange(n_train)
    n_val = max(1, int(round(n_train * val_frac)))
    stratify = y[train_all] if n_val >= len(set(y[train_all].tolist())) else None
    tr, va = train_test_split(
        train_all, test_size=n_val, random_state=seed, stratify=stratify
    )
    return x, y, list(SYMBOLS_VOCAB), (tr, va, test_idx), ds.is_writer_independent


def make_split(
    n: int, y: np.ndarray, seed: int, mode: str = "random", writers: np.ndarray = None
):
    """Train / val / test index split (60 / 20 / 20).

    mode="random": stratified by class (a writer may appear in train and test).
    mode="writer": writer-independent - whole writers are assigned to exactly one
                   of train/val/test, so the test writers are entirely unseen.
                   This is the protocol the OnHW papers report as "WI".
    """
    if mode == "random":
        idx = np.arange(n)
        train, tmp = train_test_split(
            idx, test_size=0.40, random_state=seed, stratify=y
        )
        val, test = train_test_split(
            tmp, test_size=0.50, random_state=seed, stratify=y[tmp]
        )
        return train, val, test

    if mode == "writer":
        if writers is None:
            raise ValueError("writers must be provided for mode='writer'")
        # -1 marks "writer not recorded" (see imu2text.chars.WRITER_UNKNOWN). Those
        # samples would all collapse into one pseudo-writer and turn a
        # writer-independent split into a leaky one, so refuse them outright.
        if np.any(np.asarray(writers) < 0):
            raise ValueError(
                "mode='writer' needs a real writer ID for every sample, but "
                "some are -1 (unknown). The .npy OnHW-chars archives ship "
                "pre-made splits instead of writer IDs - use their "
                "dependency='indep' folds for writer-independent evaluation."
            )
        uniq = np.unique(writers)
        if len(uniq) < 3:
            raise ValueError(
                "mode='writer' requires at least 3 writers for a train/val/test split"
            )
        train_w, tmp_w = train_test_split(
            uniq, test_size=0.40, random_state=seed, shuffle=True
        )
        val_w, test_w = train_test_split(
            tmp_w, test_size=0.50, random_state=seed, shuffle=True
        )

        def sel(group):
            return np.flatnonzero(np.isin(writers, group))

        return sel(train_w), sel(val_w), sel(test_w)

    raise ValueError(f"unknown split mode: {mode}")


def load_chars_l_split(base_dir: str, case: str, dependency: str, seed: int):
    """Load the left-handed OnHW-chars archive and build a split for it.

    Returns ``(x, y, classes, (train_idx, val_idx, test_idx))``.

    This archive ships **no official splits**: 2,270 samples from 9 writers as
    flat pickles. The partition here is constructed, so a number from it is
    not cell-for-cell comparable to a published left-handed figure even when
    the protocol matches - the writers land differently. It does have real
    writer IDs, so the writer-independent protocol itself is sound.

    With 9 writers the split is coarse and the run-to-run spread is around 5
    points, against 0.2 on the right-handed archive. Treat single runs here as
    indicative.
    """
    from .chars import CHARS_LOWER, CHARS_UPPER, load_onhw_chars

    ds = load_onhw_chars(base_dir)
    if ds.format != "pkl":
        raise SystemExit(f"{base_dir} is not the left-handed .pkl release")

    keep_chars = {
        "lower": set(CHARS_LOWER),
        "upper": set(CHARS_UPPER),
        "both": set(ds.classes),
    }[case]
    keep = np.array([ds.classes[label] in keep_chars for label in ds.y_all])
    idx = np.flatnonzero(keep)

    x = [np.asarray(ds.X_all[i], dtype=np.float32) for i in idx]
    classes = sorted(keep_chars)
    remap = {c: i for i, c in enumerate(classes)}
    y = np.array([remap[ds.classes[label]] for label in ds.y_all[idx]], dtype=np.int64)
    writers = ds.writers[idx]

    mode = "writer" if dependency == "indep" else "random"
    tr, va, te = make_split(len(x), y, seed, mode=mode, writers=writers)
    return x, y, classes, (tr, va, te)


def load_chars_both_hands(
    right_dir: str, left_dir: str, case: str, dependency: str, fold: int, seed: int
):
    """Pool the right- and left-handed OnHW-chars archives into one dataset.

    Returns ``(x, y, classes, (train, val, test), handedness)`` where
    ``handedness`` is 0 for right and 1 for left, aligned with ``x``.

    The two archives split differently: the right-handed one ships official
    folds, the left-handed one ships none. Both halves keep their own
    protocol - the official test half for the right, a constructed
    writer-independent split for the left - and the training halves are
    concatenated. So the model sees both populations while each is still
    scored the way that archive allows.

    The imbalance is the point of the exercise and is not corrected here:
    31,275 right-handed samples against 2,270 left-handed. Any per-population
    accuracy has to be reported separately, since a pooled figure is dominated
    by the right-handed half.
    """
    xr, yr, classes_r, (tr_r, va_r, te_r) = load_official_split(
        right_dir, case, dependency, fold, seed
    )
    xl, yl, classes_l, (tr_l, va_l, te_l) = load_chars_l_split(
        left_dir, case, dependency, seed
    )
    if classes_r != classes_l:
        raise SystemExit(
            "the two archives disagree on the class set: "
            f"{len(classes_r)} against {len(classes_l)}"
        )

    offset = len(xr)
    x = list(xr) + list(xl)
    y = np.concatenate([yr, yl])
    handedness = np.concatenate(
        [np.zeros(len(xr), dtype=np.int64), np.ones(len(xl), dtype=np.int64)]
    )
    split = (
        np.concatenate([tr_r, tr_l + offset]),
        np.concatenate([va_r, va_l + offset]),
        np.concatenate([te_r, te_l + offset]),
    )
    return x, y, classes_r, split, handedness


def normalize_and_pad(
    x: List[np.ndarray],
    train_idx: np.ndarray,
    maxlen: int,
    writers: np.ndarray = None,
    mode: str = "global",
    return_stats: bool = False,
):
    """Per-channel standardize then post-pad/truncate to ``maxlen``.

    Three normalization modes, differing in what statistics each sample is
    scaled by and, crucially, in what they assume about test-time access:

    - ``"global"`` (default): one ``StandardScaler`` fit on the train split's
      timesteps, applied to every sample. Strictly leak-free and symmetric -
      train and test are transformed identically. This is what the OnHW
      papers use and what every number in the README was measured with.
    - ``"per_sample"``: each sample is standardized by its *own* timesteps.
      Also strictly leak-free (a sample's own inputs are always available at
      inference), also symmetric, and it removes per-recording sensor bias
      without needing writer IDs at all. The trade-off is that it discards
      absolute signal level, which carries some class information.
    - ``"per_writer"``: each writer is standardized by their own timesteps,
      test writers included. **This is transductive**: it needs several
      samples from a test writer in hand before any of them can be
      normalized, so it does not describe single-shot inference on a fresh
      writer. It uses no labels, so it is not label leakage, but a number
      measured under it is not comparable to a standard writer-independent
      number and must be reported as transductive. Writers with fewer than
      ``MIN_SAMPLES_PER_WRITER_SCALER`` samples fall back to the global
      train scaler, since their statistics would be too noisy to trust.

    An earlier version of ``per_writer`` normalized train writers by their own
    statistics but test writers by the global train scaler. That is
    asymmetric - the model would be trained on per-writer-centred data and
    evaluated on globally-centred data - which is a distribution mismatch
    rather than an adaptation, so it is not offered.

    Returns the full padded tensor; callers slice it with the index splits.
    With ``return_stats`` it returns ``(tensor, stats)``, where ``stats`` is
    the ``(mean, scale)`` of the train-fitted scaler in ``"global"`` mode and
    ``None`` in the other two, which have no single scaler.
    """
    if mode not in ("global", "per_sample", "per_writer"):
        raise ValueError(f"unknown normalization mode: {mode!r}")
    empty = [i for i, s in enumerate(x) if len(s) == 0]
    if empty:
        raise ValueError(
            f"{len(empty)} sample(s) have zero timesteps (first at index "
            f"{empty[0]}); they cannot be standardized. Filter them out before "
            "normalizing - the published OnHW-chars archive contains a few."
        )

    stats = None
    if mode == "per_sample":
        x_norm = [
            (
                (s - s.mean(axis=0, keepdims=True))
                / (s.std(axis=0, keepdims=True) + 1e-6)
            ).astype(np.float32)
            for s in x
        ]
    elif mode == "per_writer":
        if writers is None:
            raise ValueError("mode='per_writer' requires writer IDs")
        if np.any(np.asarray(writers) < 0):
            # -1 marks "writer not recorded". Every such sample would share one
            # scaler fit across train and test together - not per-writer
            # adaptation at all, just a scaler that has seen the test set.
            raise ValueError(
                "mode='per_writer' needs a real writer ID for every sample, "
                "but some are -1 (unknown). The .npy OnHW-chars archives ship "
                "no writer IDs; use --norm global or per_sample with them."
            )
        global_scaler = StandardScaler()
        global_scaler.fit(np.vstack([x[i] for i in train_idx]))
        # Fit one scaler per writer from that writer's own timesteps, across
        # every split. No labels are involved, only inputs.
        per_w_scaler: Dict[int, StandardScaler] = {}
        for w in np.unique(writers):
            idxs = np.flatnonzero(writers == w)
            if len(idxs) < MIN_SAMPLES_PER_WRITER_SCALER:
                continue  # too few samples -> use global
            sc = StandardScaler()
            sc.fit(np.vstack([x[i] for i in idxs]))
            per_w_scaler[int(w)] = sc
        x_norm = [
            per_w_scaler.get(int(writers[i]), global_scaler)
            .transform(s)
            .astype(np.float32)
            for i, s in enumerate(x)
        ]
    else:
        scaler = StandardScaler()
        scaler.fit(np.vstack([x[i] for i in train_idx]))  # fit on train timesteps only
        x_norm = [scaler.transform(s).astype(np.float32) for s in x]
        stats = (scaler.mean_, scaler.scale_)

    padded = pad_sequences(
        x_norm, maxlen=maxlen, padding="post", truncating="post", dtype="float32"
    )
    return (padded, stats) if return_stats else padded


# --------------------------------------------------------------------------- #
# Augmentation policy - re-exported from onhw_augment for backwards compat.
# --------------------------------------------------------------------------- #
# The legacy private transforms (_time_warp, _mag_warp, _augment_one) lived
# here in older revisions; they are now in onhw_augment. Tests that imported
# them as ``M._time_warp`` etc. keep working via these aliases.
from .augment import (  # noqa: E402,F401
    time_warp as _time_warp,
    mag_warp as _mag_warp,
    augment_one as _augment_one,
)


# --------------------------------------------------------------------------- #
# Model builders
# --------------------------------------------------------------------------- #
def _cnn_trunk(x):
    """Shared 1D-conv feature extractor (local stroke dynamics)."""
    x = layers.Conv1D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.3)(x)
    return x


def build_cnn(maxlen: int, n_classes: int) -> Model:
    """Convolution-only baseline: the CNN trunk, average-pooled over time."""
    inp = layers.Input(shape=(maxlen, N_CHANNELS))
    x = _cnn_trunk(inp)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(100, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return Model(inp, out, name="cnn")


# Recurrent capacity (CPU-friendly defaults; scale up on GPU via --rnn-units/--rnn-layers).
# The OnHW papers use ~2 layers of ~100 units; raise these to reproduce their capacity.
RNN_UNITS = 64
RNN_LAYERS = 1

# Transformer knobs, sized so the parameter count lands near the recurrent
# models rather than dwarfing them - a fair comparison needs comparable
# capacity, not a bigger model wearing a different name.
TRANSFORMER_PATCH = 4
TRANSFORMER_DIM = 64
TRANSFORMER_HEADS = 4
TRANSFORMER_BLOCKS = 2

#: Experts in the mixture-of-experts read-out (--models moe).
MOE_EXPERTS = 2


def _stack_rnn(x, bidirectional: bool):
    """Stack RNN_LAYERS (Bi)LSTM layers; only the last returns a vector."""
    for i in range(RNN_LAYERS):
        last = i == RNN_LAYERS - 1
        cell = layers.LSTM(RNN_UNITS, return_sequences=not last)
        x = layers.Bidirectional(cell)(x) if bidirectional else cell(x)
    return x


def build_lstm(maxlen: int, n_classes: int) -> Model:
    """Recurrent baseline: a forward-only LSTM straight over the raw channels."""
    inp = layers.Input(shape=(maxlen, N_CHANNELS))
    x = layers.Masking(mask_value=0.0)(inp)
    x = _stack_rnn(x, bidirectional=False)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return Model(inp, out, name="lstm")


def build_bilstm(maxlen: int, n_classes: int) -> Model:
    """Recurrent baseline reading the stroke in both directions, no CNN trunk."""
    inp = layers.Input(shape=(maxlen, N_CHANNELS))
    x = layers.Masking(mask_value=0.0)(inp)
    x = _stack_rnn(x, bidirectional=True)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return Model(inp, out, name="bilstm")


def build_cnn_bilstm(maxlen: int, n_classes: int) -> Model:
    """SOTA: CNN trunk for local features -> stacked BiLSTM for temporal context."""
    inp = layers.Input(shape=(maxlen, N_CHANNELS))
    x = _cnn_trunk(inp)
    x = _stack_rnn(x, bidirectional=True)
    x = layers.Dense(100, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return Model(inp, out, name="cnn_bilstm")


def build_cnn_bilstm_attn(maxlen: int, n_classes: int) -> Model:
    """CNN trunk -> BiLSTM over all timesteps -> attention-pooled classifier.

    ``cnn_bilstm`` reads out the BiLSTM's final state, which asks one vector
    to carry the whole stroke. A character's identity usually turns on a few
    moments of it - a crossbar, a loop, a pen lift - and where those fall
    varies with writing speed. Keeping the full output sequence and letting
    the model learn which timesteps matter suits that better than a fixed
    read-out position.

    Pooling is attention plus max, concatenated: attention gives a weighted
    average over timesteps, max picks up a sharp local event that averaging
    would dilute.
    """
    inp = layers.Input(shape=(maxlen, N_CHANNELS))
    x = _cnn_trunk(inp)
    for _ in range(RNN_LAYERS):
        x = layers.Bidirectional(layers.LSTM(RNN_UNITS, return_sequences=True))(x)

    score = layers.Dense(1, use_bias=False)(x)  # (B, T, 1)
    weights = layers.Softmax(axis=1)(score)  # over time
    context = layers.Dot(axes=1)([weights, x])  # (B, 1, 2*units)
    context = layers.Flatten()(context)
    pooled = layers.Concatenate()([context, layers.GlobalMaxPooling1D()(x)])

    h = layers.Dense(100, activation="relu")(pooled)
    h = layers.Dropout(0.3)(h)
    out = layers.Dense(n_classes, activation="softmax")(h)
    return Model(inp, out, name="cnn_bilstm_attn")


def _step_mask(inp, n_pools: int = 2):
    """(B, T', 1) float mask of real timesteps after ``n_pools`` MaxPool(2).

    ``normalize_and_pad`` post-pads with zeros after scaling, so a padded step
    is an all-zero row; a real step is all-zero only by coincidence. The mask
    is pooled the way ``_cnn_trunk`` pools the signal, and the first step is
    always kept so a very short recording still has one step to read.
    """
    m = layers.Lambda(
        lambda t: tf.cast(tf.reduce_any(tf.not_equal(t, 0.0), axis=-1), tf.float32)[
            ..., None
        ]
    )(inp)
    for _ in range(n_pools):
        m = layers.MaxPooling1D(2)(m)
    return layers.Lambda(
        lambda t: tf.maximum(t, tf.one_hot([0], tf.shape(t)[1])[0][None, :, None])
    )(m)


def build_cnn_bilstm_attn_masked(maxlen: int, n_classes: int) -> Model:
    """``cnn_bilstm_attn`` with the zero padding masked out.

    About half of every OnHW-chars input is padding (median 44 steps against
    ``--max-len 100``). Unmasked, the backward LSTM reads it before the
    stroke, the attention softmax spreads weight over it and the max pool is
    floored by it. Here the BiLSTM gets the mask, padded steps get a score of
    -1e9 before the softmax, and they are pushed to -1e9 before the max.
    Everything else matches ``cnn_bilstm_attn``.
    """
    inp = layers.Input(shape=(maxlen, N_CHANNELS))
    m = _step_mask(inp)  # (B, T', 1)
    keep = layers.Lambda(lambda t: tf.cast(t[..., 0], tf.bool))(m)
    x = _cnn_trunk(inp)
    for _ in range(RNN_LAYERS):
        x = layers.Bidirectional(layers.LSTM(RNN_UNITS, return_sequences=True))(
            x, mask=keep
        )
    # Drop the Keras mask here: the pooling below masks by hand, and a mask
    # reaching Softmax would make it broadcast over the wrong axis.
    x = layers.Lambda(lambda t: tf.identity(t))(x)

    penalty = layers.Lambda(lambda t: (1.0 - t) * -1e9)(m)
    score = layers.Add()([layers.Dense(1, use_bias=False)(x), penalty])
    weights = layers.Softmax(axis=1)(score)
    context = layers.Flatten()(layers.Dot(axes=1)([weights, x]))
    peak = layers.GlobalMaxPooling1D()(layers.Add()([x, penalty]))
    pooled = layers.Concatenate()([context, peak])

    h = layers.Dense(100, activation="relu")(pooled)
    h = layers.Dropout(0.3)(h)
    out = layers.Dense(n_classes, activation="softmax")(h)
    return Model(inp, out, name="cnn_bilstm_attn_masked")


def build_transformer(maxlen: int, n_classes: int) -> Model:
    """Patch-and-attend classifier: no convolution trunk, no recurrence.

    The signal is cut into fixed-length patches, each projected to a token,
    given a learned position embedding, and passed through transformer encoder
    blocks. Classification reads a mean over the tokens.

    Included because the two architectures already here share a family, so
    neither tells you whether the CNN+BiLSTM inductive bias is what matters.
    A transformer has a different one: no locality prior, global attention from
    the first layer. The published TST row (Table 3 of Ott et al., ACM MM 2022)
    puts a time-series transformer at 57.56 combined WI against CNN+BiLSTM's
    68.06, so the prior here is that it loses; measuring it says by how much on
    our pipeline.

    The design follows Alemayoh et al., "Deep-Learning-Based Character
    Recognition from Handwriting Motion Data Captured Using IMU and Force
    Sensors" (Sensors 2022), which reports a ViT outperforming LSTM, CNN and
    DNN on its own pen data. Their paper gives the shape - patches, linear
    projection, positional embedding, encoder, feed-forward head - and not the
    hyperparameters; this is written from that description, not from their
    code, and their 99.05% is a validation figure on six writers with a
    different pen, so it is not comparable to anything here.
    """
    patch = TRANSFORMER_PATCH
    d_model = TRANSFORMER_DIM
    n_heads = TRANSFORMER_HEADS
    n_blocks = TRANSFORMER_BLOCKS

    inp = layers.Input(shape=(maxlen, N_CHANNELS))
    # Patching is a strided Conv1D: kernel == stride == patch length, which is
    # exactly a per-patch linear projection and keeps the graph simple.
    x = layers.Conv1D(d_model, patch, strides=patch, padding="same")(inp)
    n_tokens = x.shape[1]

    positions = tf.range(start=0, limit=n_tokens, delta=1)
    pos_embedding = layers.Embedding(input_dim=n_tokens, output_dim=d_model)(positions)
    x = x + pos_embedding

    for _ in range(n_blocks):
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.MultiHeadAttention(
            num_heads=n_heads, key_dim=d_model // n_heads, dropout=0.1
        )(h, h)
        x = x + h
        h = layers.LayerNormalization(epsilon=1e-6)(x)
        h = layers.Dense(d_model * 2, activation="gelu")(h)
        h = layers.Dropout(0.1)(h)
        h = layers.Dense(d_model)(h)
        x = x + h

    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return Model(inp, out, name="transformer")


def build_moe(maxlen: int, n_classes: int) -> Model:
    """Mixture of experts over a shared CNN trunk, with a learned gate.

    Motivated by handedness. A left-handed writer holds the pen at a different
    angle and moves it differently against gravity, and the OnHW papers show
    the two populations are far enough apart that a right-handed model scores
    19.18% on left-handed symbols. That is a real, observable partition, which
    is what a gate needs - unlike a single character, which has no internal
    segments to route between.

    The trunk is shared so both populations contribute to the convolutional
    features, which matters because the left-handed archive is 2,270 samples
    against 31,275. Only the recurrent read-out is duplicated per expert, and
    a small gate network scores the experts from the pooled trunk features and
    mixes their outputs.

    The gate is learned rather than given the handedness label, so it can be
    inspected afterwards: if it does not separate the two populations, the
    partition was not the useful one and this reduces to an ensemble.
    """
    inp = layers.Input(shape=(maxlen, N_CHANNELS))
    trunk = _cnn_trunk(inp)

    expert_outputs = []
    for i in range(MOE_EXPERTS):
        h = trunk
        for _ in range(RNN_LAYERS):
            h = layers.Bidirectional(
                layers.LSTM(RNN_UNITS, return_sequences=False),
                name=f"expert{i}_bilstm",
            )(h)
        h = layers.Dense(100, activation="relu", name=f"expert{i}_dense")(h)
        h = layers.Dropout(0.3)(h)
        expert_outputs.append(
            layers.Dense(n_classes, activation="softmax", name=f"expert{i}_out")(h)
        )

    pooled = layers.GlobalAveragePooling1D(name="gate_pool")(trunk)
    gate = layers.Dense(MOE_EXPERTS, activation="softmax", name="gate")(pooled)

    # Weight each expert's class distribution by its gate score and sum. The
    # result is still a distribution, so the usual cross-entropy applies.
    stacked = layers.Concatenate(axis=1)(
        [layers.Reshape((1, n_classes))(e) for e in expert_outputs]
    )
    out = layers.Dot(axes=1, name="mixture")([gate, stacked])
    out = layers.Reshape((n_classes,))(out)
    return Model(inp, out, name="moe")


BUILDERS: Dict[str, Callable[[int, int], Model]] = {
    "cnn": build_cnn,
    "lstm": build_lstm,
    "bilstm": build_bilstm,
    "cnn_bilstm": build_cnn_bilstm,
    "cnn_bilstm_attn": build_cnn_bilstm_attn,
    "cnn_bilstm_attn_masked": build_cnn_bilstm_attn_masked,
    "transformer": build_transformer,
    "moe": build_moe,
}


# --------------------------------------------------------------------------- #
# Train / evaluate
# --------------------------------------------------------------------------- #
def train_eval(
    name: str,
    X,
    Y,
    split,
    epochs: int,
    batch: int,
    label_smoothing: float = 0.0,
    lr_schedule: bool = False,
    fit_targets=None,
) -> Dict[str, float]:
    """Train one model and report train/val/test accuracy.

    ``fit_targets`` replaces ``Y[tr]`` as the training target, row for row
    (soft targets from ``imu2text.distill``). Validation, early stopping and
    every reported accuracy still use the labels in ``Y``.

    Two accuracy levers beyond the legacy defaults:

    - ``label_smoothing`` (default 0.0 = off): label smoothing regularizes the
      softmax by mixing the one-hot target with a uniform distribution. A
      value of 0.1 is the standard choice for classification with many
      classes. Unmeasured on this data - benchmark it before quoting a gain.
    - ``lr_schedule`` (default False): adds a ``ReduceLROnPlateau`` callback
      that halves the learning rate when validation accuracy plateaus. Helps
      the late-training regime where the default Adam LR is too aggressive.
    """
    tr, va, te = split
    print(f"  [{name}] training...", flush=True)
    maxlen, n_classes = X.shape[1], Y.shape[1]
    model = BUILDERS[name](maxlen, n_classes)
    loss = (
        tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
        if label_smoothing > 0
        else "categorical_crossentropy"
    )
    model.compile(optimizer="adam", loss=loss, metrics=["accuracy"])

    callbacks = [
        RestoreBest(
            monitor="val_accuracy", patience=8, restore_best_weights=True, mode="max"
        )
    ]
    if lr_schedule:
        callbacks.append(
            ReduceLROnPlateau(
                monitor="val_accuracy", factor=0.5, patience=3, min_lr=1e-5, mode="max"
            )
        )
    t0 = time.time()
    fitted = model.fit(
        X[tr],
        Y[tr] if fit_targets is None else fit_targets,
        validation_data=(X[va], Y[va]),
        epochs=epochs,
        batch_size=batch,
        verbose=0,
        callbacks=callbacks,
    )
    secs = time.time() - t0

    def acc(idx):
        pred = model.predict(X[idx], verbose=0)
        return float((np.argmax(pred, 1) == np.argmax(Y[idx], 1)).mean())

    test_proba = model.predict(X[te], verbose=0)
    result = {
        "model": name,
        "params": model.count_params(),
        "train_acc": acc(tr) * 100,
        "val_acc": acc(va) * 100,
        "test_acc": acc(te) * 100,
        "secs": secs,
        "test_proba": test_proba,
        "test_pred": np.argmax(test_proba, 1),
        "test_true": np.argmax(Y[te], 1),
        # Per-epoch loss and accuracy (training and validation), so a saved
        # run can draw its training curves without retraining.
        "history": {k: [float(v) for v in vals] for k, vals in fitted.history.items()},
        "keras_model": model,
    }
    print(
        f"  [{name}] done: test={result['test_acc']:.2f}% "
        f"train={result['train_acc']:.2f}% ({secs:.0f}s)",
        flush=True,
    )
    return result


def error_analysis(
    pred: np.ndarray, true: np.ndarray, classes: List[str], top: int = 12
) -> None:
    """Report where the errors go, not just how many there are.

    On the 52-class OnHW-chars task the class set is 26 letters in two cases,
    and case is largely a difference in *size*. Per-channel standardization
    removes absolute scale on purpose, so a case pair can be close to
    indistinguishable to the model. This prints how much of the error mass
    that accounts for: if case-insensitive accuracy is far above the plain
    figure, the headline number is limited by the label set rather than by
    the model, and more capacity or more epochs will not move it.
    """
    pred, true = np.asarray(pred), np.asarray(true)
    wrong = pred != true
    n_err = int(wrong.sum())
    print(
        f"\n  Error analysis on {len(true)} test samples "
        f"({n_err} wrong, {100 * n_err / len(true):.2f}% error)"
    )
    if not n_err:
        return

    # Case-insensitive view: fold 'A' and 'a' onto one label and re-score.
    folded = {i: c.lower() for i, c in enumerate(classes)}
    ci_correct = sum(folded[int(p)] == folded[int(t)] for p, t in zip(pred, true))
    ci_acc = 100 * ci_correct / len(true)
    case_only = sum(
        1 for p, t in zip(pred[wrong], true[wrong]) if folded[int(p)] == folded[int(t)]
    )
    print(
        f"  case-insensitive accuracy : {ci_acc:.2f}%  "
        f"(plain: {100 * (1 - n_err / len(true)):.2f}%)"
    )
    print(
        f"  errors that are case only : {case_only}/{n_err} "
        f"({100 * case_only / n_err:.1f}% of all errors)"
    )

    pairs: Dict[tuple, int] = {}
    for t, p in zip(true[wrong], pred[wrong]):
        pairs[(int(t), int(p))] = pairs.get((int(t), int(p)), 0) + 1
    ranked = sorted(pairs.items(), key=lambda kv: -kv[1])[:top]
    print(f"  top {len(ranked)} confusions (true -> predicted):")
    for (t, p), cnt in ranked:
        same = " [case pair]" if folded[t] == folded[p] else ""
        print(
            f"    {classes[t]!r} -> {classes[p]!r}: {cnt}"
            f" ({100 * cnt / n_err:.1f}% of errors){same}"
        )


def select_by_validation(rows):
    """Rank candidates using validation alone; test scores remain reporting only."""
    return sorted(rows, key=lambda row: row["val_acc"], reverse=True)


def main() -> None:
    """CLI: load a dataset, train the selected models, print the result table."""
    global RNN_UNITS, RNN_LAYERS, N_CHANNELS
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=list(BUILDERS),
        choices=list(BUILDERS),
        help="which architectures to run",
    )
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="seed for the train/val/test partition (default: --seed). Fix it "
        "and vary --seed to train ensemble members on the same split, so "
        "their test predictions line up sample for sample",
    )
    ap.add_argument(
        "--split",
        choices=["random", "writer"],
        default="writer",
        help="'writer' = writer-independent (unseen writers in test); "
        "'random' = stratified random (easier, leaks writer style)",
    )
    ap.add_argument(
        "--max-len",
        type=int,
        default=100,
        help="cap padded sequence length (mean len ~46) to bound RNN cost",
    )
    ap.add_argument(
        "--rnn-units",
        type=int,
        default=RNN_UNITS,
        help="(Bi)LSTM hidden units (paper ~100; lower is faster on CPU)",
    )
    ap.add_argument(
        "--rnn-layers",
        type=int,
        default=RNN_LAYERS,
        help="number of stacked (Bi)LSTM layers (paper ~2)",
    )
    ap.add_argument(
        "--augment",
        type=int,
        default=0,
        help="augmented copies per TRAIN sample (0 = off)",
    )
    ap.add_argument(
        "--aug-policy",
        choices=sorted(AUG_POLICIES),
        default="legacy",
        help="'legacy' (default) = jitter/scale/mag-warp/time-warp, "
        "the policy behind the 71.6%% on a guessed-writer (writer-dependent) "
        "split of OnHW-chars_L; "
        "'extended_air' is 'extended' plus pen-in-the-air time before and "
        "after the letter, for --max-len 200; "
        "'extended' adds rotation/channel-dropout/crop, which "
        "are unmeasured on this subset",
    )
    ap.add_argument(
        "--filter",
        choices=("none", "lowpass", "orientation"),
        default="none",
        help="signal conditioning before normalization: 'lowpass' removes "
        "high-frequency content, 'orientation' re-expresses both accelerometer "
        "triads in a fixed earth frame with gravity removed. Both measured "
        "lower than 'none' on OnHW-chars; see docs/rca_filters.md",
    )
    ap.add_argument(
        "--gyro-scale",
        type=float,
        default=None,
        metavar="UNITS_PER_DPS",
        help="gyroscope sensor units per degree per second, for --filter "
        "orientation. The archives ship raw counts with no datasheet; the "
        "default assumes a 16-bit MEMS part at +/-2000 dps",
    )
    ap.add_argument(
        "--onhw-symbols",
        default=None,
        metavar="DIR",
        help="use the official OnHW-symbols split in DIR (e.g. "
        "data/OnHW-symbols_equations_dep); the archive decides whether that "
        "split is writer-dependent or writer-independent",
    )
    ap.add_argument(
        "--symbols-kind",
        choices=("symbols", "equations"),
        default="symbols",
        help="--onhw-symbols: the _s files (single symbols) or the _e files "
        "(per-symbol slices of equations)",
    )
    ap.add_argument(
        "--both-hands",
        action="store_true",
        help="pool the right- and left-handed chars archives (needs both "
        "--onhw-chars and --onhw-chars-l) and report accuracy per population",
    )
    ap.add_argument(
        "--onhw-chars-l",
        default=None,
        metavar="DIR",
        help="left-handed OnHW-chars archive (data/OnHW-chars_L). It ships no "
        "official splits, so one is constructed here; --dependency picks "
        "writer-independent or random",
    )
    ap.add_argument(
        "--onhw-chars",
        default=None,
        metavar="DIR",
        help="use the official OnHW-chars .npy splits in DIR "
        "(e.g. data/onhw-chars_2021-06-30) instead of the "
        "pickle files and this script's own split",
    )
    ap.add_argument(
        "--case",
        choices=("lower", "upper", "both"),
        default="both",
        help="--onhw-chars: character set (both = 52 classes)",
    )
    ap.add_argument(
        "--dependency",
        choices=("dep", "indep"),
        default="indep",
        help="--onhw-chars: 'indep' is the writer-independent "
        "protocol the OnHW papers report",
    )
    ap.add_argument(
        "--fold", type=int, default=0, help="--onhw-chars: official fold index 0-4"
    )
    ap.add_argument(
        "--imu-file",
        default=None,
        help="your own data: pickle, list of (T, channels) float arrays",
    )
    ap.add_argument(
        "--gt-file", default=None, help="your own data: pickle, list of labels"
    )
    ap.add_argument(
        "--writers-file",
        default=None,
        help="your own data: pickle, one writer code per sample. Required "
        "for --split writer",
    )
    ap.add_argument(
        "--channels",
        type=int,
        default=N_CHANNELS,
        help="sensor channels per timestep (13 = OnHW pen)",
    )
    # ---- new accuracy levers ----
    ap.add_argument(
        "--norm",
        choices=("global", "per_sample", "per_writer"),
        default="global",
        help="input normalization: 'global' (default, leak-free, "
        "what the README numbers use); 'per_sample' (each "
        "sample by its own stats, leak-free); 'per_writer' "
        "(each writer by their own stats - TRANSDUCTIVE, "
        "needs several samples per test writer, so report "
        "any resulting number as transductive)",
    )
    ap.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="label smoothing factor (0 = off; 0.1 is the standard pick)",
    )
    ap.add_argument(
        "--lr-schedule",
        action="store_true",
        help="reduce LR on validation plateau (factor 0.5, patience 3)",
    )
    ap.add_argument(
        "--save-predictions",
        default=None,
        metavar="PATH",
        help="write the best model's test predictions to a .npz "
        "(true, pred, classes) so the error figure can be rebuilt "
        "without retraining",
    )
    ap.add_argument(
        "--save-weights",
        default=None,
        metavar="PATH",
        help="write the selected model's weights (name it *.weights.h5, "
        "which git ignores) and a .meta.npz beside it, so the run can "
        "teach a --distill student. Needs --norm global",
    )
    ap.add_argument(
        "--distill",
        nargs="+",
        default=None,
        metavar="WEIGHTS",
        help="train on the mean class probabilities of these --save-weights "
        "teachers, mixed with the labels by --distill-alpha. Teachers must "
        "come from the same split, --split-seed, --max-len and network size",
    )
    ap.add_argument(
        "--distill-alpha",
        type=float,
        default=0.7,
        help="--distill: weight on the teachers' probabilities (0 = labels "
        "only, 1 = teachers only)",
    )
    ap.add_argument(
        "--distill-temperature",
        type=float,
        default=1.0,
        help="--distill: flatten the teachers' mean probabilities, "
        "p ** (1 / T) renormalised; 1 leaves them as they are",
    )
    ap.add_argument(
        "--error-analysis",
        action="store_true",
        help="after training, break the test errors down by "
        "confusion pair and report case-insensitive accuracy",
    )
    ap.add_argument(
        "--deterministic",
        action="store_true",
        help="make a run bit-reproducible (op determinism + single "
        "thread). --seed alone does not: CPU thread scheduling "
        "still moves the result by several points. Slower, so "
        "use it when comparing configurations",
    )
    args = ap.parse_args()
    if (args.save_weights or args.distill) and args.norm != "global":
        raise SystemExit("--save-weights and --distill need --norm global")
    if args.distill and len(args.models) != 1:
        raise SystemExit("--distill trains one student: pass a single --models")

    RNN_UNITS, RNN_LAYERS = args.rnn_units, args.rnn_layers
    N_CHANNELS = args.channels

    # set_random_seed covers python's `random`, numpy and TF in one call.
    # tf.random.set_seed alone does NOT reach the Keras layer initializers, so
    # two runs with the same --seed started from different initial weights.
    tf.keras.utils.set_random_seed(args.seed)
    np.random.seed(args.seed)
    split_seed = args.seed if args.split_seed is None else args.split_seed
    if args.deterministic:
        # Seeding alone does not make a CPU run repeatable: parallel reductions
        # accumulate in whatever order threads finish, so two runs with the
        # same seed can land points apart. Pinning op determinism and running
        # single-threaded makes a run bit-reproducible, which is what a
        # before/after comparison needs. It is slower, so it is opt-in.
        tf.config.experimental.enable_op_determinism()
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(1)

    handedness = None
    if args.both_hands:
        if not (args.onhw_chars and args.onhw_chars_l):
            raise SystemExit("--both-hands needs --onhw-chars and --onhw-chars-l")
        x, y, classes, (tr, va, te), handedness = load_chars_both_hands(
            args.onhw_chars,
            args.onhw_chars_l,
            args.case,
            args.dependency,
            args.fold,
            split_seed,
        )
        n, n_classes = len(x), len(classes)
        writers = np.full(n, -1, dtype=np.int64)
        split_desc = f"pooled {args.case}/{args.dependency}, right + left"
    elif args.onhw_chars_l:
        x, y, classes, (tr, va, te) = load_chars_l_split(
            args.onhw_chars_l, args.case, args.dependency, split_seed
        )
        n, n_classes = len(x), len(classes)
        writers = np.full(n, -1, dtype=np.int64)
        protocol = "writer-independent" if args.dependency == "indep" else "random"
        split_desc = f"constructed {args.case}/{protocol} (left-handed)"
    elif args.onhw_symbols:
        x, y, classes, (tr, va, te), ds_protocol = load_symbols_split(
            args.onhw_symbols, args.symbols_kind, split_seed
        )
        n, n_classes = len(x), len(classes)
        writers = np.full(n, -1, dtype=np.int64)
        split_desc = f"official {args.symbols_kind} split, " + (
            "writer-independent" if ds_protocol else "writer-dependent"
        )
    elif args.onhw_chars:
        x, y, classes, (tr, va, te) = load_official_split(
            args.onhw_chars, args.case, args.dependency, args.fold, split_seed
        )
        n, n_classes = len(x), len(classes)
        # No per-sample writer IDs ship with these archives; the split already
        # encodes the writer partition. -1 keeps per-writer normalization and
        # make_split(mode="writer") from silently treating them as one writer.
        writers = np.full(n, -1, dtype=np.int64)
        split_desc = f"official {args.case}/{args.dependency}/fold{args.fold}, " + (
            "writer-independent" if args.dependency == "indep" else "writer-dependent"
        )
    else:
        if not (args.imu_file and args.gt_file):
            raise SystemExit(
                "no data given. Use --onhw-chars or --onhw-chars-l (download "
                "with `python -m imu2text.download`), --onhw-symbols, or your "
                "own --imu-file and --gt-file."
            )
        if args.split == "writer" and not args.writers_file:
            raise SystemExit(
                "--split writer needs real writer IDs: pass --writers-file. "
                "Guessing writers from label order puts the same person in "
                "train and test. Use --split random to split by sample instead."
            )
        x, y, classes = load_raw(args.imu_file, args.gt_file)
        n, n_classes = len(x), len(classes)
        if args.writers_file:
            with open(args.writers_file, "rb") as f:
                codes = np.array([str(c) for c in pickle.load(f)])
            if len(codes) != n:
                raise SystemExit(f"{len(codes)} writer codes for {n} samples")
            _, writers = np.unique(codes, return_inverse=True)  # codes -> int IDs
        else:
            writers = np.full(n, -1, dtype=np.int64)
        tr, va, te = make_split(n, y, split_seed, mode=args.split, writers=writers)
        split_desc = args.split
    if x and x[0].shape[1] != N_CHANNELS:
        raise SystemExit(
            f"data has {x[0].shape[1]} channels but --channels={N_CHANNELS}"
        )
    if args.filter != "none":
        # Condition the raw signal before anything is fitted to it, so the
        # scaler and the augmentation both see the filtered version.
        from . import filters as _filters  # noqa: PLC0415

        if args.gyro_scale is not None:
            _filters.GYRO_UNITS_PER_DPS = args.gyro_scale
        x = _filters.apply_filter(x, args.filter)

    if args.augment:
        aug_cfg = AUG_POLICIES[args.aug_policy]()
        x, y, writers, tr = augment_training(
            x, y, writers, tr, args.augment, args.seed, cfg=aug_cfg
        )
    split = (tr, va, te)
    maxlen = min(
        int(max(len(x[i]) for i in split[0])), args.max_len
    )  # TRAIN max, capped
    X, stats = normalize_and_pad(
        x, split[0], maxlen, writers=writers, mode=args.norm, return_stats=True
    )
    Y = to_categorical(y, num_classes=n_classes)

    extras = []
    if args.filter != "none":
        extras.append(f"filter={args.filter}")
    if args.norm != "global":
        extras.append(
            f"norm={args.norm}"
            + (" (TRANSDUCTIVE)" if args.norm == "per_writer" else "")
        )
    if args.label_smoothing > 0:
        extras.append(f"label smoothing={args.label_smoothing}")
    if args.lr_schedule:
        extras.append("LR-on-plateau")
    if args.distill:
        extras.append(
            f"distilled from {len(args.distill)} teachers, "
            f"alpha={args.distill_alpha}, T={args.distill_temperature}"
        )
    extras_str = (" | " + ", ".join(extras)) if extras else ""

    aug_desc = f"x{args.augment}" + (f" ({args.aug_policy})" if args.augment else "")
    # The .npy archives ship no writer IDs (all -1); counting uniques there
    # would report "1 writer", which reads as a real number and is not one.
    known_w = writers[:n][writers[:n] >= 0]
    w_desc = str(len(np.unique(known_w))) if len(known_w) else "not recorded"
    print(
        f"Samples: {n} | classes: {n_classes} | writers: {w_desc} "
        f"| split: {split_desc} | aug: {aug_desc} | maxlen: {maxlen} "
        f"| tr/va/te: {len(split[0])}/{len(split[1])}/{len(split[2])}{extras_str}"
    )
    print(
        f"Majority-class baseline (test): "
        f"{np.bincount(y[split[2]]).max() / len(split[2]) * 100:.2f}%\n"
    )

    # The protocol is a property of the split that was used, not of --split,
    # which the official-archive paths ignore. Saying "writer-independent"
    # under a writer-dependent archive would mislabel the number.
    if args.onhw_symbols or args.onhw_chars or args.onhw_chars_l or args.both_hands:
        label = split_desc
    else:
        label = "writer-independent" if args.split == "writer" else "random split"
    run_meta = {
        "split": label,
        "split_seed": split_seed,
        "maxlen": maxlen,
        "rnn_units": RNN_UNITS,
        "rnn_layers": RNN_LAYERS,
    }

    fit_targets = None
    if args.distill:
        from . import distill as _distill  # noqa: PLC0415

        # Teachers score the student's own training rows, augmented copies
        # included, each in the scaling it was trained with. Validation and
        # test rows are never passed to a teacher.
        teacher_probas = _distill.teacher_probabilities(
            args.distill, X[split[0]], stats, BUILDERS, run_meta, classes
        )
        fit_targets = _distill.distill_targets(
            Y[split[0]], teacher_probas, args.distill_alpha, args.distill_temperature
        )
        tf.keras.backend.clear_session()
        # Building the teachers drew from the global generators; reseed so
        # the student starts from the weights its --seed gives without them.
        tf.keras.utils.set_random_seed(args.seed)

    rows = [
        train_eval(
            m,
            X,
            Y,
            split,
            args.epochs,
            args.batch,
            label_smoothing=args.label_smoothing,
            lr_schedule=args.lr_schedule,
            fit_targets=fit_targets,
        )
        for m in args.models
    ]
    rows = select_by_validation(rows)

    table = [
        [
            r["model"],
            f"{r['params']:,}",
            f"{r['train_acc']:.2f}",
            f"{r['val_acc']:.2f}",
            f"{r['test_acc']:.2f}",
            f"{r['secs']:.0f}s",
        ]
        for r in rows
    ]
    headers = ["Model", "Params", "Train %", "Val %", "Test % (held-out)", "Time"]
    if tabulate is not None:
        print(tabulate(table, headers=headers, tablefmt="github"))
    else:
        print("\t".join(headers))
        for row in table:
            print("\t".join(map(str, row)))
    best = rows[0]
    print(
        f"\nSelected by validation: {best['model']} @ {best['test_acc']:.2f}% test "
        f"({n_classes}-class, {label})"
    )
    if handedness is not None:
        # A pooled figure is 93% right-handed by count, so it says almost
        # nothing about the left-handed half. Score each separately.
        te_idx = split[2]
        true = best["test_true"]
        pred = best["test_pred"]
        for code, name in ((0, "right-handed"), (1, "left-handed")):
            mask = handedness[te_idx] == code
            if mask.sum():
                acc = 100 * (true[mask] == pred[mask]).mean()
                print(f"  {name}: {acc:.2f}% on {int(mask.sum())} test samples")

    if args.save_predictions:
        os.makedirs(os.path.dirname(args.save_predictions) or ".", exist_ok=True)
        # proba keeps the full softmax, so ensembles and calibration can be
        # computed later without retraining; handedness is -1 when the run
        # did not pool the two archives.
        te_hand = (
            handedness[split[2]]
            if handedness is not None
            else np.full(len(split[2]), -1, dtype=np.int64)
        )
        np.savez_compressed(
            args.save_predictions,
            true=best["test_true"],
            pred=best["test_pred"],
            proba=best["test_proba"].astype(np.float32),
            handedness=te_hand,
            classes=np.array(classes),
            model=best["model"],
            test_acc=best["test_acc"],
            val_acc=best["val_acc"],
            train_acc=best["train_acc"],
            params=best["params"],
            history=json.dumps(best["history"]),
            seed=args.seed,
            split_seed=split_seed,
            split=label,
        )
        print(f"  wrote predictions to {args.save_predictions}")
    if args.save_weights:
        from . import distill as _distill  # noqa: PLC0415

        os.makedirs(os.path.dirname(args.save_weights) or ".", exist_ok=True)
        _distill.save_teacher(
            args.save_weights,
            best["keras_model"],
            stats,
            model=best["model"],
            classes=np.array(classes),
            seed=args.seed,
            **run_meta,
        )
        print(f"  wrote weights to {args.save_weights}")
    if args.error_analysis:
        error_analysis(best["test_pred"], best["test_true"], classes)


if __name__ == "__main__":
    main()
