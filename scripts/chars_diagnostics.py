"""Diagnostics on saved OnHW-chars predictions; no training, nothing fitted.

Three reports, each printed as Markdown:

``votes``    accuracy of a mean-probability vote over k of the saved seeds,
             averaged over every way of choosing k.
``lengths``  accuracy by recording length for one or more sets of saved
             predictions on one official fold.
``block``    what is different about a run of consecutive test rows, and
             what saved models score on it when the input is cropped,
             smoothed or has its force channel flattened. The input changes
             are test-time probes of the models, not a method: nothing here
             may be tuned on the test rows and then quoted as accuracy.

    python -m scripts.chars_diagnostics votes 'results/folds/both_indep_fold0_seed*.npz'
    python -m scripts.chars_diagnostics lengths DATA --fold 1 \\
        teacher='results/combo/folds/teacher_fold1_seed*.npz'
    python -m scripts.chars_diagnostics block DATA --fold 1 --rows 1000 1350 \\
        --weights teachers/fold1/seed*.weights.h5

"Contact" is pen-tip force (channel 12) above ``--force``, a heuristic for
pen on paper, as in ``scripts.length_study``.
"""

from __future__ import annotations

import argparse
import glob
from itertools import combinations

import numpy as np

FORCE = 12
BINS = ((0, 50), (50, 100), (100, 150), (150, 200), (200, 400), (400, 10**6))
SENSORS = {
    "front accelerometer": slice(0, 3),
    "rear accelerometer": slice(3, 6),
    "gyroscope": slice(6, 9),
    "magnetometer": slice(9, 12),
}


def load_runs(pattern: str) -> list:
    """Saved prediction files matching ``pattern``, in name order."""
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"no files match {pattern}")
    runs = []
    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            runs.append({"true": d["true"], "proba": d["proba"]})
    if any(not np.array_equal(r["true"], runs[0]["true"]) for r in runs):
        raise SystemExit(f"{pattern}: runs do not share one test set")
    return runs


def votes(pattern: str) -> None:
    """Vote accuracy by number of seeds, over every subset of that size."""
    runs = load_runs(pattern)
    true = runs[0]["true"]
    proba = np.stack([r["proba"] for r in runs])
    print("| Seeds in the vote | Subsets | Mean % | Min % | Max % |")
    print("|--:|--:|--:|--:|--:|")
    for k in range(1, len(runs) + 1):
        acc = [
            100 * np.mean(proba[list(c)].mean(0).argmax(1) == true)
            for c in combinations(range(len(runs)), k)
        ]
        print(
            f"| {k} | {len(acc)} | {np.mean(acc):.2f} | {min(acc):.2f} | {max(acc):.2f} |"
        )


def single_and_vote(runs: list, rows) -> tuple:
    """Mean single-model accuracy and vote accuracy on ``rows``, in percent."""
    true = runs[0]["true"][rows]
    single = np.mean([np.mean(r["proba"][rows].argmax(1) == true) for r in runs])
    vote = np.mean(np.mean([r["proba"][rows] for r in runs], 0).argmax(1) == true)
    return 100 * single, 100 * vote


def lengths(data: str, fold: int, named: list) -> None:
    """Accuracy by recording length for each ``name=glob`` in ``named``."""
    from imu2text.models import load_official_split

    x, _, _, (_, _, test) = load_official_split(data, "both", "indep", fold, 0)
    length = np.array([len(x[i]) for i in test])
    sets = [(n.split("=", 1)[0], load_runs(n.split("=", 1)[1])) for n in named]
    print(
        "| Steps | Recordings | "
        + " | ".join(f"{n} single / vote %" for n, _ in sets)
        + " |"
    )
    print("|---|--:|" + "--:|" * len(sets))
    for lo, hi in BINS:
        rows = np.flatnonzero((length >= lo) & (length < hi))
        if not rows.size:
            continue
        cells = ["%.1f / %.1f" % single_and_vote(r, rows) for _, r in sets]
        label = f"{lo} to {hi - 1}" if hi < 10**6 else f"{lo} or more"
        print(f"| {label} | {rows.size} | " + " | ".join(cells) + " |")


def contact(rec: np.ndarray, force: float) -> np.ndarray:
    """Indices of the steps with the pen on paper."""
    return np.flatnonzero(rec[:, FORCE] > force)


def roughness(rec: np.ndarray, channels: slice, force: float) -> float:
    """Mean step-to-step change of ``channels`` while the pen is on paper."""
    down = contact(rec, force)
    seg = rec[down][:, channels] if down.size > 5 else rec[:, channels]
    return float(np.abs(np.diff(seg, axis=0)).mean()) if len(seg) > 1 else np.nan


def crop(rec: np.ndarray, force: float, margin: int = 10) -> np.ndarray:
    """The recording from ``margin`` steps before contact to ``margin`` after."""
    down = contact(rec, force)
    return rec[max(0, down[0] - margin) : down[-1] + margin + 1] if down.size else rec


def smooth(rec: np.ndarray, width: int, channels: range) -> np.ndarray:
    """Moving average of ``width`` steps over ``channels``."""
    out = rec.copy()
    kernel = np.ones(width) / width
    for ch in channels:
        padded = np.pad(rec[:, ch], width // 2, mode="edge")
        out[:, ch] = np.convolve(padded, kernel, mode="valid")[: len(rec)]
    return out


def load_nets(weights: list, n_classes: int) -> list:
    """Saved models with the scaler each was trained with."""
    from imu2text import models as M
    from imu2text.distill import meta_path

    nets = []
    for path in weights:
        with np.load(meta_path(path), allow_pickle=False) as meta:
            mean, scale = meta["mean"], meta["scale"]
            maxlen, name = int(meta["maxlen"]), str(meta["model"])
        net = M.BUILDERS[name](maxlen, n_classes)
        net.load_weights(path)
        nets.append((net, mean, scale, maxlen))
    return nets


def score(nets: list, recs: list, true: np.ndarray) -> tuple:
    """Mean single-model and vote accuracy of ``nets`` on raw recordings."""
    out = []
    for net, mean, scale, maxlen in nets:
        batch = np.zeros((len(recs), maxlen, recs[0].shape[1]), np.float32)
        for i, rec in enumerate(recs):
            scaled = ((rec - mean) / scale)[:maxlen]
            batch[i, : len(scaled)] = scaled
        out.append(net.predict(batch, batch_size=512, verbose=0))
    single = np.mean([np.mean(p.argmax(1) == true) for p in out])
    return 100 * single, 100 * np.mean(np.mean(out, 0).argmax(1) == true)


def block(args: argparse.Namespace) -> None:
    """Describe the odd rows and probe the saved models on them."""
    from imu2text.models import load_official_split

    x, y, classes, (train, _, test) = load_official_split(
        args.data, "both", "indep", args.fold, 0
    )
    span = np.arange(args.rows[0], args.rows[1])
    mostly_air = np.array([np.median(x[test[j]][:, FORCE]) < args.force for j in span])
    odd = span[mostly_air]
    rest = np.setdiff1d(np.arange(len(test)), span)
    after = np.arange(odd[-1] + 1, odd[-1] + 121)
    print(
        f"Fold {args.fold}: {odd.size} test rows from {odd[0]} to {odd[-1]} with "
        f"median force under {args.force:.0f}; {rest.size} rows outside "
        f"{span[0]} to {span[-1]}.\n"
    )

    def med(rows, fn):
        return np.nanmedian([fn(x[test[j]]) for j in rows])

    print("| Median per recording | Odd rows | Other test rows | Training rows |")
    print("|---|--:|--:|--:|")
    stats = [
        ("Length, steps", len),
        ("Steps in contact", lambda r: contact(r, args.force).size),
    ] + [
        (
            f"Step-to-step change in contact, {name}",
            lambda r, c=ch: roughness(r, c, args.force),
        )
        for name, ch in SENSORS.items()
    ]
    for name, fn in stats:
        tr = np.nanmedian([fn(x[i]) for i in train[::3]])
        print(f"| {name} | {med(odd, fn):.0f} | {med(rest, fn):.0f} | {tr:.0f} |")
    front = SENSORS["front accelerometer"]
    level = med(odd, lambda r: roughness(r, front, args.force))
    tr_rough = np.array([roughness(x[i], front, args.force) for i in train])
    print(
        f"\n{100 * np.nanmean(tr_rough >= level):.2f}% of training recordings have a "
        f"front accelerometer at least as rough as the odd rows' median.\n"
    )

    nets = load_nets(args.weights, len(classes))
    true = np.asarray(y)[test]
    air_force = float(np.median(np.concatenate([x[i][:, FORCE] for i in train[::5]])))

    def flat_force(rec):
        out = rec.copy()
        out[:, FORCE] = air_force
        return out

    sample = rest[::12]
    probes = [
        ("As recorded", lambda r: r),
        ("Cropped to contact, 10 steps each side", lambda r: crop(r, args.force)),
        ("Cropped, 30 steps each side", lambda r: crop(r, args.force, 30)),
        ("Accelerometers averaged over 5 steps", lambda r: smooth(r, 5, range(6))),
        ("Cropped and averaged", lambda r: smooth(crop(r, args.force), 5, range(6))),
        ("Force channel set to the training median", flat_force),
    ]
    print(
        f"| Input, {len(nets)} saved models | Odd rows single / vote % "
        f"| {sample.size} other rows single / vote % |"
    )
    print("|---|--:|--:|")
    for name, fn in probes:
        cells = [
            "%.1f / %.1f"
            % score(nets, [fn(x[test[j]].astype(np.float32)) for j in rows], true[rows])
            for rows in (odd, sample)
        ]
        print(f"| {name} | {cells[0]} | {cells[1]} |")
    recs = [x[test[j]].astype(np.float32) for j in after]
    print(
        f"\nThe {after.size} rows after the odd rows, as recorded: "
        "%.1f / %.1f." % score(nets, recs, true[after])
    )


def main() -> None:
    """Parse the command line and print one report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    sub = parser.add_subparsers(dest="report", required=True)
    p = sub.add_parser("votes")
    p.add_argument("pattern")
    p = sub.add_parser("lengths")
    p.add_argument("data")
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("named", nargs="+", metavar="name=glob")
    p = sub.add_parser("block")
    p.add_argument("data")
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--rows", type=int, nargs=2, required=True)
    p.add_argument("--force", type=float, default=300.0)
    p.add_argument("--weights", nargs="+", required=True)
    args = parser.parse_args()
    if args.report == "votes":
        votes(args.pattern)
    elif args.report == "lengths":
        lengths(args.data, args.fold, args.named)
    else:
        block(args)


if __name__ == "__main__":
    main()
