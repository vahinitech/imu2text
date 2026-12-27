# Benchmark results

Results, error analysis and the accuracy ceiling for the OnHW tasks; the README
has the short version. WI is writer-independent (whole writers held out), WD is
writer-dependent, CRR is character recognition rate. CER and WER are error
rates, so lower is better. Quote the official benchmark against the
literature and say which folds: 72.5% WI is fold 0 with one seed, and the mean
over the five folds is 69.3% ([All five folds](#all-five-folds)). The
OnHW-chars_L figures only track changes within this repo.

## At a glance

"Published" is the CNN+BiLSTM row of Ott et al., ACM MM 2022, Tables 2 and 3,
right-handed writers.

| Task | Split | Ours | Published | Details |
|---|---|--:|--:|---|
| OnHW-chars, 52 classes | official WI, fold 0 | **72.46** | 68.06 | [OnHW-chars](#onhw-chars-official-benchmark) |
| OnHW-chars, 26 lower / upper | official WI, fold 0 | 82.45 / 86.78 | 79.48 / 85.60 | [OnHW-chars](#onhw-chars-official-benchmark) |
| OnHW-chars, 52 classes, case-insensitive | official WI, fold 0 | 84.34 | n/a | [Error analysis](#where-the-remaining-error-is) |
| OnHW-chars, 52 classes, 5-seed ensemble | official WI, fold 0 | **74.46** | n/a | [Uncertainty](uncertainty.md#results) |
| OnHW-chars, 52 classes, mean of 5 folds and 5 seeds | official WI, folds 0 to 4 | 69.28 | 68.06 | [All five folds](#all-five-folds) |
| OnHW-chars, 52 classes, one distilled model, same mean | official WI, folds 0 to 4 | **71.97** | n/a | [Distilling](#distilling-the-seed-vote) |
| OnHW-chars, 52 classes, 5-seed vote of distilled models | official WI, folds 0 to 4 | **74.01** | n/a | [Distilling](#distilling-the-seed-vote) |
| OnHW-symbols, 15 classes | official WI | 72.83 | 79.51 | [Symbols and equations](#onhw-symbols-and-onhw-equations) |
| OnHW-equations (split), 15 classes | official WI | **87.04** | 83.88 | [Symbols and equations](#onhw-symbols-and-onhw-equations) |
| OnHW-equations (split), digits / whole numbers | official WI, seed 0 | 87.35 / 76.10 | n/a | [Numbers](#numbers) |
| OnHW-words500, 30 epochs, lexicon | official WI | CER 32.65 / WER 40.23 | not in these tables | [Words](#onhw-words500) |
| OnHW-words500, 15 epochs, refit, greedy | `Words500_indep_02` fold 0 | CER 53.95% / WER 91.10% | n/a | [Words](#onhw-words500) |
| OnHW-words500, same refit, exact lexicon scoring | `Words500_indep_02` fold 0 | 40.78% words exact, CER 45.39% | n/a | [Words](#onhw-words500) |
| OnHW-chars_L (left-handed), 52 classes | constructed WI, 9 writers | 26.86 | n/a | [Coverage](#coverage-by-dataset) |

The 52-class ceiling is the sensor: 43.1% of the remaining errors are a letter
read as its own other case.

## Coverage by dataset

| Dataset | Task | Classes | Samples | Model trained | Split | Ours | Published |
|---|---|--:|--:|---|---|--:|--:|
| OnHW-chars, right | classification | 52 | 31,275 | CNN+BiLSTM+attn, aug, LS, LR sched | official WD | 80.07 | 78.17 |
| OnHW-chars, right | classification | 52 | 31,275 | same | official WI | **72.46** | 68.06 |
| OnHW-chars, right | classification | 26 lower | 15,625 | same | official WD | 88.25 | 88.85 |
| OnHW-chars, right | classification | 26 lower | 15,625 | same | official WI | 82.45 | 79.48 |
| OnHW-chars, right | classification | 26 upper | 15,650 | same | official WD | 91.43 | 92.15 |
| OnHW-chars, right | classification | 26 upper | 15,650 | same | official WI | 86.78 | 85.60 |
| OnHW-chars, left | classification | 52 | 2,270 | same | constructed random | 72.91 | 82.80 |
| OnHW-chars, left | classification | 52 | 2,270 | same | constructed WI | 26.86 | 32.00 |
| OnHW-chars, left | classification | 26 lower | ~1,135 | same | constructed random | 77.78 | 94.70 |
| OnHW-chars, left | classification | 26 lower | ~1,135 | same | constructed WI | 25.96 | 43.60 |
| OnHW-chars, left | classification | 26 upper | ~1,135 | same | constructed random | 77.39 | 91.90 |
| OnHW-chars, left | classification | 26 upper | ~1,135 | same | constructed WI | 34.93 | 43.62 |
| OnHW-symbols | classification | 15 | 2,326 | same | official WD | 95.77 | 96.20 |
| OnHW-symbols | classification | 15 | 2,326 | same | official WI | 72.83 | 79.51 |
| OnHW-equations, split | classification | 15 | 39,643 | CNN+BiLSTM+attn | official WD | 95.33 | 95.70 |
| OnHW-equations, split | classification | 15 | 39,643 | CNN+BiLSTM+attn | official WI | **87.04** | 83.88 |
| OnHW-words500 | seq2seq, CTC | 59 charset | 25,207 | CNN+BiLSTM+CTC, greedy | official WI | CER 38.08 / WER 73.17 | not in these tables |
| OnHW-words500 | seq2seq, CTC | 59 charset | 25,207 | same, lexicon-constrained | official WI | **CER 32.65 / WER 40.23** | not in these tables |
| OnHW-wordsRandom | seq2seq, CTC | 59 charset | 14,641 | none | n/a | n/a | n/a |
| OnHW-wordsTraj | seq2seq + trajectory | 59 charset | 16,752 | none | n/a | n/a | n/a |

Left-handed rows are indicative only. OnHW-chars_L is 2,270 samples from 9
writers as flat pickles with **no official splits**; Ott et al. built their own
and ours are built separately, so no cell is like-for-like. Our "random" column
is not a writer-dependent split, and run-to-run spread is about 5 points against
0.2 on the right-handed archive. `imu2text/chars.py` loads real writer IDs, so
`make_split(mode="writer")` works on it.

Loaders exist for every dataset above except wordsRandom and wordsTraj.
wordsTraj also needs a trajectory error metric and has 2 writers, so it has no
WI split. `imu2text/words.py` loads OnHW-words500 and implements
lexicon-constrained CTC decoding. Open work: issue
[#11](https://github.com/vahinitech/imu2text/issues/11) and the trajectory
thread in [roadmap.md](roadmap.md).

## OnHW-chars, official benchmark

The published dataset and splits: 31,275 samples, 119 writers, 52 classes,
`both/indep/fold0`. The download is 896 MB.

```bash
python -m imu2text.download onhw_chars --out ./data
python -m imu2text.models --models cnn_bilstm_attn \
    --onhw-chars data/onhw-chars_2021-06-30 \
    --case both --dependency indep --fold 0 \
    --augment 2 --aug-policy extended \
    --label-smoothing 0.1 --lr-schedule --epochs 30
```

CNN+BiLSTM, 30 epochs, seed 0, official train/test partition:

| Configuration | Train % | WI Test % |
|---|--:|--:|
| 1×BiLSTM-64 | 90.1 | 69.2 |
| 1×BiLSTM-64, attention pooling | 89.4 | 69.0 |
| 1×BiLSTM-64 + augmentation ×2 (`extended`) | 90.1 | 70.0 |
| 2×BiLSTM-100 | 95.5 | 69.6 |
| 2×BiLSTM-100 + label smoothing 0.1 + LR schedule | 98.1 | 70.8 |
| 2×BiLSTM-100 + those + augmentation ×2 | 99.2 | 70.4 |
| 1×BiLSTM-64, attention pooling + augmentation ×2 | 89.5 | 70.9 |
| **the same + label smoothing 0.1 + LR schedule** | 92.1 | **72.5** |
| majority baseline | n/a | 1.9 |

Single seed, fold 0. With `--deterministic` the baseline and best rows give
69.29% and 72.26%, both within 0.2 points. The best row is 3.3 points above
1×BiLSTM-64 with a third of the parameters of 2×BiLSTM-100.

The train column tells the story. Capacity buys +0.4 (2×100 over 1×64) while
train accuracy climbs from 90% to 95%. Stack every regulariser on the big model
and it memorises the augmented copies too: 99.2% train, 70.4% test. The small
model with every lever on holds train to 92.1%, eight points below the 2×100
models, and that restraint becomes test accuracy. Attention pooling alone was a
wash (69.0 against 69.2); with augmentation it adds +0.9, and label smoothing
plus the LR schedule add another +1.6 (`--models cnn_bilstm_attn`).

### Against Ott et al., Table 3

Six official splits, fold 0, 30 epochs, single seed. Published rows are Ott et
al., ACM MM 2022, Table 3, right-handed writers.

| Method | Lower WD | Lower WI | Upper WD | Upper WI | Comb WD | Comb WI |
|---|--:|--:|--:|--:|--:|--:|
| CNN+BiLSTM [60] | 88.85 | 79.48 | 92.15 | 85.60 | 78.17 | 68.06 |
| InceptionTime [25] | 84.14 | 75.28 | 87.80 | 81.62 | 70.43 | 61.68 |
| ResNet [86] | 83.01 | 71.93 | 86.41 | 78.03 | 68.56 | 58.74 |
| LSTM-FCN [45] | 81.43 | 71.41 | 85.43 | 77.07 | 67.34 | 57.93 |
| CNN+BiLSTM (this repo) | 85.35 | 80.24 | 88.29 | 82.98 | 75.79 | 67.32 |
| **CNN+BiLSTM+attn, aug x2, LS, LR sched** | 88.25 | **82.45** | 91.43 | **86.78** | **80.07** | **72.46** |

```bash
python scripts/make_comparison_table.py --config best --epochs 30
```

Our plain CNN+BiLSTM is within 0.7-3.9 points of theirs, above on lower WI. The
tuned one leads on all three WI cells (+2.97, +1.18, +4.40) and combined WD
(+1.90), and trails by 0.60 and 0.72 (0.6-0.7) on the two single-case WD cells.

Table 4 of the same paper is not comparable. It measures supervised domain
adaptation from right- to **left-handed** writers, scored on a small
left-handed validation set: its baseline is 25.19% combined and adaptation
lifts it to ~96%, hence 85.09 (kMMD, OnHW-symbols) and 100.00 (OnHW-chars
lower). This repo does no domain adaptation.

### Checkpoint regression

`cnn_bilstm_attn` was rerun before and after the evaluation fix on
`both/indep/fold0`: 31,275 raw recordings, 23,316 nonempty official training
recordings, 7,956 test recordings, 52 classes, inner fitting/validation
19,819/3,497, two augmented copies giving 59,457 fitting examples. Both seed-0
deterministic runs score **72.26%** with **zero changed test predictions** and
91.24%/81.41% train/validation accuracy. See the
[run metadata](../results/ctc/character_runs.json) and
[error breakdowns](../results/ctc/chars_fixed_seed0.txt).

### Masking the padding

About half of every OnHW-chars input is zero padding (median 44 steps against
`--max-len 100`), and the BiLSTM, attention softmax and max pool of
`cnn_bilstm_attn` all read it. `cnn_bilstm_attn_masked` masks it out and is
otherwise identical (`tests/test_masked_model.py` checks that its output no
longer depends on the padding length). Official `both/indep/fold0`, 52
classes, the best configuration above, `--deterministic`, seeds 0 to 3, both
models with the in-range `channel_dropout`:

| | Plain | Masked |
|---|--:|--:|
| Test, mean of 4 seeds | 72.45% | 72.67% |
| Case-insensitive, mean | 84.09% | 84.66% |
| 4-seed vote | 74.95% | 75.25% |

**No clear gain.** Masked is ahead on three seeds and behind on one; the
paired difference is +0.22 points with a standard deviation of 0.49
(t = 0.89 on 3 degrees of freedom), inside the seed-to-seed spread. Masking
stays available as `--models cnn_bilstm_attn_masked` and is not the default.
Per seed: [results/masking/summary.md](../results/masking/summary.md), from
`python -m scripts.compare_seeds`.

### All five folds

Every table above is fold 0. The archive ships five writer-independent folds,
and they are not equally hard. The best configuration above
(`cnn_bilstm_attn`, `--augment 2 --aug-policy extended`, label smoothing 0.1,
LR schedule, 30 epochs), 52 classes, `--deterministic`, seeds 0 to 4 on each
official `both/indep` fold:

| Fold | Test rows | One model, mean (min to max) | 5-seed vote | Vote, case-insensitive |
|--:|--:|--:|--:|--:|
| 0 | 7,956 | 72.02% (71.78 to 72.31) | 74.61% | 86.44% |
| 1 | 7,590 | 70.07% (69.42 to 70.58) | 73.07% | 84.15% |
| 2 | 7,541 | 70.36% (69.74 to 70.88) | 73.01% | 85.08% |
| 3 | 7,353 | 62.33% (61.55 to 63.05) | 65.81% | 77.21% |
| 4 | 8,060 | 71.64% (71.25 to 72.34) | 73.86% | 86.20% |
| mean | | 69.28% | 72.07% | |

**Fold 0 is the easiest fold and flatters the model by 2.7 points.** The
5-fold mean of one model is 69.28%, against 68.06% published for CNN+BiLSTM
(Ott et al., ACM MM 2022, Table 3). I have not confirmed that the published
figure is a 5-fold mean, so read the 1.2 point margin as indicative. Fold 3
sits 8 to 10 points under the others, and seeds on one fold spread by about
one point, so a fold 0 result does not carry to the other folds without a
run. Per fold, with the abstention tables:
[results/folds/summary.md](../results/folds/summary.md).

These runs do not reproduce the absolute numbers of the masking table.
Seeds 0 to 3 of this configuration on fold 0 average 72.06% here against
72.45% there, with no change to `imu2text/` between the two sets. A rerun
on the machine used here reproduced a saved run's probabilities exactly, so
`--deterministic` repeats on one machine; my reading, not verified, is that
it does not repeat across machines or library builds. Compare numbers only
inside one table, or between tables that share their baseline files.

### More seeds and more augmented copies

Two cheap levers, both on fold 0, 52 classes, `--deterministic`, the
configuration of the table above.

Ten seeds, 0 to 9. The vote is the mean probability over k of the ten runs,
averaged over every way of choosing k:

| Seeds in the vote | 1 | 2 | 3 | 5 | 7 | 10 |
|---|--:|--:|--:|--:|--:|--:|
| Test, mean over subsets | 72.08% | 73.75% | 74.30% | 74.74% | 74.88% | 75.01% |

Three seeds give 2.2 of the 2.9 points that ten give; past five the gain is
under 0.3 points. From
`python -m scripts.chars_diagnostics votes`, saved as
[results/diagnostics/votes_fold0.md](../results/diagnostics/votes_fold0.md).

Five augmented copies of each training recording instead of two
(`--augment 5`), seeds 0 to 4, paired by seed:

| | `--augment 2` | `--augment 5` |
|---|--:|--:|
| Test, mean of 5 seeds | 72.02% | 72.65% |
| Paired gain | | +0.63 (sd 0.57) |
| Seeds ahead | | 5 of 5 |
| 5-seed vote | 74.61% | 74.95% |

A small gain, between +0.1 and +1.4 by seed, for twice the training
examples. Per seed: [results/aug5/summary.md](../results/aug5/summary.md).

### Longer inputs

`--max-len 100` cuts any recording longer than one second; fold 1 has 244
of those in its test set and fold 3 has 449. The masked model at 100 and at 200
steps, 52 classes, `--deterministic`, seeds 0 to 4, paired by seed:

| Fold | 100 steps | 200 steps | Paired gain (sd) | Seeds ahead | Vote, 100 | Vote, 200 |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 70.21% | 70.36% | +0.15 (0.45) | 3 of 5 | 73.10% | 73.81% |
| 3 | 63.43% | 64.39% | +0.97 (0.81) | 5 of 5 | 67.17% | 67.96% |

Fold 3 gains about a point; fold 1 does not move outside its seed spread.
200 steps doubles the padded length, which is why this was tested on the
masked model only. Per seed:
[results/maxlen/summary_fold1.md](../results/maxlen/summary_fold1.md) and
[summary_fold3.md](../results/maxlen/summary_fold3.md).

### Distilling the seed vote

A vote over five seeds beats any one of them by about 2.6 points, but it
runs five models per letter. Distillation (Hinton, Vinyals and Dean, 2015)
trains one model of the same size on the vote's output, so a single model
keeps part of that gain.

The procedure has two steps, both on the same official fold and split seed:

1. Train the teachers: the normal configuration, one run per seed, with
   `--save-weights`. Each run writes its weights and a sidecar holding its
   scaler, class order, split, sequence length and network size.
2. Train the student: the same configuration plus `--distill` naming the
   teacher files. Each teacher scores the student's training rows, augmented
   copies included, in the teacher's own scaling. The student's training
   target for a row is `(1 - alpha)` times the one-hot label plus `alpha`
   times the teachers' mean probabilities, softened by the temperature.

```bash
# a teacher, once per seed
python -m imu2text.models --models cnn_bilstm_attn \
    --onhw-chars DATA --case both --dependency indep --fold 0 \
    --augment 2 --aug-policy extended --label-smoothing 0.1 --lr-schedule \
    --epochs 30 --seed 0 --split-seed 0 --deterministic \
    --save-weights teachers/seed0.weights.h5 \
    --save-predictions results/distill/teacher_seed0.npz

# a student: the same line, without --save-weights, plus
    --distill teachers/seed*.weights.h5 \
    --distill-alpha 0.7 --distill-temperature 2
```

Only training rows get soft targets. Validation and test keep their labels,
and no teacher sees a test row before scoring. A teacher from another split,
sequence length or network size is refused, because a different split could
mean it trained on the student's validation rows. Teacher weights are
trained on OnHW and stay out of git. The code is `imu2text/distill.py`,
tested by `tests/test_distill.py`.

Official `both/indep/fold0`, writer-independent, 52 classes,
`cnn_bilstm_attn`, `--deterministic`, seeds 0 to 4, `alpha` 0.7. The
teachers are the five runs the students learn from:

| | Teacher | Student, T = 1 | Student, T = 2 |
|---|--:|--:|--:|
| Test, mean of 5 seeds | 72.02% | 73.02% | 73.22% |
| Paired gain over the teacher | | +1.00 (sd 0.87) | +1.19 (sd 0.17) |
| Seeds ahead | | 4 of 5 | 5 of 5 |
| Case-insensitive, mean | 84.09% | 84.98% | 85.28% |
| 5-seed vote | 74.61% | 74.60% | 75.16% |

**One model gains about 1.2 points**, a bit under half of what the vote
gains. Temperature 2 is the one to use: its mean is only 0.2 points above
temperature 1, but every seed gains between 1.0 and 1.4 points, where
temperature 1 ranges from 0 to 2.1. This is fold 0 only; the other folds
need their own teachers. Per seed:
[results/distill/summary_t1.md](../results/distill/summary_t1.md) and
[summary_t2.md](../results/distill/summary_t2.md).

The gain stacks with the masked model at `--max-len 200` and five augmented
copies. Same fold, classes and seeds, `--deterministic`,
`cnn_bilstm_attn_masked`; the student uses `alpha` 0.7 and temperature 2,
and its teachers are the five runs in the middle column:

| | 200 steps, `--augment 2` | 200 steps, `--augment 5` | The same, distilled |
|---|--:|--:|--:|
| Test, mean of 5 seeds | 72.58% | 73.38% | 74.69% |
| Paired gain over the column to the left | | +0.80 (sd 0.51) | +1.31 (sd 0.78) |
| Seeds ahead | | 5 of 5 | 5 of 5 |
| Case-insensitive, mean | 84.79% | 85.48% | 86.59% |
| 5-seed vote | 74.86% | 75.64% | 76.51% |

One distilled model at 74.69% matches the 5-seed vote of the plain
configuration (74.61%) and is 2.67 points above one plain model (72.02%).
The first column differs from that plain model in two things at once,
masking and 200 steps, so its 0.56 points are not split between them here.
Per seed: [results/combo/summary_aug.md](../results/combo/summary_aug.md)
and [summary_student.md](../results/combo/summary_student.md).

The same recipe on every official fold, each fold with its own five
teachers. "Baseline" is the configuration of
[All five folds](#all-five-folds); teacher and student are
`cnn_bilstm_attn_masked` at 200 steps with `--augment 5`, and the student
is distilled with `alpha` 0.7 and temperature 2. 52 classes,
`--deterministic`, seeds 0 to 4:

| Fold | Baseline, one model | Teacher, one model | Student, one model | Student gain over baseline (sd) | Baseline vote | Student vote |
|--:|--:|--:|--:|--:|--:|--:|
| 0 | 72.02% | 73.38% | 74.69% | +2.67 (0.18) | 74.61% | 76.51% |
| 1 | 70.07% | 71.28% | 71.98% | +1.91 (0.76) | 73.07% | 74.53% |
| 2 | 70.36% | 71.12% | 72.17% | +1.81 (0.27) | 73.01% | 74.47% |
| 3 | 62.33% | 65.28% | 66.91% | +4.58 (0.76) | 65.81% | 69.03% |
| 4 | 71.64% | 72.75% | 74.10% | +2.47 (0.64) | 73.86% | 75.50% |
| mean | 69.28% | 70.76% | 71.97% | +2.69 | 72.07% | 74.01% |

The student is ahead of its baseline on all 25 fold and seed pairs. One
distilled model (71.97%) is level with the baseline's 5-seed vote (72.07%),
one model in place of five, and a vote of five students adds two more
points. Fold 3 gains most, 4.6 points, and most of that comes from the 200
steps and the extra copies before distillation. The student's
case-insensitive mean is 83.89%. The cost is in training: five teachers and
then the student per fold, each on twice the examples and twice the padded
length of a baseline run. Per fold:
[results/combo/folds/summary.md](../results/combo/folds/summary.md).

### In-air time augmentation

Some recordings start long before the pen touches the paper
([Long recordings](#long-recordings)). `--aug-policy extended_air` copies
that: with probability 0.3 an augmented copy is lengthened, up to 200
steps, with in-air stretches taken from the start and end of other training
recordings and joined without a jump in the motion channels. The donor
stretches come from training rows only (`imu2text/augment.py`,
`tests/test_augment.py`). Against the teachers above (masked, 200 steps,
`--augment 5`, no distillation), 52 classes, `--deterministic`, seeds 0 to
4, paired by seed:

| Fold | `extended` | `extended_air` | Paired gain (sd) | Seeds ahead | Vote, `extended` | Vote, `extended_air` |
|--:|--:|--:|--:|--:|--:|--:|
| 0 | 73.38% | 73.32% | -0.06 (0.77) | 2 of 5 | 75.64% | 75.67% |
| 1 | 71.28% | 71.49% | +0.22 (0.45) | 3 of 5 | 74.14% | 74.44% |
| 3 | 65.28% | 65.87% | +0.59 (0.26) | 5 of 5 | 68.56% | 69.29% |

**Not the default.** Fold 3 gains 0.6 points on every seed; folds 0 and 1
do not move outside their seed spread, and the long fold 1 recordings it
was written for did not improve (the last column of the table under
[Long recordings](#long-recordings)). Folds 2 and 4 are not run. I chose
folds 1 and 3 because they have the long recordings, so the fold 3 gain is
the favourable case, not an estimate for the benchmark. Per seed:
`results/airtime/summary_fold0.md`, `summary_fold1.md` and
`summary_fold3.md`.

## Where the remaining error is

```bash
python -m imu2text.models --models cnn_bilstm_attn \
    --onhw-chars data/onhw-chars_2021-06-30 --case both --dependency indep \
    --fold 0 --epochs 30 --augment 2 --aug-policy extended \
    --label-smoothing 0.1 --lr-schedule --error-analysis
```

```
Error analysis on 7956 test samples (2191 wrong, 27.54% error)
case-insensitive accuracy : 84.34%  (plain: 72.46%)
errors that are case only : 945/2191 (43.1% of all errors)
top 12 confusions: 's'->'S' 'o'->'O' 'w'->'W' 'v'->'V' 'z'->'Z' 'u'->'U'
                   'x'->'X' 'c'->'C' 'p'->'P' 'W'->'w' 'Y'->'y' 'y'->'Y'
```

All twelve top confusions of the 72.5% model are a letter read as its own other
case; folding case gives 84.3%, so about twelve points of error is upper versus
lower. The 20-epoch baseline had 38.4% of its errors in case; going from 68.0%
to 72.5% raised the share to 43.1% because the fixable errors got fixed.

![Where the OnHW-chars errors are](../results/error_analysis.png)

```bash
python -m imu2text.models --models cnn_bilstm_attn \
    --onhw-chars data/onhw-chars_2021-06-30 --case both --dependency indep \
    --fold 0 --epochs 30 --augment 2 --aug-policy extended \
    --label-smoothing 0.1 --lr-schedule \
    --save-predictions results/predictions_official_fold0.npz

python scripts/plot_error_analysis.py \
    --predictions results/predictions_official_fold0.npz \
    --onhw-chars data/onhw-chars_2021-06-30
```

Panel A drops the diagonal; the two red lines, 26 off it, are where same-letter
case errors land, and almost all the mass is there. Values are in
`results/error_analysis_confusions.csv`.

**The sensor cannot resolve it.** For same-shape pairs (C/c, O/o, S/s, U/u, V/v,
W/w, X/x, Z/z, K/k, P/p) only size differs, and an IMU measures acceleration,
not position. AUC over the test set (0.5 = a coin flip):

| Cue | Same-shape pairs | Differently-shaped pairs (A/a, E/e, R/r, B/b, H/h) |
|---|--:|--:|
| Acceleration RMS | 0.541 | 0.36–0.54 |
| Sequence duration | 0.590 | 0.83–0.95 |

Acceleration scales as size / time², and capitals are written both larger and
proportionally faster, so the two cancel. Duration does not help either:
same-shape pairs differ in length by a factor of 1.08, against 1.31 for
differently-shaped pairs.

Removing case confirms it (same model, 20 epochs, `indep/fold0`):

| Task | WI Test % |
|---|--:|
| 52-class (`--case both`) | 68.0 |
| the same model scored case-insensitively | 80.3 |
| 26-class lowercase (`--case lower`) | 78.5 |
| 26-class uppercase (`--case upper`) | 81.8 |

All three land near 80%, and the un-augmented 81.8% is near the published
uppercase WI figure (85.60, CNN+BiLSTM, Ott et al., ACM MM 2022, Table 3). Wehbi et al., "Towards an IMU-based Pen Online
Handwriting Recognizer" (FAU Erlangen, their own word dataset) found 26% of a
CTC word model's errors were substitutions "between characters that look
similar in both uppercase and lowercase, such as 'P-p', 'K-k', and 'S-s'"; the
other 68% were cursive segmentation errors.

So capacity bought +0.4, and regularisation, which works on the 61.6% of the 68.0% baseline's
errors that are not case, bought more. A bigger model will not move the ceiling. These
would: score a 26-class split (they ship for this reason; say which you ran),
give the model word context so case follows position ("cat" and "Cat"), as a
word-level CTC model with a lexicon does (`imu2text/seq2seq.py`,
`docs/roadmap.md`), or add a sensor that sees position, like the
tablet-and-camera rig behind OnHW-wordsTraj.

### Long recordings

Case is the largest error. The second is length: a recording much longer
than its letter is read badly. Official `both/indep` folds 1 and 3, 52
classes, seeds 0 to 4, accuracy of one model (mean of the five) and of the
5-seed vote, by recording length. Baseline, teacher and student are the
columns of the five-fold table under
[Distilling the seed vote](#distilling-the-seed-vote); the last column is
the [in-air time augmentation](#in-air-time-augmentation).

Fold 1:

| Steps | Recordings | Baseline, 100 steps | Teacher, 200 steps | Student | `extended_air` |
|---|--:|--:|--:|--:|--:|
| 0 to 49 | 4,860 | 68.3 / 71.5 | 68.7 / 71.7 | 69.5 / 72.3 | 69.3 / 72.2 |
| 50 to 99 | 2,486 | 78.4 / 81.1 | 79.7 / 81.6 | 80.0 / 81.9 | 79.3 / 81.9 |
| 100 to 149 | 81 | 42.7 / 46.9 | 56.8 / 63.0 | 58.5 / 63.0 | 53.3 / 60.5 |
| 150 to 199 | 101 | 8.1 / 11.9 | 28.7 / 39.6 | 32.5 / 41.6 | 30.3 / 37.6 |
| 200 to 399 | 51 | 10.2 / 11.8 | 26.7 / 33.3 | 29.8 / 29.4 | 29.0 / 39.2 |
| 400 or more | 11 | 1.8 / 0.0 | 21.8 / 27.3 | 14.5 / 18.2 | 12.7 / 9.1 |

Fold 3:

| Steps | Recordings | Baseline, 100 steps | Teacher, 200 steps | Student | `extended_air` |
|---|--:|--:|--:|--:|--:|
| 0 to 49 | 3,800 | 63.5 / 66.5 | 64.9 / 67.5 | 66.2 / 67.9 | 65.7 / 68.6 |
| 50 to 99 | 3,104 | 64.5 / 68.2 | 66.6 / 70.1 | 68.5 / 70.8 | 66.7 / 70.2 |
| 100 to 149 | 333 | 43.8 / 51.4 | 63.8 / 70.9 | 66.0 / 70.9 | 64.1 / 70.6 |
| 150 to 199 | 80 | 19.2 / 22.5 | 57.5 / 65.0 | 62.8 / 63.7 | 63.0 / 72.5 |
| 200 to 399 | 30 | 21.3 / 23.3 | 31.3 / 30.0 | 29.3 / 33.3 | 40.7 / 50.0 |
| 400 or more | 6 | 3.3 / 0.0 | 13.3 / 16.7 | 16.7 / 16.7 | 13.3 / 16.7 |

Reading 200 steps instead of 100 repairs fold 3 up to 200 steps (19% to
58% in the 150 to 199 row) and explains most of that fold's gain. It does
not repair fold 1, where the same row stays at 29 to 33%. Past 200 steps
both folds stay under 41% for one model, on 62 and 36 recordings. The rows
are small: 244 recordings of 100 steps or more in fold 1 are 3.2% of its
test set, so reading them as well as the rest would add about 1.1 points
there. From
`python -m scripts.chars_diagnostics lengths`, saved as
[results/diagnostics/lengths_fold1.md](../results/diagnostics/lengths_fold1.md)
and [lengths_fold3.md](../results/diagnostics/lengths_fold3.md).

Many of fold 1's long recordings sit in one run of consecutive test rows. The
test set is stored session by session with the letters in alphabet order,
and 177 recordings between rows 1044 and 1299, about three and a half
alphabets, differ from the rest:

| Median per recording | The 177 rows | Other test rows | Training rows |
|---|--:|--:|--:|
| Length, steps | 180 | 43 | 43 |
| Steps with the pen on paper | 31 | 36 | 36 |
| Step-to-step change on paper, front accelerometer | 4,951 | 1,547 | 1,490 |
| The same, rear accelerometer | 771 | 533 | 482 |
| The same, gyroscope | 347 | 211 | 191 |

The window is almost six times the letter, and the front accelerometer,
the one near the tip, changes 3.2 times more from step to step while
writing. Only 0.56% of training recordings are that rough. "On paper" is
tip force above 300 counts, a heuristic, as in `scripts/length_study.py`.

The five fold 1 teachers on those rows, with the input changed at test
time. This probes the saved models; it is not a method, and none of these
numbers is a benchmark result:

| Input | The 177 rows, one model / vote | 604 other rows, one model / vote |
|---|--:|--:|
| As recorded | 26.3% / 33.9% | 72.9% / 74.7% |
| Cropped to the writing, 10 steps each side | 35.5% / 44.6% | 72.9% / 74.7% |
| Cropped, 30 steps each side | 26.0% / 34.5% | 72.9% / 74.7% |
| Accelerometers averaged over 5 steps | 25.3% / 29.9% | 72.9% / 76.8% |
| Cropped and averaged | 38.5% / 42.9% | 72.9% / 76.8% |
| Force channel set to the training median | 6.3% / 6.2% | 46.3% / 51.7% |

Cropping recovers about 9 points and averaging none, so the rows stay
near 40% against 73% elsewhere. The 120 rows that follow them in the same
alphabet sequence score 76.0% / 80.8% as recorded. My reading is that the
hand did not change and the recording conditions did, for one stretch. The
data cannot say what changed. I stopped here: a full repair of these rows
is worth about 1 point on fold 1 and 0.2 on the 5-fold mean. On the 604
other rows the vote moves by 2 points under averaging while the single
models do not; with 604 rows that is inside the sampling error and I do
not read it as a gain.

The last row matters more than the odd rows. With the force channel
flattened, ordinary recordings drop from 73% to 46%: the model leans
heavily on tip force. A pen whose force sensor has a
different range or zero level than the OnHW pen will lose more than
anything in this section. From
`python -m scripts.chars_diagnostics block`, which needs the fold 1
teacher weights (not in git), saved as
[results/diagnostics/block_fold1.md](../results/diagnostics/block_fold1.md).

## OnHW-symbols and OnHW-equations

Published rows: Ott et al., ACM MM 2022, Table 2, right-handed writers. Each
archive's own train/val split. **Symbols:** 15 classes (digits 0-9 and `+`,
`-`, `·`, `:`, `=`), 2,326 samples from 27 writers. **Equations (split):** the
`_e` files, 39,643 per-symbol slices from 10,713 equations, same charset.

| Method | Symbols WD | Symbols WI | Equations WD | Equations WI |
|---|--:|--:|--:|--:|
| CNN+BiLSTM [60] | 96.20 | 79.51 | 95.70 | 83.88 |
| InceptionTime [25] | 91.97 | 76.92 | 94.87 | 84.35 |
| ResNet [86] | 94.50 | 77.41 | 94.68 | 83.45 |
| CNN+BiLSTM+attn (this repo) | 90.49 | 71.52 | 95.33 | **87.04** |
| CNN+BiLSTM+attn, aug x2, LS, LR sched | **95.77** | **72.83** | **96.25** | 86.12 |

| Dataset | Train samples | Published WI | Ours WI | Delta |
|---|--:|--:|--:|--:|
| OnHW-symbols | 1,575 | 79.51 | 72.83 | -6.68 |
| OnHW-chars (52-class) | 19,819 | 68.06 | 72.46 | +4.40 |
| OnHW-equations (split) | 26,942 | 83.88 | 87.04 | +3.16 |

Ahead on the two larger sets, behind on the small one: regularisation needs
data. On symbols the tuned config is -0.43 on WD and 6.7 behind on WI, adding
1.3 points on WI against 5.3 on WD. On equations, the largest set, it is 0.92
*behind* the plain config on WI (3.2 ahead of published), the only split where
that happens, like the 2xBiLSTM-100 rows on OnHW-chars. Transfer learning from
OnHW-chars (`imu2text/symbols.py`) targets the small case and is unmeasured.

The playground uses deterministic reruns of the tuned configuration (seed 0,
30 epochs, `--deterministic`, predictions saved in `results/tasks/`):
symbols WD 94.71% (473 test samples) and WI 71.03% (611). The table's 95.77
and 72.83 are the same configuration without `--deterministic`, so the
difference is run-to-run variation on a small test set, not a change. The
equations WI rerun scores 86.16% (9,235 test slices) against 86.12% without
`--deterministic`, and the equations WD rerun 96.17% (7,946) against 96.25%.
OnHW-chars WD has not been rerun this way yet.

### Numbers

A number here is a run of digits inside one equation, such as `6036` in
`50:71=6036`, and it is right only if every digit is. The `_e` slices are put
back into their equations with the archive's `all_val_indices_e.txt`
(`load_equation_groups` in `imu2text/symbols.py`). The slices are the dataset
authors' cuts, so these scores assume the symbols are already separated; a
recogniser that has to find the boundaries itself would score lower.

Tuned CNN+BiLSTM+attn, seed 0, 30 epochs, `--deterministic`, 15 classes, the
archive's own split. Counts are test samples.

| Task | Split | All symbols | Digits | Operators | Numbers | Equations |
|---|---|--:|--:|--:|--:|--:|
| OnHW-equations (split) | official WI, 7 test writers | 86.16 (9,235) | 87.35 (7,354) | 81.50 (1,881) | 76.10 (2,812) | 36.00 (939) |
| OnHW-equations (split) | official WD | 96.17 (7,946) | 96.35 (6,333) | 95.47 (1,613) | 93.21 (2,430) | 79.83 (833) |
| OnHW-symbols | official WI | 71.03 (611) | 69.51 (410) | 74.13 (201) | n/a | n/a |
| OnHW-symbols | official WD | 94.71 (473) | 95.32 (278) | 93.85 (195) | n/a | n/a |

Numbers by length:

| Digits in the number | 1 | 2 | 3 | 4 or more |
|---|--:|--:|--:|--:|
| WI: numbers | 1,081 | 638 | 399 | 694 |
| WI: accuracy % | 89.45 | 76.33 | 73.43 | 56.63 |
| WD: numbers | 942 | 526 | 356 | 606 |
| WD: accuracy % | 97.35 | 92.02 | 90.73 | 89.27 |

On WI, accuracy falls with length about as fast as independent errors at 87% per
digit would make it fall (0.87² = 76%, 0.87³ = 66%), so the long numbers are
not failing for a reason of their own. One equation in three is read
entirely right on new writers, four in five on writers the model trained
on. The ten-point gap per symbol becomes a 17-point gap per number and a
44-point gap per equation, because every extra symbol is another chance to
miss. The equations are random strings of the 15 symbols, not
arithmetic, so a check that both sides of `=` agree cannot help.

On WI the worst digit is 0 at 78.6%, and the largest digit confusions are 0 and 6
read as each other (97 and 93 of the 9,235 test slices), then 7 and 4 read
as `+` (63 and 55). The single largest error is `-` read as `·` (99). 286
digits came out as an operator. In the symbols WI split the weakest digits
are 4 and 9 at 57% each, on about 40 samples per class, too few to rank.

The equations split has 4,027 equations with slices in the WI archive (3,088
train, 939 test), fewer than the 10,713 the published summaries give for
OnHW-equations; the index files cover only those.

```bash
python -m imu2text.models --models cnn_bilstm_attn \
    --onhw-symbols data/OnHW-symbols_equations_indep --symbols-kind equations \
    --augment 2 --aug-policy extended --label-smoothing 0.1 --lr-schedule \
    --epochs 30 --seed 0 --deterministic \
    --save-predictions results/tasks/equations_indep.npz
# the same with OnHW-symbols_equations_dep and equations_dep.npz for WD

python -m scripts.score_numbers \
    --task equations_indep=results/tasks/equations_indep.npz:data/OnHW-symbols_equations_indep \
    --task equations_dep=results/tasks/equations_dep.npz:data/OnHW-symbols_equations_dep \
    --task symbols_indep=results/tasks/symbols_indep.npz \
    --task symbols_dep=results/tasks/symbols_dep.npz \
    --out results/tasks/numbers
```

Single seed on each shipped split. WI: train 98.24%, validation (a
stratified slice of the training writers) 96.16%, test 86.16%. WD: train
98.36%, validation 96.53%, test 96.17%. On WD, validation and test agree;
on WI, test is 10 points lower, which is what moving to seven unseen writers
costs.

## OnHW-words500

### 30-epoch run

25,207 samples, 53 writers, the archive's writer-disjoint split (42 train
writers, and 11 held-out writers in the archive's `val` half, scored here as
the test set). CNN+BiLSTM with a CTC head, 30 epochs, `--max-len 400`,
single seed.

| Decoding | CER | WER |
|---|--:|--:|
| Greedy | 38.08 | 73.17 |
| Lexicon-constrained beam search | **32.65** | **40.23** |

All 500 val words appear in train, so decoding can be restricted to them. That
cuts WER by 32.9 points (73.17 to 40.23), a 45% relative reduction with the same
model: greedy errors are mostly one or two edits from a real word (`ging` read
as `sing`, `wir` as `nir`). This is the first test of `LexiconDecoder` on a
trained model. On the synthetic open-vocabulary demo it made CER worse, 69.81
against 0.00, because the target is outside the vocabulary. No published
words500 figure is available here: the IJDAR 2022 paper is not among the
papers this repo has read.

### Alignment and writer-validation study (15 epochs)

`Words500_indep_02`, **published WI fold 0**, **59 character symbols** plus the
CTC blank: 25,218 raw recordings from 53 writers. Dropping three empty training
and eight empty test recordings leaves 19,915 and 5,292. The 11 test writers
are in no fitting partition. Seed 0, deterministic TensorFlow ops,
single-threaded, 15 epochs, batch 32, a CNN with one 32-unit bidirectional
LSTM. A limited CPU experiment, not the CLI default or a converged five-fold
result. Exact word accuracy counts whole-word matches.

| Pipeline | Fitting / validation recordings | CER ↓ | WER ↓ | Exact word accuracy ↑ |
|---|---:|---:|---:|---:|
| Parent `03d1c8f`, random inner validation | 16,927 / 2,988 | 59.30% | 94.46% | 5.54% |
| Corrected, same random inner validation | 16,927 / 2,988 | 55.70% | 92.23% | 7.77% |
| Corrected, writer-disjoint inner validation | 16,416 / 3,499 | 59.31% | 94.50% | 5.50% |
| Same writer-validation model, training-only lexicon | 16,416 / 3,499 | 65.35% | 77.23% | 22.77% |
| Final refit on all official training writers, greedy | 19,915 / n/a | 53.95% | 91.10% | 8.90% |
| Same final refit, training-only lexicon | 19,915 / n/a | 56.85% | 67.27% | 32.73% |
| Same final refit, exact lexicon scoring | 19,915 / n/a | **45.39%** | **59.22%** | **40.78%** |

- **Same split:** the fix cuts CER by **3.60 percentage points** (paired
  bootstrap over the 11 test writers, 95% interval 1.52–5.67). One run.
- **Writer-disjoint validation** (seven training writers held out, 35 left)
  removes that gain at this budget (interval −1.40–1.40), so this does **not**
  support a greedy-accuracy improvement claim.
- **Repeats:** parent and grouped-validation configs each ran twice at the same
  seed with identical loss histories and **zero changed test predictions**, a
  spread of 0.00 percentage points in CER. Seeds, folds and hardware were not
  varied.
- **Final refit:** a fresh model on all 42 official training writers for the
  validation-selected epoch 15, which is also the last epoch of the budget;
  validation loss was still falling (11.14 to 10.79 over the last two epochs of
  `fixed_seed0_run1.json`), so every word model here is under-trained. Greedy
  CER drops **5.35 percentage points** against the parent (95% interval
  **2.77–7.76**), mixing the pipeline changes with more data, writers and
  updates. One run, not an isolated test of masking. Training CER is 23.70% and
  training exact word accuracy 32.57%.
- **Lexicon:** more whole words, more character edits when it picks wrong or
  abstains, so lower WER is not lower CER. Empty outputs: 1,817 strict against
  243 greedy. The final lexicon has 501 training strings (the 500 words plus
  `Stabilo`), returns 1,348 empty results, and reaches 32.73% exact accuracy
  with higher CER than greedy. In the 30-epoch run the lexicon lowered CER
  instead (38.08 to 32.65); the two runs differ in epochs and training data,
  and this study did not isolate why.
- **Exact lexicon scoring:** the empty results came from the beam search, not
  the model. It keeps 8 prefixes per frame, and with 501 words sharing many
  prefixes the complete words were pruned before the end, so strict mode had
  nothing to return. `LexiconDecoder` now computes the CTC likelihood of every
  training word for each recording (`ctc_word_log_likelihoods` in
  `imu2text/words.py`) and returns the most likely one. On the same refit
  weights and the same 5,292 test words: no empty results, CER 45.39% (from
  56.85%), WER 59.22% (from 67.27%), 40.78% of words exact (from 32.73%).
  Nothing was retrained; the lexicon is still the training words, and greedy
  decoding reproduces the saved predictions exactly. Report and predictions:
  [refit_seed0_exact.json](../results/ctc/refit_seed0_exact.json), from
  `python -m scripts.redecode_ctc` with the exported refit weights.
- **Case inside words** (issue #11, `scripts/case_in_words.py`, from the saved
  predictions). With the word list, the final refit reads 33.67% of test words
  right ignoring case, and 97.2% of those are also right in case (99.46% of
  their letters); greedy decoding gets 88.0% of its 10.11%. That figure
  flatters the word list: it holds most words in one spelling, so it sets
  their case by construction. The real test is the words the test set has in
  two spellings, mostly sentence-initial capitals (`Wie` and `wie`): 368 of
  418 read words (88.0%) have the right case, and they carry all 50 remaining
  case errors. A single word recording does not say where the word sat in its
  sentence, so this is the limit for isolated words. For comparison only, on a
  different dataset and model, the 5-seed character ensemble gets the case
  right on 86.4% of the letters it reads right ignoring case (74.46 of 86.14,
  [uncertainty.md](uncertainty.md#results)). Under-trained 15-epoch model, one
  run.

Host: AMD EPYC 9354P, four logical CPUs, 7.75 GiB RAM, Python 3.10.21,
TensorFlow 2.15.1, NumPy 1.26.4; refit plus evaluation took 1,627 seconds
([environment.json](../results/ctc/environment.json)). The
[root-cause analysis](rca_ctc_lengths.md) covers the alignment defects and
limits; configs, histories and paired predictions are in
[results/ctc](../results/ctc/) with the
[protocol and archive checksums](../results/ctc/protocol.json).

Reproduce from the repo root with the archive under `data/Words500_indep_02`.
The runner sets seed 0, deterministic ops and one thread. Run jobs one at a
time; a concurrent real-data test run exceeded this machine's memory.

```bash
python -m scripts.benchmark_ctc --data data/Words500_indep_02 --implementation parent --output results/ctc/parent_seed0_run1.json
python -m scripts.benchmark_ctc --data data/Words500_indep_02 --implementation fixed --lexicon --output results/ctc/fixed_seed0_run1.json
python -m scripts.benchmark_ctc --data data/Words500_indep_02 --implementation parent --output results/ctc/parent_seed0_run2.json
python -m scripts.benchmark_ctc --data data/Words500_indep_02 --implementation fixed --output results/ctc/fixed_seed0_run2.json
python -m scripts.benchmark_ctc --data data/Words500_indep_02 --implementation fixed-random --output results/ctc/fixed_random_seed0_run1.json
python -m scripts.summarize_ctc --data data/Words500_indep_02
python -m scripts.refit_ctc --data data/Words500_indep_02 --selection results/ctc/fixed_seed0_run1.json --output results/ctc/refit_seed0.json
python -m scripts.summarize_ctc --data data/Words500_indep_02
```

`refit_ctc` exports weights and normalization statistics locally (ignored by
Git); the report records filenames, weight checksum, alphabet and duration
bounds, and checks weight reload first. The last `summarize_ctc` audits metrics
against saved predictions and reports the writer-bootstrap intervals.

## OnHW-chars_L with guessed writers (writer-dependent)

The first experiments in this repo ran on two files committed as a "bundled
subset". They are Fraunhofer's OnHW-chars_L archive (2,270 left-handed
samples, 52 classes), which the repo no longer contains; download it with
`python -m imu2text.download onhw_chars_L`.

Those runs split by writers guessed from label order (`infer_writer_ids`
starts a new writer at every A-to-z run), which finds 45. The archive's own
`list_ids.pkl` has 9 writers, each of whom wrote about five alphabets, and
with seed 0 all 5 real test writers also appear in training. **The numbers in
this section are writer-dependent.** With the real writer IDs the same data
scores 26.86% writer-independent ([coverage table](#coverage-by-dataset)).

Guessed-writer split, 2,270 samples, 52 classes, 1×BiLSTM-64, seq len 100:

| Model       | Train % | Test % |
|-------------|--------:|----------:|
| **cnn_bilstm** | 96.1 | **64.8** |
| bilstm      | 88.7 | 56.2 |
| cnn         | 90.8 | 48.7 |
| lstm        | 75.7 | 43.8 |
| majority baseline | n/a | 2.2 |

| Configuration | Test % |
|---|---:|
| CNN+BiLSTM, 1×64, no augmentation | 64.8 |
| + augmentation ×3 | 69.4 |
| **+ augmentation ×4, 2×BiLSTM-100** | **71.6** |

The model ordering (CNN+BiLSTM > BiLSTM > CNN > LSTM) matches the
literature. Because the split shares writers, none of these numbers is
comparable to a published writer-independent figure.

### Training options

Every configuration overfits, with train 20-30 points above held-out accuracy
on all three datasets. Extended augmentation, the normalization modes, label
smoothing and the LR schedule are **off by default and unmeasured on this
subset**.

- `--augment N`: `N` transformed copies per training sample, never applied to
  val/test (`augment_training`). The default `legacy` policy (jitter,
  per-channel scale, magnitude warp, time warp) produced the 71.6% on the
  guessed-writer split.
  `--aug-policy extended` adds three transforms from `imu2text/augment.py`:
  `random_rotation` (small 3D rotation per Acc/Gyro/Mag triad, as a grip change
  does), `channel_dropout` (zeroes one channel, never Force), and `random_crop`
  (a sub-window, since recording edges carry little signal). Only the two
  policies have been compared.
- `--rnn-units 100 --rnn-layers 2`: the OnHW papers' BiLSTM.
- `--norm`: `global` (default, one scaler on train timesteps) and `per_sample`
  are leak-free. `per_writer` scales each writer by their own timesteps, test
  writers included; it is **transductive** (needs several samples from a test
  writer first) and must be reported as such, not as standard WI.
- `--label-smoothing 0.1`: mixes the one-hot target with a uniform
  distribution. Not measured on its own; it is part of the 72.5% configuration.
- `--lr-schedule`: halves the LR on validation plateau (factor 0.5, patience 3,
  min LR 1e-5).

### OnHW-chars_L: augmentation and normalization

The same data as the previous section, split by the archive's real writer
IDs: 2,270 left-handed samples, 9 writers, 52 classes. CNN+BiLSTM 1x64, 30 epochs, WI split, three seeds, `--deterministic`.

| Seed | `--aug-policy` off | `legacy` ×4 | `extended` ×4 | `global` norm | `per_sample` | `per_writer` |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 21.6 | 28.4 | **28.9** | 21.6 | 20.0 | 28.6 |
| 1 | 15.4 | 18.2 | **24.3** | 15.4 | 16.5 | 3.7 |
| 2 | 17.9 | 18.5 | **22.9** | 17.9 | 23.3 | 23.1 |
| mean | 18.3 | 21.7 | **25.3** | 18.3 | 19.9 | 18.5 |

With 9 writers the seed decides the test writers and swings the result by six
points, so compare within a row. `legacy` beats no augmentation on every seed
(+6.7, +2.7, +0.6) and `extended` beats `legacy` on every seed (+0.5, +6.2,
+4.3). Three seeds justify offering `extended`, not making it the default.
Neither normalization alternative helps consistently; `per_writer` collapses to
3.7% on seed 1, barely above the 1.9% majority baseline, because a thin test
writer gives its scaler too little data. `global` stays the default.

```bash
python -m imu2text.download onhw_chars_L --out ./data
python -m imu2text.models --models cnn_bilstm --split writer \
    --imu-file data/OnHW-chars_L/all_x_dat_imu.pkl \
    --gt-file data/OnHW-chars_L/all_gt.pkl \
    --writers-file data/OnHW-chars_L/list_ids.pkl \
    --augment 4 --aug-policy extended --epochs 30 --seed 0 --deterministic
```

## Architectures

![Model architectures](../results/architecture.png)

Drawn by introspecting the Keras models in `imu2text/models.py`. The attention
variant keeps every BiLSTM timestep instead of the final state, for 13k extra
parameters (145,000 to 157,928).

![Transfer learning](../results/transfer_learning.png)

`imu2text.symbols.build_transfer_model` clones and freezes that trunk and adds
a head, so 1,515 of 141,263 parameters train during warmup; `unfreeze_trunk()`
then releases the rest at a lower learning rate. Frozen labels come from each
layer's `trainable` flag. Layout after Figure 6 of Ott et al., ACM MM 2022; the
drawing code is our own.

```bash
python scripts/plot_architecture.py            # both figures
```

## Reproducibility

`--seed` fixes the split and augmentation RNG, but `tf.random.set_seed` does not
reach the Keras initialisers, so two same-seed runs landed roughly five points
apart on OnHW-chars_L. Seeding now uses `keras.utils.set_random_seed`, and
`--deterministic` also pins op determinism and single-threaded execution for
bit-reproducible runs. Use it for any before/after comparison; treat gaps under
a few points between non-deterministic runs as noise.

## Hardware and cost

CPU only; TensorFlow sees no GPU. A CUDA box is several times faster with the
same accuracies.

| | |
|---|---|
| CPU | AMD EPYC 9354P, 4 vCPU allocated (1 thread/core, no SMT) |
| RAM | 7.75 GiB total, ~4.5 GiB available during runs |
| GPU | none (`tf.config.list_physical_devices('GPU')` is empty) |
| OS | Ubuntu 24.04.3 LTS, kernel 6.8.0 |
| Python | 3.10.21 (CI pins 3.10; TensorFlow 2.15.1 has no 3.12 wheels) |
| Key pins | tensorflow 2.15.1, numpy 1.26.4, scikit-learn 1.5.2 |

Official OnHW-chars split (19,819 train / 7,956 test, `maxlen` 100, batch 64):

| Configuration | Epochs | Time |
|---|--:|--:|
| 1×BiLSTM-64 | 30 | 305 s |
| 1×BiLSTM-64, attention pooling | 30 | 322 s |
| 2×BiLSTM-100 | 30 | 598 s |
| attention pooling + augmentation ×2 + label smoothing + LR schedule | 30 | 913 s |
| the same with `--deterministic` | 30 | 1181 s |

`--deterministic` costs roughly 30-50% more; `--augment 2` makes the training
set 3× and the time with it. A non-augmented run used about 1.3 GB resident;
the padded input is 31,272 × 100 × 13 float32 ≈ 163 MB, so `--augment 2` adds
roughly 0.3 GB. Everything fitted in 7.75 GiB; augmented peak usage was not
measured. The `.npy` archive is 896 MB compressed, about 3.0 GB extracted
(budget ~4 GB). `.gitignore` excludes `data/OnHW-*/`, `data/onhw-*/` and
`*.zip`.

## Accuracy projection

`scripts/make_learning_curve.py` measures WI accuracy against enrolled writers;
`scripts/onhw_projection.m` fits `acc(W) = L / (1 + exp(-a (W - w0)))`.

```bash
python scripts/make_learning_curve.py     # -> results/learning_curve.csv
matlab -batch scripts/onhw_projection     # or: octave scripts/onhw_projection.m  -> results/onhw_projection.png
```

The curve in `results/learning_curve.csv` was measured on the guessed-writer
split of OnHW-chars_L, so it is writer-dependent, and so is the projection
below. Re-measuring it needs real writer IDs: OnHW-chars_L has only 9 writers,
too few for a curve, and the right-handed archive ships none. Read this
section as a method, not a result.

On the un-augmented guessed-writer curve the ceiling is **L ≈ 76%**, projecting
**~76%** at full-dataset scale (~71 training writers), between the 52-class
baseline (~64%) and the published uppercase WI figure (85.60, Table 3). Augmentation
lifts every point (the 27-writer point rises 64.8 → 71.6%), so the augmented
ceiling is higher (~80%). That is the expected range for the regular-paper IMU
ballpoint pen as enrollment grows.
