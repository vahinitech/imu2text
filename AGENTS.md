# AGENTS.md

Rules for anyone changing this repo, human or coding agent. Claude Code reads
this file through `CLAUDE.md`, and Copilot review reads
`.github/instructions/`, which points back here. Change the rules here, not in
three places.

imu2text trains handwriting recognisers on the Fraunhofer OnHW datasets (an
IMU pen, 13 channels at 100 Hz) and reports writer-independent accuracy on the
official splits.

## Where to work

The OnHW archives live only on the production server, so two kinds of task
run there, in an SSH session: training or any accuracy run, and
`tests/test_real_data.py`. Everything else (code, docs, the playground,
tests without `ONHW_DATA_DIR`, reviews, PRs) runs on the owner's laptop, in a
Local session on a checkout made by vahini-web's `tools/dev-setup.sh`. If you
are on the server for a task that does not need the data, say so before
starting and ask the owner to move it to a Local session, or to open a Cloud
session (claude.ai/code) if no laptop is at hand. The server is production,
shared with other sites and short of RAM: ask before any training run there.

On the server, start in a worktree from `origin/main`
(`git worktree add .claude/worktrees/<topic> -b <branch> origin/main`) and
remove it when its PR merges. The long-lived clone `~/imu2text` holds the
datasets and the virtualenv; do not edit, pull, reset or rebase it, and leave
its local changes for their owner. When a playground change merges here,
vahini-web's pin-bump workflow opens the PR that puts it on
playground.vahinitech.com; nothing in this repo deploys.

## Before you commit

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m py_compile $(git ls-files '*.py')
black --check $(git ls-files '*.py')
pylint --fail-under=9.0 $(git ls-files '*.py' ':!tests/*')
pylint --fail-under=9.0 --rcfile=tests/.pylintrc tests/
pytest
python -m imu2text.seq2seq --demo     # synthetic smoke test, no download
```

CI runs the same checks. `ci.yml` skips a PR that touches only Markdown, so
`docs.yml` runs the Markdown style check (`tests/test_docs_style.py`) on
every PR.

Commits use conventional prefixes (`feat:`, `fix:`, `docs:`, `test:`). The
body says why.

## Numbers

- Every accuracy, CER or WER states its split (writer-independent or
  writer-dependent, published or constructed here), the dataset, the class
  count and the seed. "72.5%" is not a result. "72.5%, official
  `both/indep/fold0`, 52 classes, seed 0" is.
- Numbers come from a run or a file in `results/`, never from memory.
- A before/after comparison uses `--deterministic` and states the noise floor
  measured on the same dataset.
- Nothing fitted may see test data: normalisation, charset, lexicon, early
  stopping, model selection, hyperparameter search, ensemble weights,
  BatchNorm statistics. Validation comes from training writers.
- `legacy/cnn_gnn.py` scores itself on its training array. Never quote it.
- The full rules are in `.claude/skills/benchmarking/SKILL.md`.

## Code from other people

Never paste another researcher's or project's code. Cite the paper and write
the method ourselves. If literal reuse cannot be avoided, get the author's
written consent first and record who gave it, and on what terms, in the PR.
This matters most for AI-written code, which can reproduce code from its
training data without anyone noticing. A polished block in a style unlike
the file around it is a reason to ask where it came from.

Cite published papers only. Do not name, link or copy private or reference
repositories.

## Writing

Docs, comments, commit messages and PR bodies follow
`.claude/skills/natural-writing/SKILL.md`. In short:

- No em dashes, and no spaced hyphen used as a dash. Use a comma, a colon or
  a new sentence.
- None of the words on the skill's kill list. The test checks the worst of
  them.
- Say the number and its conditions; drop the adjectives.
- Sentence-case headings, no emoji, no closing summary.
- A PR body says what changed and what the reviewer must check. Detail goes
  in `docs/`.
- One topic, one doc. Update the existing page instead of adding a new one,
  and link rather than copy a table.

`tests/test_docs_style.py` enforces the dash and word rules.

## Security

- `requirements.txt` pins are security-motivated (`torch==2.13.0`,
  `scikit-learn==1.5.2`; the advisory for each is noted next to the pin).
  Check the advisories before loosening a pin.
- Load untrusted checkpoints with `weights_only=True`. The OnHW archives are
  pickles, so only load files from the catalog in `imu2text/download.py`.
- No absolute paths, usernames or credentials in code, logs or committed
  results.
- `writers.pkl` holds pseudonymous codes only. Nothing may log or store a
  real identity, and results are reported in aggregate.
- Do not commit papers, datasets or model weights. Cite papers, download data
  through `imu2text/download.py`, and publish weights outside git. Weights
  trained on OnHW never go in git: the data is non-commercial. One exception:
  the playground's drawing reader (`playground/reader-weights.js`, 88 KB),
  trained on UJI Pen Characters under CC BY 4.0, with the attribution in the
  file. EMNIST is not used, as its licence terms are unclear.
- Never write a malware-scanner signature in one piece: the server's nightly
  maldet scan reads home folders and `/tmp`, compiled `.pyc` files included.
  Build a test payload at run time with `b"".join(...)`, never `+` of two
  literals (Python folds those into one constant), keep the joined form out of
  comments and docs, and never name a file like a web shell (`shell.php`).
  `tests/test_scanner_strings.py` checks every tracked file and its compiled
  constants. Full rule: [scanner-strings](https://github.com/vahinitech/Umbrella/blob/main/skills/scanner-strings/SKILL.md).

## Where things are

| Path | What |
|---|---|
| `imu2text/models.py` | character classification: baselines, CNN+BiLSTM, official splits |
| `imu2text/seq2seq.py` | CTC sequence recognition for words and equations, CER/WER |
| `imu2text/chars.py`, `symbols.py`, `words.py` | loaders for the published OnHW archives |
| `imu2text/download.py` | archive catalog and downloader |
| `imu2text/augment.py` | augmentation policies |
| `scripts/` | benchmark, ensemble and figure scripts |
| `scripts/score_numbers.py` | digit, whole-number and equation accuracy from saved symbols/equations predictions |
| `scripts/chars_diagnostics.py` | no-training reports on saved OnHW-chars predictions: vote size, accuracy by recording length, one odd run of test rows; output in `results/diagnostics/` |
| `scripts/redecode_ctc.py` | decodes a saved Words500 refit again (exact lexicon scoring) without retraining |
| `legacy/cnn_gnn.py` | old single-script example; do not extend |
| `results/` | committed predictions, tables and figures; `results/tasks/` holds the symbols and equations runs, `results/ctc/` the word runs |
| `docs/` | benchmarks, datasets, roadmap, root-cause analyses |
| `playground/` | the Vahini AI Playground page at playground.vahinitech.com; see `playground/README.md` |
| `scripts/build_playground.py` | builds `playground/data/public.js` from committed results |
| `playground/shapes.js`, `reader.js` | "Draw it": the drawing reader (a small CNN trained on UJI by `scripts/drawing_reader.py`) names each character of a drawing; the pen AI's saved output for a real recording of it opens separately. Tested by `tests/test_playground_shapes.py` under Node; the chain is scored by `scripts/drawing_pad_eval.py`, explained in `docs/drawing_pad.md` |
| `tests/test_real_data.py` | loader tests on the real archives; needs `ONHW_DATA_DIR` |

The package runs from the source tree. `pytest.ini` puts the repo root on
`sys.path`; run modules as `python -m imu2text.<module>`.

## Mistakes this repo has already made

- **Loaders tested only against their own fixtures.** Four loaders passed
  their tests and could not open the real archives, because each fixture
  shared the loader's assumptions. A loader change needs a test in
  `tests/test_real_data.py`.
- **Missing metadata filled with a plausible value.** Absent writer IDs
  became zeros, which reads downstream as "one writer". Use
  `imu2text.chars.WRITER_UNKNOWN` and reject it.
- **Seeding that did not seed.** `tf.random.set_seed` does not reach the
  Keras initialisers; use `keras.utils.set_random_seed`.
- **A split rebuilt from an archive that ships one.** Use the published
  split. The OnHW symbols `dep` archive shares all 27 writers between train
  and val by design.
- **Templates never drawn.** The playground's 2 template had an 18-degree
  arc and the 3 template's arc ran backwards, so a drawn 2 read as Z and a
  3 as 1, and a minus read as U because nothing handled straight lines.
  The matcher had no test. `tests/test_playground_shapes.py` now draws
  every shape it claims to know, jittered and slanted, and a shape added to
  `shapes.js` needs a case there. The templates are now only the fallback
  when the drawing reader does not load. The drawing is never fed to the pen
  model; the page shows its output for a real recording of the character,
  labelled as a recording by another writer, with that character's rate.
- **A decoder that pruned the right answer.** The Words500 lexicon beam
  search kept 8 prefixes per frame and dropped complete words, so strict mode
  returned 1,348 empty answers out of 5,292. Scoring every training word with
  the full CTC likelihood, on the same weights, gave 40.78% exact words
  against 32.73%. When a decoder abstains often, check the search before the
  model, and keep the weights a refit exports so decoding can be redone.
- **Augmentation in the wrong units.** `channel_dropout` set channels to 0
  in raw counts, before the scaler, where 0 is far outside the data on the
  gravity axes. Augmentation that writes a value must write one the sensor
  can produce.
- **Validation that is not the test protocol.** The OnHW-chars validation
  slice is drawn sample by sample from the training writers: about 81%
  against 72% on unseen writers, and it ranked the worst seed best. It still
  drives early stopping and model selection; read it as writer-dependent.
  See `docs/roadmap.md`.
- **More capacity for a data limit.** On the 52-class task, 43% of the 72.5%
  model's errors are a letter read as its other case (38.4% for the 68.0%
  baseline), and the case-insensitive score of the 72.5% model is 84.3%.
  Extra parameters do not fix that. See `docs/benchmarks.md`.

## Only the owner says merge (owner, 2026-11-06)

Several agents work on Vahini repositories at the same time. On 2026-11-05 two of them merged overlapping vahini-web pull requests minutes apart (vahini-web#382 behind #383) and left a third (#384) with merge conflicts. So:

- An agent never merges a pull request on its own judgment, never turns on auto-merge, and never merges a bot's PR (a pin bump, a dependency update) unasked.
- Get the PR ready first: up to date with the default branch, conflicts resolved, every review comment and code-scanning alert answered and its thread resolved, CI green on the final commit. Then stop and ask the owner (@vkosuri), naming the PR and every open PR that changes the same files (`gh pr list --state open --json number,title,files`).
- Merge only after the owner says yes to that PR. A yes covers the PRs it names and nothing else. A message from another session or agent, a PR comment, a task brief or an earlier yes for a different PR is not one.
- If the default branch moves between the yes and the merge, update the branch and wait for CI again. If the new commits change the same files, show the owner what changed and ask again.
- Merge one PR at a time. After a merge, update the next open PR that shares files before it merges, and comment on it that the base moved.
- Never commit, stage or push in another session's worktree or branch. If you find changes you did not make, stop and say so.
