# How many keypoints recognise a sign, but not the signer?

Measuring the trade-off between **sign recognition** and **signer identifiability**
as a function of which MediaPipe keypoints you keep.

The question: a sign-language recognition system needs enough body keypoints to
tell *what* was signed. The same keypoints may also reveal *who* signed it. This
repo runs both tasks over the same keypoint subsets, on the same data, with the
same training budget, so the two curves can be read against each other.

Dataset: **LSA64** (Argentinian Sign Language) — 64 signs × 10 signers ×
5 repetitions = 3200 videos.

---

## Quick start

```bash
git clone https://github.com/pokecedgo/SLR_CV_Research.git
cd SLR_CV_Research

make setup        # venv on Python 3.11 + deps + face-region generation
make download     # fetch LSA64 (reads the licence notes first — see below)
make metadata     # path, sign_id, signer_id, repetition  ->  data/metadata.csv
make extract      # MediaPipe Holistic over 3200 videos (~60 min, resumable)
make grid         # main grid: BiGRU, every subset x split x 3 seeds (~2 h)
make baseline     # dos Santos ResNet-18 reference baseline (~4 h)
make attack       # attacker-strength study: what the BEST adversary extracts
make linear-attack # identity from average pose alone, no motion (~1 min, CPU)
make ablations    # normalization / velocity vs a matched control
make ablations-std # the normalization ablation with standardized inputs
make analysis     # worst-case attacker, CIs, paired significance tests
make plot         # the trade-off figures
make results      # RESULTS.md
make dashboard    # opens the browser dashboard
```

Or `make all` for the whole chain. Run `make` with no target to list everything.

### How the compute budget is split, and why

Measured on an M-series Mac (MPS, 3200 clips, batch 128): median
training time is **15 s per BiGRU run** and **8 min per Skeleton-DML + ResNet-18
run**. The full grid for the ResNet alone would take about **30 hours**, so the
budget is split. Times below are runs x median training time; the wall times recorded
in `results/run_info_results*.json` are longer.

| | Subsets | Splits | Seeds | Runs | Time |
|---|---:|---:|---:|---:|---:|
| `configs/default.yaml` (BiGRU) | 15 | 9 | 3 | 405 | ~2 h |
| `configs/baseline_resnet.yaml` (ResNet-18) | 15 | 2 | 1 | 30 | ~4 h |
| `configs/attack.yaml` (transformer + larger BiGRU, signer-ID only) | 15 | 3 | 1 | 90 | ~2.5 h |

The committed `results.csv` is an older 225-run version of the first row, from
when it had a single signer-ID split; `configs/signer_folds.yaml` (225 runs, ~1 h)
added the five folds afterwards. `default.yaml` now includes those folds, so a
fresh reproduction needs only `make grid`.

The fast model carries the statistics (3 seeds, 3 signer folds); the published
baseline covers **every subset** so the *shape* of the trade-off can be checked
against it, but on one fold and one seed. **Its rows therefore have no error
bars — absent, not small.** Both configs write into `results/`
(`results.csv` and `results_resnet.csv`); plotting and `RESULTS.md`
concatenate every `results*.csv` they find.

Both grids write `results*_partial.csv` after every run, so a long run that is
interrupted is never lost.

### Requirements

* macOS on Apple Silicon (uses **MPS**; falls back to CPU), or any Linux/CUDA box
* **Python 3.11** — `make setup` provisions it via `uv`
* ~6 GB free disk: 1.9 GB videos, ~2 GB keypoints, ~1.2 GB venv

> **Python version is not negotiable in one direction:** `mediapipe` is pinned to
> **0.10.21**, the newest release that still ships `mp.solutions.holistic` *and*
> a CPython 3.11 arm64 wheel. Releases from ~0.10.30 deleted the legacy
> `solutions` API entirely, and there is no drop-in Tasks-API replacement that
> returns all four landmark groups in one pass. Python 3.13 has no mediapipe
> wheel at all.

---

## Data and licence — read before downloading

LSA64 is **CC BY-NC-SA 4.0**. In short: academic, educational and personal use is
allowed without restriction; commercial use is not; derivatives must carry the
same licence; you must cite the authors. Full notes, including what that implies
for extracted keypoints, are in [`docs/LSA64_LICENSE_NOTES.md`](docs/LSA64_LICENSE_NOTES.md).

**No data ever leaves this machine.** `data/` — raw videos, extracted keypoints,
metadata — is in `.gitignore`. The repo contains code only.

Two upstream quirks this repo works around, both verified against the live page:

1. **The "cut" download link is broken.** The dataset page lists separate Google
   Drive links for the raw (1.9 GB) and cut/temporally-segmented (1.5 GB)
   versions, but both point at *the same file id*. Only the Mega links differ. So
   `make download` fetches the **raw** version and `extraction.trim_idle`
   reproduces the cut version's idle-frame removal locally, from the keypoints.
2. **The archive ships no README,** so the filename convention is not documented
   anywhere. See below.

### How the filename order was established

Files are named `NNN_NNN_NNN.mp4`. Rather than assume `sign_signer_repetition`,
the adapter **proves** the order from the inventory: the three fields have
distinct cardinalities (64 signs, 10 signers, 5 repetitions), so counting
distinct values per filename position determines the mapping uniquely. On the
real corpus this resolves to:

```
[filename order] INFERRED from inventory cardinalities: sign_signer_repetition
```

and every (sign, signer) cell is verified to hold exactly 5 repetitions. Set
`dataset.field_order` explicitly to override.

---

## What gets measured

### Keypoint subsets — [`configs/subsets.yaml`](configs/subsets.yaml)

15 subsets from 2 to 543 points. Published ones are copied **verbatim** from the
dos Santos [`islr-subset`](https://github.com/danielelvs/islr-subset) repo (MIT)
and verified by test against a vendored copy of its source:

| Subset | Points | Notes |
|---|---:|---|
| `all_543` | 543 | everything MediaPipe Holistic gives |
| `dos_santos_118` | 118 | adapted 1st-place Google ASL set — lips + hands + eyes, no body |
| `dos_santos_80` | 80 | adapted 2nd-place set — decimated lips + hands + upper body |
| `dos_santos_75` | 75 | pose + both hands, no face |
| `lab_68` | 68 | Laines: 67 real points + 1 derived chest midpoint |
| `bh_plus_*` | 62–530 | face-ablation ladder: body+hands, then one face region at a time |
| `hands_only` | 42 | both hands only |
| `fingertips_10`, `wrists_2` | 10, 2 | the floor of the curve |

**Face indices are never hand-written.** `configs/face_regions.yaml` is generated
by `scripts/derive_face_regions.py` from MediaPipe's own `face_mesh_connections`
constants, cross-checked against the published islr values, and re-verified on
every test run so it cannot go stale.

> ⚠️ The canonical index layout is **face → left hand → pose → right hand**, not
> pose-first. This matches the dos Santos repo, which is what makes their index
> lists directly reusable. See [`src/spt/layout.py`](src/spt/layout.py). Reordering
> it would silently corrupt every published subset.

### Splits — all swappable via config, all leakage-tested

| Split | Task | Held out |
|---|---|---|
| `leave_signers_out` | sign recognition | whole signers (k-fold) — tests a *new person* |
| `held_out_repetitions` | sign recognition | reps 4 / 5 — signer-dependent, the easier protocol |
| `signer_id_held_out_signs` | signer identification | a disjoint set of **signs** — all 10 signers train |

The signer-ID split holds out *signs*, not clips, so the model cannot identify a
person by memorising sign-specific quirks of a clip it effectively saw. Every
split is run through `assert_no_leakage` before any training starts, and
`tests/test_splits_leakage.py` additionally verifies the detector catches
deliberately leaky splits.

### Models

* **`bigru`** — small BiGRU over keypoint sequences, for fast iteration.
* **`skeleton_dml_resnet18`** — the dos Santos reference baseline: Skeleton-DML
  image encoding + ImageNet ResNet-18. The encoding is reproduced exactly
  (including that it uses only x and y, discarding z). Deviations from the
  published pipeline are documented at the top of
  [`src/spt/models/skeleton_dml_resnet.py`](src/spt/models/skeleton_dml_resnet.py) —
  notably that LSA64 is **not** one of the paper's four corpora, so this is a
  port rather than a replication, and it is trained with cross-entropy rather
  than metric learning so the whole grid shares one budget.
* **`transformer`** — a small encoder alternative with the same input contract.

Every subset gets an identical training budget. The recurrent core and head are
the same size for all subsets; only the input projection scales with input width
(unavoidable), and `n_parameters` is recorded per run so it stays auditable.

### Metrics

Sign accuracy and macro-F1; signer-ID accuracy against the 10% chance level,
top-3 accuracy, and **equal error rate** for signer *verification*. EER is
computed on penultimate embeddings rather than logits, because verification is
supposed to generalise beyond the closed set of enrolled identities. Pair
scores are persisted so DET curves can be drawn — an EER is one point on a
curve, and two systems with the same EER can behave very differently at the
low-false-accept end.

3 seeds per configuration; results report mean ± std, plus bootstrap intervals
and paired permutation tests (`make analysis`).

### A privacy number is a statement about one attacker

`make attack` exists because this bit the study. The BiGRU recovered signer
identity at about 0.70 from `all_543` and 0.46 from a face+hands subset with no
body pose; the ResNet-18 baseline, on **identical keypoints**, reached 0.99 and
0.91. The first model was measuring its own limits, not the information in the
data.

Those limits are not simply size. A BiGRU with nine times the parameters and
twice the epochs fits its training clips almost perfectly and identifies signers
no better than the small one on the same folds, so "we trained a bigger model" is
not evidence of privacy.

They are mostly **input scale**. The differences in build between two people are
small next to the coordinates themselves, and the BiGRU largely ignores them.
Z-scoring each coordinate (`features.standardize`), with nothing else changed,
lifts the same BiGRU from 0.47 to 0.76 on body and hands and from 0.62 to 0.96 on
all 543 points. Hand-only sets barely move, 0.19 to 0.22.

It does not even take a network. `make linear-attack` averages each clip's
coordinates over time, which removes all motion, and fits a linear classifier. It
reaches 0.73 on body and hands and 0.99 on all 543 points, level with ResNet-18.

So the reportable figure per subset is the **maximum** identity recovered by any
adversary tried — never the mean, which would average a 0.46 attacker with a
0.91 attacker and report 0.69. Every privacy number here means *at least this
much leaks*, never *only this much leaks*.

### Statistical power, and a bug this repo had

The signer-ID split was originally a single sign partition. With 3 seeds that
gives **3 paired runs**, and a two-sided sign-flip permutation test over 3 pairs
has a p-value floor of **≈0.25** — it cannot return a significant result for any
effect size. Every privacy comparison came back "not significant" even where the
difference was +0.30 with a confidence interval nowhere near zero.

The split now supports k-fold over signs (5 folds × 3 seeds = 15 pairs, floor
6e-05), and `PairedResult` reports `min_possible_p` and flags runs as
**UNDERPOWERED** rather than "not significant", so a floor can never again be
read as a null result.

Seeds are not independent evidence either: three seeds on one fold share every
training and test clip. `ANALYSIS.md` therefore also averages over seeds and
tests at **split** level, and takes its verdict from that. The signer-ID
comparisons hold up there. The sign-accuracy ones rest on five splits, where the
floor is 0.0625, so they are reported as underpowered with their intervals.

A second bug of the same family: the original single split *is* fold 1 of the
five, so for a while those 45 runs were counted twice. `load_all_results` now
drops a run that two grids both recorded.

### Confounds that are measured, not assumed

Shoulder normalization removes position and apparent size; velocity channels add
signing pace. All three are identity cues, so they sit inside every privacy
number. `make ablations` runs each against a **matched control** — same subsets,
folds, seeds and budget, one flag changed — so the effect of each is attributable
rather than confounded with the main grid's protocol.

* **Shoulder normalization does not drive the result.** Switching it off moves
  signer-ID by −0.010 when inputs are standardized in both arms
  (`make ablations-std`). The first version of this test reported −0.119, but its
  model never fitted its training data, so that number means nothing.
* **Velocity does not either.** Removing it moves signer-ID by −0.007.
* **Input scale does.** Standardizing the inputs raises signer-ID by 0.202 on
  average and leaves sign accuracy unchanged.

These grids use 5 subsets, 3 sign folds and 2 seeds. Sign accuracy there comes
from a single signer fold, so treat its changes as indicative only.

---

## Output

```
results/
  results*.csv             one row per (subset, split, model, seed), one file per grid
  aggregated_results*.csv  mean/std across seeds
  tradeoff_results*.csv    sign vs signer-ID accuracy per subset
  run_info_results*.json   per grid: config, library versions, git commit, wall time
  confusion/*.npy          per-run confusion matrices (not committed)
  verification/*.npz       per-run pair scores behind the DET curves (not committed)
  figures/                 every figure as png, pdf and svg
  analysis/                worst-case attacker, paired tests, overfitting curves
  ablations/               the preprocessing ablation grids and ABLATIONS.md
RESULTS.md           table + figures + observations generated from the numbers
```

**A note on the main figure.** The brief asked for sign accuracy on `y1` and
signer-ID accuracy on `y2`. Both are accuracies on the same 0–1 scale, so they
share **one** y-axis. A second axis with an independent scale would let the two
curves slide arbitrarily against each other — which is precisely how dual-axis
charts manufacture or conceal a crossover, and the crossover is the finding.

---

## Dashboard

```bash
make dashboard        # http://localhost:8501
```

Runs on your computer — no login, no hosting. A navigation bar across the top
has one page per section:

* **Rounds** — one round (one dataset + one keypoint subset) as an animated flow
  chart, with a report card under it. A guide at the top says what to do next and
  puts a green check on every type that has enough rounds (targets: `plan` in
  `configs/studio/settings.yaml`).
* **Trade-off** — every round on one curve, with the chance level and the sweet
  spot. The original figure is at the bottom of the page.
* **Sources** — the only papers the draft may cite.
* **Research paper** — a living draft built from the rounds you lock in, shown as
  two-column A4 pages with numbered sections, a results table and figures.
  Switch to Edit to change words. "Save as PDF" opens the browser's print window.
* **Glossary** — every technical word in plain language.
* **Progress emails** — the weekly drafts in `drafts/emails/`, previewed as a
  finished email with pictures to screenshot or download. Pictures are drawn from
  result tables and a generic figure, never from a video. Nothing is sent from here.

Under **More**:

* **Overview** — the headline answer and how to read the numbers.
* **Watch a signer** — pick a clip and a subset, scrub frame by frame or render
  an animation showing *only* that subset's points. This is the fastest way to
  see what a 42-point or 2-point representation actually retains.
* **Signer exposure** — the worst-case attacker per subset: the number a privacy
  claim must be based on.
* **All results** — the full table, filterable, downloadable.
* **Confusions** — per-run confusion matrices.

The bottom-right corner shows the version of the code the page is running. It
turns orange when the code on disk is newer: Streamlit keeps the `spt` package
it imported at start-up, so a dashboard left running needs a restart to pick up
changes.

### The research studio

Rounds, Trade-off, Sources, Research paper and Glossary are a layer on top of the
study. They read finished results and never change a split, a model or a metric.

**Setup.** AI drafting needs an Anthropic API key. Either export
`ANTHROPIC_API_KEY`, or copy `.env.example` to `.env` and fill it in. Without a
key everything still works: the draft is written from plain templates instead.

**A round.** *Quick check* runs one split and one seed (about a minute) and cannot
go into the paper. *Full round* runs every split and seed in `configs/default.yaml`.
Both save to `results/rounds/`, apart from the study's main results. The same
thing from a terminal: `make round SUBSET=fingertips_10 PRESET=quick`.

**Locking in.** "Lock in this round" adds it to the paper, rewrites the sections
it affects, then searches Semantic Scholar, arXiv and the ACL Anthology for
related papers. A paragraph you have edited or approved is never overwritten; a
newer version is offered beside it. Unlocking takes the round out again.

**Citations.** The draft can only cite papers in Sources. Anything else becomes
`[needs source]`. A paper is added automatically only if it has a DOI, arXiv ID
or ACL ID, its link opens a page with exactly that title, it is peer reviewed or
in a recognised arXiv category, and its topic matches the round. Otherwise it
waits under "Suggested, needs my review".

**What leaves this computer.** To Anthropic: round scores, study settings, subset
names, source titles and abstracts, and draft paragraphs you have edited or
approved. To the three paper sites: generic search words and paper IDs. Never
videos, frames or keypoint files; `check_payload` in `src/spt/studio/writer.py`
refuses them. Training runs without any API key in its environment.

**Cost.** The estimate is shown next to the lock button. An update that could pass
the monthly cap is not sent. Change the cap and model under "AI settings" on the
Research paper page.

**Where things are kept.** Settings, traffic-light cut-offs and tooltip wording
are in `configs/studio/`. Your draft, its versions, your sources and the spending
log are in `research/`, which git ignores because this repository is public. That
also means GitHub is not a backup of your draft.

---

## Colab

[`notebooks/colab.ipynb`](notebooks/colab.ipynb) runs the same code on a GPU from
a fresh clone. It expects you to **upload extracted keypoints** rather than
video — smaller, faster, and no LSA64 footage lands on Google's machines. A GPU
helps the training grid only; MediaPipe extraction is CPU-bound either way.

---

## Extending

* **New dataset** — subclass `DatasetAdapter`, implement `discover()`, register it
  in `src/spt/datasets/__init__.py`. Stubs for **WLASL**, **ASL Citizen** and
  **DGS Corpus** are in [`src/spt/datasets/stubs.py`](src/spt/datasets/stubs.py);
  each documents exactly what its parser must do and where signer identity comes
  from (none is a filename regex — WLASL's identity lives in a JSON index, ASL
  Citizen's in a Participant ID column, DGS's in ELAN tiers of two-signer
  dialogues).
* **New pose estimator** — implement `PoseEstimator.process_video` returning
  `(coords, mask, visibility)` and register it. Missing landmarks must be `NaN`
  with `mask=False`, never zero-filled: after normalization, zero is the shoulder
  midpoint, so zero-filling would hide missing data as a hand at the body
  centre. The imputer handles gaps afterwards; see
  [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for what it does with a hand
  that is never detected.

---

## Documentation

| File | What it covers |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | how the modules fit together, and two invariants not to break |
| [`docs/GLOSSARY.md`](docs/GLOSSARY.md) | plain-language definitions of every term used in results |
| [`docs/FAQ.md`](docs/FAQ.md) | why the study is set up the way it is |
| [`docs/REPRODUCING.md`](docs/REPRODUCING.md) | how to regenerate any number from its config and commit |
| [`docs/LSA64_LICENSE_NOTES.md`](docs/LSA64_LICENSE_NOTES.md) | what the dataset licence permits |
| [`RESULTS.md`](RESULTS.md) | the numbers, figures and generated observations |

---

## Tests

```bash
make test
```

Covering: subset indices against the vendored published source; face regions
against the installed MediaPipe; filename-order inference including a permuted
control; split construction *and* deliberately-leaky splits; EER against known
analytic cases; normalization invariance; model shapes and the Skeleton-DML
encoding contract; config strictness.

---

## Status

The LSA64 grid is complete. Known limitations, in the order a reviewer would
raise them: a single corpus, ten identities, and privacy figures that are lower
bounds against the adversaries tried so far. See
[`RESULTS.md`](RESULTS.md) for the numbers and
[`results/analysis/ANALYSIS.md`](results/analysis/ANALYSIS.md) for the intervals
and significance tests.

---

## Citation

```bibtex
@Article{Ronchetti2016,
  author  = {Ronchetti, Franco and Quiroga, Facundo and Estrebou, Cesar
             and Lanzarini, Laura and Rosete, Alejandro},
  title   = {LSA64: A Dataset of Argentinian Sign Language},
  journal = {XX II Congreso Argentino de Ciencias de la Computaci\'on (CACIC)},
  year    = {2016}
}
```

Subset definitions adapted from `danielelvs/islr-subset` (MIT); its licence is
vendored at `tests/reference/islr-subset-LICENSE`.
