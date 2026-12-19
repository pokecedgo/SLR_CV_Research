# How the code fits together

```
videos ──► pose/ ──► data/keypoints/*.npz ──► data.py cache ──► models/ ──► results/
            │            (raw, 543 pts)         (normalised,
            │                                    resampled)
       estimator                              subsets.py selects
       interface                              the columns
```

| Module | Responsibility |
|---|---|
| `layout.py` | the canonical 543-point index order; nothing else may redefine it |
| `subsets.py` | resolves `configs/subsets.yaml` into concrete index tuples |
| `datasets/` | corpus adapters; produce `VideoRecord`s and the metadata CSV |
| `pose/` | pose-estimator interface + MediaPipe Holistic implementation |
| `extract.py` | resumable, parallel extraction to one `.npz` per clip |
| `config.py` | strict YAML loading; an unknown key is an error, and a test fails for any option nothing reads |
| `features.py` | normalisation, derived points, imputation, resampling, trimming, train-fitted standardization |
| `data.py` | one preprocessed cache for all 543 points; subsets slice it |
| `splits.py` | the three split protocols and the leakage assertions |
| `models/` | BiGRU, transformer, Skeleton-DML + ResNet-18 |
| `train.py` | one training loop, one budget |
| `runner.py` | the grid, and merging results across configs |
| `metrics.py` | accuracy, macro-F1, top-k, EER |
| `analysis.py` | intervals, paired tests, worst-case and like-for-like attackers, fit check |
| `buildinfo.py` | which version the dashboard is running, for its corner badge |
| `progress_emails.py` | reads the weekly drafts in `drafts/emails/` |
| `studio/` | the research studio, a read-only layer over finished results (below) |

### The studio layer

Nothing above imports `studio/`, so the experiment cannot depend on it.

| Module | Responsibility |
|---|---|
| `studio/rounds.py` | finished results as rounds; verdicts, comparisons, plain sentences |
| `studio/live.py` | starts `scripts/run_round.py` and turns grid output into step states |
| `studio/sources.py` | paper lookup, live title checks, search, the source library |
| `studio/review.py` | the short review of each suggested paper, and which ones earn the sticker |
| `studio/writer.py` | what may be sent to the AI, what is checked on return, cost and cap |
| `studio/paper.py` | locks, paragraphs, versions, diffs, Markdown / LaTeX / BibTeX export |
| `studio/paper_page.py` | the draft as a laid-out paper: headings, results table, figures, references |
| `studio/pictures.py` | pictures for the emails and the paper, from saved results only |
| `studio/plan.py` | the round guide: how many rounds are enough, and what is next |
| `studio/body.py` | the generic figure and which points each set keeps |
| `studio/glossary.py` | the one glossary behind every tooltip |
| `studio/store.py` | settings, `.env`, and the git-ignored `research/` folder |

The pages are in `app/studio/`; the drawn pieces are plain JavaScript in
`app/studio/assets/`.

## Two invariants worth preserving

**The index layout is face → left hand → pose → right hand.** Every published
subset's indices assume it. Reordering silently corrupts all of them.

**Missing landmarks are NaN with `mask=False`, never 0.0.** After normalisation
zero *is* the shoulder midpoint, so an extractor that zero-fills would hide
missing data as a hand resting at the body centre.

The imputer (`features.impute_linear`) does fill gaps later, by interpolating in
time. A landmark never seen in a whole clip has nothing to interpolate from and
becomes 0.0, which is exactly that body-centre value. This is common, not an edge
case: in about two thirds of LSA64 clips one hand is never detected, usually
because the sign is one-handed. No model receives the mask, so none can tell a
filled hand from a real one.

## Where to add things

| You want to | Touch |
|---|---|
| add a corpus | `datasets/`, then register it |
| add a keypoint subset | `configs/subsets.yaml` only |
| add a model | `models/`, then register it |
| add a split protocol | `splits.py` + a leakage assertion + a test |
| add a metric | `metrics.py`, then surface it in `runner.RESULT_COLUMNS` |
| change how many rounds are enough, or the suggested types | `plan` in `configs/studio/settings.yaml` |
| add a picture for the weekly emails | `PICTURES` in `src/spt/studio/pictures.py` |
| add a tooltip or glossary word | `configs/studio/glossary.yaml` |
| change when the traffic light turns green | `configs/studio/settings.yaml` |
| change preprocessing | `features.py`, and add an ablation config |
