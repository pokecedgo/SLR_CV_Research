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
| change preprocessing | `features.py`, and add an ablation config |
