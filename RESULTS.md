# Results — keypoint subsets, sign recognition vs signer identity
LSA64 (64 signs × 10 signers × 5 repetitions = 3200 clips), MediaPipe Holistic 543 landmarks.

- Runs: **225** across 15 subsets × 3 split protocols × 1 models × 3 seeds
- Device: `mps` · torch `2.15.0` · mediapipe `0.10.21`
- Grid wall time: **995.73 min** · commit `648c994c77`
- Every number below is a mean over 3 seeds; ± is the standard deviation.

## Main figure
![Trade-off curve](results/figures/tradeoff_curve_bigru.png)

Both series are accuracies on the same 0–1 scale and therefore share one y-axis. A second y-axis would let the curves slide arbitrarily relative to each other, which is exactly how a dual-axis plot manufactures or hides the crossover that this study is about.

![Frontier](results/figures/tradeoff_frontier_bigru.png)

![EER](results/figures/eer_vs_points_bigru.png)

## Results — `bigru`

| Subset | Pts | Face pts | Sign acc (unseen signers) | Macro-F1 | Sign acc (unseen reps) | Signer-ID acc | Signer top-3 | Signer EER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wrists_2` | 2 | 0 | 0.796 ± 0.016 | 0.789 | 0.938 ± 0.002 | 0.348 ± 0.013 | 0.625 | 0.457 |
| `fingertips_10` | 10 | 0 | 0.944 ± 0.010 | 0.943 | 0.991 ± 0.002 | 0.179 ± 0.014 | 0.438 | 0.488 |
| `one_hand_21` | 21 | 0 | 0.957 ± 0.008 | 0.955 | 0.994 ± 0.002 | 0.208 ± 0.008 | 0.480 | 0.478 |
| `hands_only` | 42 | 0 | 0.941 ± 0.011 | 0.939 | 0.992 ± 0.002 | 0.212 ± 0.015 | 0.471 | 0.475 |
| `hands_plus_shoulders` | 44 | 0 | 0.941 ± 0.014 | 0.940 | 0.993 ± 0.002 | 0.284 ± 0.012 | 0.532 | 0.467 |
| `body_hands_no_face` | 62 | 0 | 0.931 ± 0.015 | 0.930 | 0.995 ± 0.001 | 0.583 ± 0.015 | 0.858 | 0.331 |
| `lab_68` | 68 | 20 | 0.935 ± 0.010 | 0.934 | 0.993 ± 0.002 | 0.600 ± 0.018 | 0.865 | 0.300 |
| `dos_santos_75` | 75 | 0 | 0.917 ± 0.017 | 0.916 | 0.991 ± 0.001 | 0.659 ± 0.011 | 0.913 | 0.284 |
| `dos_santos_80` | 80 | 18 | 0.926 ± 0.009 | 0.926 | 0.995 ± 0.001 | 0.586 ± 0.005 | 0.878 | 0.310 |
| `bh_plus_eyebrows` | 82 | 20 | 0.926 ± 0.015 | 0.925 | 0.993 ± 0.001 | 0.561 ± 0.010 | 0.876 | 0.301 |
| `bh_plus_eyes` | 94 | 32 | 0.920 ± 0.016 | 0.918 | 0.993 ± 0.001 | 0.571 ± 0.013 | 0.870 | 0.311 |
| `bh_plus_lips` | 102 | 40 | 0.923 ± 0.013 | 0.921 | 0.992 ± 0.002 | 0.552 ± 0.023 | 0.862 | 0.319 |
| `dos_santos_118` | 118 | 76 | 0.898 ± 0.018 | 0.896 | 0.995 ± 0.002 | 0.489 ± 0.007 | 0.805 | 0.355 |
| `bh_plus_full_face` | 530 | 468 | 0.815 ± 0.022 | 0.812 | 0.973 ± 0.006 | 0.629 ± 0.026 | 0.913 | 0.284 |
| `all_543` | 543 | 468 | 0.822 ± 0.024 | 0.818 | 0.969 ± 0.000 | 0.700 ± 0.034 | 0.943 | 0.268 |

### Observations — `bigru`

1. **Peak sign accuracy does not need every keypoint.** `one_hand_21` (21 points) reaches 0.957 on unseen signers, against 0.822 for the full 543-point set. Chance is 0.016.
2. **The knee of the curve is at 10 points.** `fingertips_10` is within 2 accuracy points of the best subset (0.944 vs 0.957) while using 98% fewer keypoints than the full set.
3. **Identity leaks even from very few points.** Signer-ID accuracy ranges from 0.179 (`fingertips_10`, 10 pts) to 0.700 (`all_543`, 543 pts) against a chance level of 0.100 — so even the leanest subsets here are above chance.
4. **Adding face points costs more privacy than it buys recognition.** Going from `body_hands_no_face` to `bh_plus_full_face` changes sign accuracy by -0.116 but signer-ID accuracy by +0.046.
5. **Identity lives in body posture, not in the hands.** Averaged over subsets, signer-ID accuracy is 0.246 for hand-dominant sets but 0.605 once five or more upper-body pose landmarks are included — roughly 2.5x higher, against a 0.100 chance level. Subsets with face but no body posture sit in between at 0.489. Sign accuracy barely moves across the same boundary, so dropping body posture is close to a free privacy win.
6. **Best trade-off in this grid: `fingertips_10`** (10 points) — sign 0.944 vs signer 0.179 (gap +0.765, EER 0.488).
7. **Protocol matters more than it looks.** Averaged over subsets, holding out *repetitions* gives 0.986 but holding out *signers* gives 0.906 — a 0.080 gap that is pure signer-dependence. Any result reported on the repetition split overstates how well the model generalises to a new person.

## How much the privacy result depends on the attacker

**Only one architecture has been run as an adversary so far**, so the signer-ID numbers above are that model's limit rather than the data's. They are a lower bound on what leaks. Run `make attack` and `make baseline` before treating any of them as a privacy guarantee.

See also: [Confidence intervals and paired significance tests](results/analysis/ANALYSIS.md).

## Caveats

- **10 signers is a small identification problem.** Chance is 10%, and the absolute signer-ID numbers would change on a corpus with more identities. The EER column is the more transferable privacy measure because it does not depend on a closed enrolled set.
- **Normalization removes position and scale on purpose.** Both are strong identity cues (where someone stands, how big they appear), so leaving them in would inflate signer-ID for reasons unrelated to the keypoints under study. Limb proportion and movement dynamics are deliberately retained.
- **The Skeleton-DML/ResNet-18 baseline is a port, not a replication.** LSA64 is not one of the four corpora in the dos Santos paper, and it is trained here with cross-entropy rather than metric learning so that every model in the grid shares one budget. See `src/spt/models/skeleton_dml_resnet.py` for the full list of deviations.
- **MediaPipe z is not metric** and is not consistent across its face, hand and pose sub-models. It is kept for dimensional consistency, not treated as depth.
- Data stays local; nothing here redistributes LSA64 (CC BY-NC-SA 4.0).
