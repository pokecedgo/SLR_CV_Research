# Results — keypoint subsets, sign recognition vs signer identity
LSA64 (64 signs × 10 signers × 5 repetitions = 3200 clips), MediaPipe Holistic 543 landmarks.

- Runs: **255** across 15 subsets × 3 split protocols × 2 models × 3 seeds
- Device: `mps` · torch `2.15.0` · mediapipe `0.10.21`
- Grid wall time: **1677.96 min** · commit `9acac50ee7`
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
6. **The hand-only privacy advantage survives a stronger attacker; the body-based sets collapse under one.** Swapping to the strongest adversary tried raises identity recovery by only +0.115 on hand-dominant subsets (worst case 0.358, EER 0.406) but by +0.294 once body pose is present (worst case 0.898, EER 0.070). A result that barely moves when the adversary improves is a property of the data; one that moves a lot was a property of the weaker model.
7. **Best trade-off in this grid: `fingertips_10`** (10 points) — sign 0.944 vs signer 0.179 (gap +0.765, EER 0.488).
8. **Protocol matters more than it looks.** Averaged over subsets, holding out *repetitions* gives 0.986 but holding out *signers* gives 0.906 — a 0.080 gap that is pure signer-dependence. Any result reported on the repetition split overstates how well the model generalises to a new person.

## Results — `skeleton_dml_resnet18`

| Subset | Pts | Face pts | Sign acc (unseen signers) | Macro-F1 | Sign acc (unseen reps) | Signer-ID acc | Signer top-3 | Signer EER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wrists_2` | 2 | 0 | 0.732 | 0.722 | – | 0.208 | 0.454 | 0.475 |
| `fingertips_10` | 10 | 0 | 0.947 | 0.946 | – | 0.145 | 0.392 | 0.489 |
| `one_hand_21` | 21 | 0 | 0.965 | 0.965 | – | 0.186 | 0.448 | 0.482 |
| `hands_only` | 42 | 0 | 0.965 | 0.965 | – | 0.214 | 0.478 | 0.478 |
| `hands_plus_shoulders` | 44 | 0 | 0.967 | 0.967 | – | 0.220 | 0.505 | 0.463 |
| `body_hands_no_face` | 62 | 0 | 0.979 | 0.979 | – | 0.768 | 0.943 | 0.166 |
| `lab_68` | 68 | 20 | 0.971 | 0.971 | – | 0.903 | 0.991 | 0.073 |
| `dos_santos_75` | 75 | 0 | 0.979 | 0.979 | – | 0.805 | 0.980 | 0.116 |
| `dos_santos_80` | 80 | 18 | 0.982 | 0.982 | – | 0.897 | 0.985 | 0.069 |
| `bh_plus_eyebrows` | 82 | 20 | 0.973 | 0.973 | – | 0.892 | 0.994 | 0.077 |
| `bh_plus_eyes` | 94 | 32 | 0.980 | 0.979 | – | 0.905 | 0.989 | 0.070 |
| `bh_plus_lips` | 102 | 40 | 0.974 | 0.973 | – | 0.940 | 0.995 | 0.042 |
| `dos_santos_118` | 118 | 76 | 0.958 | 0.957 | – | 0.914 | 0.989 | 0.073 |
| `bh_plus_full_face` | 530 | 468 | 0.934 | 0.934 | – | 0.989 | 0.998 | 0.009 |
| `all_543` | 543 | 468 | 0.936 | 0.933 | – | 0.988 | 0.997 | 0.011 |

### Observations — `skeleton_dml_resnet18`

1. **Peak sign accuracy does not need every keypoint.** `dos_santos_80` (80 points) reaches 0.982 on unseen signers, against 0.936 for the full 543-point set. Chance is 0.016.
2. **The knee of the curve is at 21 points.** `one_hand_21` is within 2 accuracy points of the best subset (0.965 vs 0.982) while using 96% fewer keypoints than the full set.
3. **Identity leaks even from very few points.** Signer-ID accuracy ranges from 0.145 (`fingertips_10`, 10 pts) to 0.989 (`bh_plus_full_face`, 530 pts) against a chance level of 0.100 — so even the leanest subsets here are above chance.
4. **Adding face points costs more privacy than it buys recognition.** Going from `body_hands_no_face` to `bh_plus_full_face` changes sign accuracy by -0.045 but signer-ID accuracy by +0.222.
5. **Identity lives in body posture, not in the hands.** Averaged over subsets, signer-ID accuracy is 0.194 for hand-dominant sets but 0.898 once five or more upper-body pose landmarks are included — roughly 4.6x higher, against a 0.100 chance level. Subsets with face but no body posture sit in between at 0.914. Sign accuracy barely moves across the same boundary, so dropping body posture is close to a free privacy win.
6. **The hand-only privacy advantage survives a stronger attacker; the body-based sets collapse under one.** Swapping to the strongest adversary tried raises identity recovery by only +0.115 on hand-dominant subsets (worst case 0.358, EER 0.406) but by +0.294 once body pose is present (worst case 0.898, EER 0.070). A result that barely moves when the adversary improves is a property of the data; one that moves a lot was a property of the weaker model.
7. **Best trade-off in this grid: `fingertips_10`** (10 points) — sign 0.947 vs signer 0.145 (gap +0.802, EER 0.489).

## How much the privacy result depends on the attacker

Every signer-ID figure above comes from one architecture. Training a different one on the **same keypoints** changes how much identity comes out by **0.222 on average** and by as much as **0.425** (`dos_santos_118`). Averaged over subsets, the weakest adversary tried recovers 0.460 and the strongest **0.682**.

A privacy number is therefore a statement about a particular adversary, not a property of the keypoints. Every figure in this document should be read as *at least this much identity leaks* — never *only this much leaks*. The per-subset worst case is in `results/analysis/worst_case_attacker.csv`.

| Subset | Pts | Weakest attacker | Strongest attacker | Gap |
|---|---:|---:|---:|---:|
| `wrists_2` | 2 | 0.208 (skeleton_dml_resnet18) | **0.348** (bigru) | +0.141 |
| `fingertips_10` | 10 | 0.145 (skeleton_dml_resnet18) | **0.179** (bigru) | +0.034 |
| `one_hand_21` | 21 | 0.186 (skeleton_dml_resnet18) | **0.208** (bigru) | +0.022 |
| `hands_only` | 42 | 0.212 (bigru) | **0.214** (skeleton_dml_resnet18) | +0.002 |
| `hands_plus_shoulders` | 44 | 0.220 (skeleton_dml_resnet18) | **0.284** (bigru) | +0.064 |
| `body_hands_no_face` | 62 | 0.583 (bigru) | **0.768** (skeleton_dml_resnet18) | +0.185 |
| `lab_68` | 68 | 0.600 (bigru) | **0.903** (skeleton_dml_resnet18) | +0.303 |
| `dos_santos_75` | 75 | 0.659 (bigru) | **0.805** (skeleton_dml_resnet18) | +0.146 |
| `dos_santos_80` | 80 | 0.586 (bigru) | **0.897** (skeleton_dml_resnet18) | +0.311 |
| `bh_plus_eyebrows` | 82 | 0.561 (bigru) | **0.892** (skeleton_dml_resnet18) | +0.331 |
| `bh_plus_eyes` | 94 | 0.571 (bigru) | **0.905** (skeleton_dml_resnet18) | +0.334 |
| `bh_plus_lips` | 102 | 0.552 (bigru) | **0.940** (skeleton_dml_resnet18) | +0.388 |
| `dos_santos_118` | 118 | 0.489 (bigru) | **0.914** (skeleton_dml_resnet18) | +0.425 |
| `bh_plus_full_face` | 530 | 0.629 (bigru) | **0.989** (skeleton_dml_resnet18) | +0.360 |
| `all_543` | 543 | 0.700 (bigru) | **0.988** (skeleton_dml_resnet18) | +0.288 |

See also: [Confidence intervals and paired significance tests](results/analysis/ANALYSIS.md).

## Caveats

- **10 signers is a small identification problem.** Chance is 10%, and the absolute signer-ID numbers would change on a corpus with more identities. The EER column is the more transferable privacy measure because it does not depend on a closed enrolled set.
- **Normalization removes position and scale on purpose.** Both are strong identity cues (where someone stands, how big they appear), so leaving them in would inflate signer-ID for reasons unrelated to the keypoints under study. Limb proportion and movement dynamics are deliberately retained.
- **The Skeleton-DML/ResNet-18 baseline is a port, not a replication.** LSA64 is not one of the four corpora in the dos Santos paper, and it is trained here with cross-entropy rather than metric learning so that every model in the grid shares one budget. See `src/spt/models/skeleton_dml_resnet.py` for the full list of deviations.
- **MediaPipe z is not metric** and is not consistent across its face, hand and pose sub-models. It is kept for dimensional consistency, not treated as depth.
- Data stays local; nothing here redistributes LSA64 (CC BY-NC-SA 4.0).
