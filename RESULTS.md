# Results — keypoint subsets, sign recognition vs signer identity
LSA64 (64 signs × 10 signers × 5 repetitions = 3200 clips), MediaPipe Holistic 543 landmarks.

- Runs: **600** across 15 subsets, 5 models and 5 grid(s):
  - `lsa64-full` (configs/default.yaml): 225 runs, 3 seed(s), 995.73 min · commit `648c994c77`
  - `lsa64-attack` (configs/attack.yaml): 90 runs, 1 seed(s), 1188.39 min · commit `19f9c62c86`
  - `lsa64-linear` (configs/signer_folds.yaml): 75 runs, 1 seed(s), 1.14 min · commit `ef354177a7`
  - `lsa64-baseline-resnet` (configs/baseline_resnet.yaml): 30 runs, 1 seed(s), 1677.96 min · commit `9acac50ee7`
  - `lsa64-signer-folds` (configs/signer_folds.yaml): 225 runs, 3 seed(s), 64.99 min · commit `42b54b43d8`
- Device: `mps` · torch `2.15.0` · mediapipe `0.10.21`
- ± is the standard deviation across held-out splits (which signers, or which signs, were tested), each split first averaged over its seeds. Unseen-repetition accuracy has one split, so its ± is across seeds. No ± means a single run.

## Main figure
![Trade-off curve](results/figures/tradeoff_curve_bigru.png)

Both series are accuracies on the same 0–1 scale and therefore share one y-axis. A second y-axis would let the curves slide arbitrarily relative to each other, which is exactly how a dual-axis plot manufactures or hides the crossover that this study is about.

![Frontier](results/figures/tradeoff_frontier_bigru.png)

![EER](results/figures/eer_vs_points_bigru.png)

## Results — `bigru`

| Subset | Pts | Face pts | Sign acc (unseen signers) | Macro-F1 | Sign acc (unseen reps) | Signer-ID acc | Signer top-3 | Signer EER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wrists_2` | 2 | 0 | 0.796 ± 0.016 | 0.789 | 0.938 ± 0.002 | 0.315 ± 0.029 | 0.609 | 0.466 |
| `fingertips_10` | 10 | 0 | 0.944 ± 0.010 | 0.943 | 0.991 ± 0.002 | 0.180 ± 0.030 | 0.439 | 0.491 |
| `one_hand_21` | 21 | 0 | 0.957 ± 0.008 | 0.955 | 0.994 ± 0.002 | 0.201 ± 0.030 | 0.462 | 0.485 |
| `hands_only` | 42 | 0 | 0.941 ± 0.011 | 0.939 | 0.992 ± 0.002 | 0.217 ± 0.028 | 0.497 | 0.479 |
| `hands_plus_shoulders` | 44 | 0 | 0.941 ± 0.014 | 0.940 | 0.993 ± 0.002 | 0.273 ± 0.023 | 0.563 | 0.466 |
| `body_hands_no_face` | 62 | 0 | 0.931 ± 0.015 | 0.930 | 0.995 ± 0.001 | 0.513 ± 0.048 | 0.810 | 0.350 |
| `lab_68` | 68 | 20 | 0.935 ± 0.010 | 0.934 | 0.993 ± 0.002 | 0.540 ± 0.055 | 0.833 | 0.323 |
| `dos_santos_75` | 75 | 0 | 0.917 ± 0.017 | 0.916 | 0.991 ± 0.001 | 0.625 ± 0.038 | 0.882 | 0.300 |
| `dos_santos_80` | 80 | 18 | 0.926 ± 0.009 | 0.926 | 0.995 ± 0.001 | 0.562 ± 0.033 | 0.854 | 0.313 |
| `bh_plus_eyebrows` | 82 | 20 | 0.926 ± 0.015 | 0.925 | 0.993 ± 0.001 | 0.535 ± 0.041 | 0.844 | 0.317 |
| `bh_plus_eyes` | 94 | 32 | 0.920 ± 0.016 | 0.918 | 0.993 ± 0.001 | 0.545 ± 0.042 | 0.847 | 0.318 |
| `bh_plus_lips` | 102 | 40 | 0.923 ± 0.013 | 0.921 | 0.992 ± 0.002 | 0.553 ± 0.032 | 0.847 | 0.315 |
| `dos_santos_118` | 118 | 76 | 0.898 ± 0.018 | 0.896 | 0.995 ± 0.002 | 0.463 ± 0.034 | 0.781 | 0.368 |
| `bh_plus_full_face` | 530 | 468 | 0.815 ± 0.022 | 0.812 | 0.973 ± 0.006 | 0.641 ± 0.038 | 0.903 | 0.279 |
| `all_543` | 543 | 468 | 0.822 ± 0.024 | 0.818 | 0.969 ± 0.000 | 0.702 ± 0.049 | 0.922 | 0.263 |

### Observations — `bigru`

1. **Peak sign accuracy does not need every keypoint.** `one_hand_21` (21 points) reaches 0.957 on unseen signers, against 0.822 for the full 543-point set. Chance is 0.016.
2. **The knee of the curve is at 10 points.** `fingertips_10` is within 2 accuracy points of the best subset (0.944 vs 0.957) while using 98% fewer keypoints than the full set.
3. **Identity leaks even from very few points.** Signer-ID accuracy ranges from 0.180 (`fingertips_10`, 10 pts) to 0.702 (`all_543`, 543 pts) against a chance level of 0.100 — so even the leanest subsets here are above chance.
4. **Adding face points costs more privacy than it buys recognition.** Going from `body_hands_no_face` to `bh_plus_full_face` changes sign accuracy by -0.116 but signer-ID accuracy by +0.128.
5. **Hand points alone carry the least identity.** Averaged over subsets, signer-ID accuracy is 0.237 for hand-only sets and 0.579 once 5 or more upper-body pose landmarks are included. Face points without any body posture (`dos_santos_118`) give 0.463, so the face is a route to identity in its own right, not just an addition to the body. Mean sign accuracy is 0.916 for the hand-only sets against 0.902 with the body.
6. **What a stronger attacker adds depends on the region.** Replacing `bigru` with the strongest attacker tried on each subset changes signer-ID accuracy by +0.000 (worst case 0.237, EER 0.476) on hand-only sets; with face but no body +0.452 (worst case 0.915, EER 0.073); with body posture +0.325 (worst case 0.905, EER 0.070). These are still lower bounds: an attacker not tried here could do better.
7. **Best trade-off in this grid: `fingertips_10`** (10 points) — sign 0.944 vs signer 0.180 (gap +0.764, EER 0.491).
8. **Protocol matters more than it looks.** Averaged over subsets, holding out *repetitions* gives 0.986 but holding out *signers* gives 0.906, a 0.080 gap. Part of it is familiarity with the signer; part is that one signer fold trains on fewer clips (1600 against 1920). Any result reported on the repetition split overstates how well the model generalises to a new person.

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
5. **Hand points alone carry the least identity.** Averaged over subsets, signer-ID accuracy is 0.194 for hand-only sets and 0.898 once 5 or more upper-body pose landmarks are included. Face points without any body posture (`dos_santos_118`) give 0.914, so the face is a route to identity in its own right, not just an addition to the body. Mean sign accuracy is 0.915 for the hand-only sets against 0.968 with the body.
6. **What a stronger attacker adds depends on the region.** Replacing `skeleton_dml_resnet18` with the strongest attacker tried on each subset changes signer-ID accuracy by +0.043 (worst case 0.237, EER 0.476) on hand-only sets; with face but no body +0.001 (worst case 0.915, EER 0.073); with body posture +0.006 (worst case 0.905, EER 0.070). These are still lower bounds: an attacker not tried here could do better.
7. **Best trade-off in this grid: `fingertips_10`** (10 points) — sign 0.947 vs signer 0.145 (gap +0.802, EER 0.489).

## How much the privacy result depends on the attacker

Every signer-ID figure above comes from one architecture. Training a different one on the **same keypoints** changes how much identity comes out by **0.326 on average** and by as much as **0.553** (`bh_plus_full_face`). Averaged over subsets, the weakest adversary tried recovers 0.357 and the strongest **0.683**.

A privacy number is therefore a statement about a particular adversary, not a property of the keypoints. Every figure in this document should be read as *at least this much identity leaks* — never *only this much leaks*. The per-subset worst case is in `results/analysis/worst_case_attacker.csv`.

Adversaries trained only to identify signers, with no sign-recognition runs: `bigru_large`, `lda_average_pose`, `transformer`.

| Subset | Pts | Weakest attacker | Strongest attacker | Gap |
|---|---:|---:|---:|---:|
| `wrists_2` | 2 | 0.176 (lda_average_pose) | **0.315** (bigru) | +0.139 |
| `fingertips_10` | 10 | 0.145 (skeleton_dml_resnet18) | **0.180** (bigru) | +0.036 |
| `one_hand_21` | 21 | 0.182 (bigru_large) | **0.201** (bigru) | +0.019 |
| `hands_only` | 42 | 0.173 (bigru_large) | **0.217** (bigru) | +0.044 |
| `hands_plus_shoulders` | 44 | 0.218 (bigru_large) | **0.273** (bigru) | +0.055 |
| `body_hands_no_face` | 62 | 0.396 (transformer) | **0.768** (skeleton_dml_resnet18) | +0.371 |
| `lab_68` | 68 | 0.417 (bigru_large) | **0.903** (skeleton_dml_resnet18) | +0.486 |
| `dos_santos_75` | 75 | 0.495 (transformer) | **0.854** (lda_average_pose) | +0.359 |
| `dos_santos_80` | 80 | 0.465 (transformer) | **0.897** (skeleton_dml_resnet18) | +0.432 |
| `bh_plus_eyebrows` | 82 | 0.477 (transformer) | **0.892** (skeleton_dml_resnet18) | +0.415 |
| `bh_plus_eyes` | 94 | 0.469 (bigru_large) | **0.905** (skeleton_dml_resnet18) | +0.435 |
| `bh_plus_lips` | 102 | 0.468 (transformer) | **0.940** (skeleton_dml_resnet18) | +0.472 |
| `dos_santos_118` | 118 | 0.364 (bigru_large) | **0.915** (lda_average_pose) | +0.551 |
| `bh_plus_full_face` | 530 | 0.437 (bigru_large) | **0.991** (lda_average_pose) | +0.553 |
| `all_543` | 543 | 0.477 (bigru_large) | **0.994** (lda_average_pose) | +0.516 |

## Identity without motion

`lda_average_pose` averages each clip's coordinates over time and fits a linear classifier. It sees no motion at all.

| Keypoints | Subsets | Average pose, linear | `bigru` | Best network |
|---|---:|---:|---:|---:|
| Hands only | 5 | 0.192 | 0.237 | 0.237 |
| Face, no body posture | 1 | 0.915 | 0.463 | 0.914 |
| With body posture | 9 | 0.890 | 0.579 | 0.898 |

It beats `bigru` on 10 of the 10 subsets that include body posture or the face. On those sets signer identity can be read from average pose alone: how a person is built and holds themselves. `bigru`'s lower scores there are a limit of that network and must not be read as privacy.

One caution: anything else that stays fixed for a signer, such as the camera angle on the day they were recorded, would look the same to this test.

See also: [Confidence intervals and paired significance tests](results/analysis/ANALYSIS.md).

See also: [Preprocessing ablations](results/ablations/ABLATIONS.md).

## Caveats

- **10 signers is a small identification problem.** Chance is 10%, and the absolute signer-ID numbers would change on a corpus with more identities. The EER column is the more transferable privacy measure because it does not depend on a closed enrolled set.
- **Normalization removes position and scale on purpose.** Both are strong identity cues (where someone stands, how big they appear), so leaving them in would inflate signer-ID for reasons unrelated to the keypoints under study. Limb proportion and movement dynamics are deliberately retained.
- **The Skeleton-DML/ResNet-18 baseline is a port, not a replication.** LSA64 is not one of the four corpora in the dos Santos paper, and it is trained here with cross-entropy rather than metric learning so that every model in the grid shares one budget. See `src/spt/models/skeleton_dml_resnet.py` for the full list of deviations.
- **MediaPipe z is not metric** and is not consistent across its face, hand and pose sub-models. It is kept for dimensional consistency, not treated as depth.
- Data stays local; nothing here redistributes LSA64 (CC BY-NC-SA 4.0).
