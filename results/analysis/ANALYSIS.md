# Statistical analysis
Built from 600 runs across 5 model(s): `bigru`, `bigru_large`, `lda_average_pose`, `skeleton_dml_resnet18`, `transformer`.

## Worst-case attacker
A privacy figure is a statement about one adversary. An attacker picks their own architecture, so the reportable number per subset is the **maximum** identity recovered by any model tried. Every figure below should be read as *at least this much leaks*, never *only this much leaks*.

| Subset | Pts | Weakest attacker | Strongest attacker | Best EER for attacker | Spread |
|---|---:|---|---|---:|---:|
| `wrists_2` | 2 | 0.176 (lda_average_pose) | **0.315** (bigru) | 0.465 | +0.139 |
| `fingertips_10` | 10 | 0.145 (skeleton_dml_resnet18) | **0.180** (bigru) | 0.489 | +0.036 |
| `one_hand_21` | 21 | 0.182 (bigru_large) | **0.201** (bigru) | 0.482 | +0.019 |
| `hands_only` | 42 | 0.173 (bigru_large) | **0.217** (bigru) | 0.478 | +0.044 |
| `hands_plus_shoulders` | 44 | 0.218 (bigru_large) | **0.273** (bigru) | 0.463 | +0.055 |
| `body_hands_no_face` | 62 | 0.396 (transformer) | **0.768** (skeleton_dml_resnet18) | 0.166 | +0.371 |
| `lab_68` | 68 | 0.417 (bigru_large) | **0.903** (skeleton_dml_resnet18) | 0.073 | +0.486 |
| `dos_santos_75` | 75 | 0.495 (transformer) | **0.854** (lda_average_pose) | 0.116 | +0.359 |
| `dos_santos_80` | 80 | 0.465 (transformer) | **0.897** (skeleton_dml_resnet18) | 0.069 | +0.432 |
| `bh_plus_eyebrows` | 82 | 0.477 (transformer) | **0.892** (skeleton_dml_resnet18) | 0.077 | +0.415 |
| `bh_plus_eyes` | 94 | 0.469 (bigru_large) | **0.905** (skeleton_dml_resnet18) | 0.070 | +0.435 |
| `bh_plus_lips` | 102 | 0.468 (transformer) | **0.940** (skeleton_dml_resnet18) | 0.042 | +0.472 |
| `dos_santos_118` | 118 | 0.364 (bigru_large) | **0.915** (lda_average_pose) | 0.073 | +0.551 |
| `bh_plus_full_face` | 530 | 0.437 (bigru_large) | **0.991** (lda_average_pose) | 0.009 | +0.553 |
| `all_543` | 543 | 0.477 (bigru_large) | **0.994** (lda_average_pose) | 0.011 | +0.516 |

Across the 15 subsets with more than one adversary, swapping the attacker changes signer-ID accuracy by **0.326 on average** and up to **0.553** (`bh_plus_full_face`). Mean over subsets: 0.357 for the weakest adversary vs **0.683** for the strongest.

That spread is the headline caveat of this study: a privacy claim derived from a single model is not a property of the keypoints.

## Are the attackers comparable?

Not directly: the grids use different fold counts, so some attackers trained on fewer clips than others. The worst case above is still a valid lower bound, but the order of attackers in it is not a ranking of architectures.

| Attacker | Runs | Splits | Training clips | Epochs | Parameters | Training loss / chance | Test signer-ID |
|---|---:|---:|---:|---:|---:|---:|---:|
| `skeleton_dml_resnet18` | 15 | 1 | 2250 | 30 | 11.2M | 0.14 | 0.665 |
| `lda_average_pose` | 75 | 5 | 2260 | 1 | 0.0M | 0.35 | 0.659 |
| `bigru` | 225 | 5 | 2260 | 30 | 0.8M | 0.24 | 0.458 |
| `transformer` | 45 | 3 | 1833 | 60 | 2.5M | 0.13 | 0.402 |
| `bigru_large` | 45 | 3 | 1833 | 60 | 7.3M | 0.13 | 0.376 |

On the 15 runs per attacker that share subset, split, seed and training clips (the ablation control is the main grid's BiGRU on the attack grid's folds):

| Attacker | Runs | Splits | Training clips | Epochs | Parameters | Training loss / chance | Test signer-ID |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bigru` | 15 | 3 | 1833 | 30 | 0.8M | 0.27 | 0.399 |
| `transformer` | 15 | 3 | 1833 | 60 | 2.5M | 0.13 | 0.397 |
| `bigru_large` | 15 | 3 | 1833 | 60 | 7.2M | 0.13 | 0.360 |

Cross-entropy here uses label smoothing of 0.05, so a perfect fit scores 0.12 of chance, not 0. An attacker at that floor has memorised its training clips; more capacity or more epochs cannot make it stronger. Better-scaled inputs or better generalisation can.

## Paired comparisons
Sign-flip permutation test over matched pairs, with a bootstrap CI over the same paired differences, at two levels:

- **Runs** pairs every (split, seed, model). Seeds of one split share all their training and test clips, so these pairs are not independent and this p-value is optimistic.
- **Splits** averages over seeds first, so one pair is one model on one split. This is the conservative test and the one to cite. UNDERPOWERED means there are too few splits for *any* effect to reach p < 0.05; read the CI instead.

| Claim | Comparison | Mean A | Mean B | Difference [95% CI] | p, runs (n) | p, splits (n) | Verdict, splits |
|---|---|---:|---:|---|---:|---:|---|
| A 21-point hand subset matches or beats the full 543-point set | `one_hand_21` vs `all_543` (sign recognition) | 0.966 | 0.874 | +0.091 [+0.041, +0.141] | 0.0004 (13) | 0.0630 (5) | UNDERPOWERED (n=5, min possible p=0.062) -- CI excludes zero |
| Ten fingertips match the full set | `fingertips_10` vs `all_543` (sign recognition) | 0.954 | 0.874 | +0.080 [+0.035, +0.125] | 0.0004 (13) | 0.0630 (5) | UNDERPOWERED (n=5, min possible p=0.062) -- CI excludes zero |
| Adding upper-body pose raises identity leakage | `body_hands_no_face` vs `hands_plus_shoulders` (signer id) | 0.557 | 0.249 | +0.308 [+0.242, +0.378] | 0.0000 (27) | 0.0001 (17) | **significant** |
| ...while sign accuracy is unaffected | `body_hands_no_face` vs `hands_plus_shoulders` (sign recognition) | 0.953 | 0.957 | -0.004 [-0.014, +0.006] | 0.0973 (13) | 0.7500 (5) | UNDERPOWERED (n=5, min possible p=0.062) -- CI includes zero |
| Adding the full face raises identity leakage | `bh_plus_full_face` vs `body_hands_no_face` (signer id) | 0.735 | 0.557 | +0.178 [+0.126, +0.227] | 0.0000 (27) | 0.0001 (17) | **significant** |
| Adding lips alone raises identity leakage | `bh_plus_lips` vs `body_hands_no_face` (signer id) | 0.654 | 0.557 | +0.098 [+0.066, +0.130] | 0.0000 (27) | 0.0002 (17) | **significant** |
| The full set leaks more identity than pose+hands | `all_543` vs `dos_santos_75` (signer id) | 0.766 | 0.664 | +0.102 [+0.056, +0.144] | 0.0000 (27) | 0.0008 (17) | **significant** |

**On interval width.** With 3 seeds a standard deviation is almost uninformative; the intervals above come from resampling the paired run differences. A difference whose CI straddles zero should not be reported as an effect, however large the point estimate.
