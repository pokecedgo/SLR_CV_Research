# Statistical analysis
Built from 480 runs across 2 model(s): `bigru`, `skeleton_dml_resnet18`.

## Worst-case attacker
A privacy figure is a statement about one adversary. An attacker picks their own architecture, so the reportable number per subset is the **maximum** identity recovered by any model tried. Every figure below should be read as *at least this much leaks*, never *only this much leaks*.

| Subset | Pts | Weakest attacker | Strongest attacker | Worst-case signer-ID | Best EER for attacker | Spread |
|---|---:|---|---|---:|---:|---:|
| `wrists_2` | 2 | 0.208 (skeleton_dml_resnet18) | **0.321** (bigru) | 0.321 | 0.464 | +0.113 |
| `fingertips_10` | 10 | 0.145 (skeleton_dml_resnet18) | **0.180** (bigru) | 0.180 | 0.489 | +0.035 |
| `one_hand_21` | 21 | 0.186 (skeleton_dml_resnet18) | **0.202** (bigru) | 0.202 | 0.482 | +0.016 |
| `hands_only` | 42 | 0.214 (skeleton_dml_resnet18) | **0.217** (bigru) | 0.217 | 0.478 | +0.003 |
| `hands_plus_shoulders` | 44 | 0.220 (skeleton_dml_resnet18) | **0.275** (bigru) | 0.275 | 0.463 | +0.055 |
| `body_hands_no_face` | 62 | 0.525 (bigru) | **0.768** (skeleton_dml_resnet18) | 0.768 | 0.166 | +0.243 |
| `lab_68` | 68 | 0.550 (bigru) | **0.903** (skeleton_dml_resnet18) | 0.903 | 0.073 | +0.353 |
| `dos_santos_75` | 75 | 0.631 (bigru) | **0.805** (skeleton_dml_resnet18) | 0.805 | 0.116 | +0.174 |
| `dos_santos_80` | 80 | 0.566 (bigru) | **0.897** (skeleton_dml_resnet18) | 0.897 | 0.069 | +0.331 |
| `bh_plus_eyebrows` | 82 | 0.539 (bigru) | **0.892** (skeleton_dml_resnet18) | 0.892 | 0.077 | +0.353 |
| `bh_plus_eyes` | 94 | 0.550 (bigru) | **0.905** (skeleton_dml_resnet18) | 0.905 | 0.070 | +0.355 |
| `bh_plus_lips` | 102 | 0.553 (bigru) | **0.940** (skeleton_dml_resnet18) | 0.940 | 0.042 | +0.387 |
| `dos_santos_118` | 118 | 0.467 (bigru) | **0.914** (skeleton_dml_resnet18) | 0.914 | 0.073 | +0.447 |
| `bh_plus_full_face` | 530 | 0.639 (bigru) | **0.989** (skeleton_dml_resnet18) | 0.989 | 0.009 | +0.350 |
| `all_543` | 543 | 0.701 (bigru) | **0.988** (skeleton_dml_resnet18) | 0.988 | 0.011 | +0.286 |

Across the 15 subsets with more than one adversary, swapping the attacker changes signer-ID accuracy by **0.233 on average** and up to **0.447** (`dos_santos_118`). Mean over subsets: 0.446 for the weakest adversary vs **0.680** for the strongest.

That spread is the headline caveat of this study: a privacy claim derived from a single model is not a property of the keypoints.

## Paired comparisons
Permutation test over the matched (split, seed, model) runs, which keeps the pairing that makes the comparison sensitive. CI is a bootstrap over the same paired differences.

| Claim | Comparison | Mean A | Mean B | Difference [95% CI] | p | Verdict |
|---|---|---:|---:|---|---:|---|
| A 21-point hand subset matches or beats the full 543-point set | `one_hand_21` vs `all_543` (sign recognition) | 0.966 | 0.865 | +0.101 [+0.071, +0.129] | 0.0004 | **significant** |
| Ten fingertips match the full set | `fingertips_10` vs `all_543` (sign recognition) | 0.955 | 0.865 | +0.091 [+0.063, +0.116] | 0.0004 | **significant** |
| Adding upper-body pose raises identity leakage | `body_hands_no_face` vs `hands_plus_shoulders` (signer id) | 0.538 | 0.272 | +0.266 [+0.236, +0.305] | 0.0001 | **significant** |
| ...while sign accuracy is unaffected | `body_hands_no_face` vs `hands_plus_shoulders` (sign recognition) | 0.949 | 0.955 | -0.006 [-0.013, +0.000] | 0.0973 | not significant |
| Adding the full face raises identity leakage | `bh_plus_full_face` vs `body_hands_no_face` (signer id) | 0.657 | 0.538 | +0.120 [+0.091, +0.148] | 0.0001 | **significant** |
| Adding lips alone raises identity leakage | `bh_plus_lips` vs `body_hands_no_face` (signer id) | 0.573 | 0.538 | +0.036 [+0.011, +0.062] | 0.0153 | **significant** |
| The full set leaks more identity than pose+hands | `all_543` vs `dos_santos_75` (signer id) | 0.716 | 0.640 | +0.077 [+0.057, +0.097] | 0.0001 | **significant** |

**On interval width.** With 3 seeds a standard deviation is almost uninformative; the intervals above come from resampling the paired run differences. A difference whose CI straddles zero should not be reported as an effect, however large the point estimate.
