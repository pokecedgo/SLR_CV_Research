# Statistical analysis
Built from 570 runs across 4 model(s): `bigru`, `bigru_large`, `skeleton_dml_resnet18`, `transformer`.

## Worst-case attacker
A privacy figure is a statement about one adversary. An attacker picks their own architecture, so the reportable number per subset is the **maximum** identity recovered by any model tried. Every figure below should be read as *at least this much leaks*, never *only this much leaks*.

| Subset | Pts | Weakest attacker | Strongest attacker | Worst-case signer-ID | Best EER for attacker | Spread |
|---|---:|---|---|---:|---:|---:|
| `wrists_2` | 2 | 0.208 (skeleton_dml_resnet18) | **0.321** (bigru) | 0.321 | 0.464 | +0.113 |
| `fingertips_10` | 10 | 0.145 (skeleton_dml_resnet18) | **0.180** (bigru) | 0.180 | 0.489 | +0.035 |
| `one_hand_21` | 21 | 0.182 (bigru_large) | **0.202** (bigru) | 0.202 | 0.482 | +0.020 |
| `hands_only` | 42 | 0.173 (bigru_large) | **0.217** (bigru) | 0.217 | 0.478 | +0.043 |
| `hands_plus_shoulders` | 44 | 0.218 (bigru_large) | **0.275** (bigru) | 0.275 | 0.463 | +0.057 |
| `body_hands_no_face` | 62 | 0.396 (transformer) | **0.768** (skeleton_dml_resnet18) | 0.768 | 0.166 | +0.371 |
| `lab_68` | 68 | 0.417 (bigru_large) | **0.903** (skeleton_dml_resnet18) | 0.903 | 0.073 | +0.486 |
| `dos_santos_75` | 75 | 0.495 (transformer) | **0.805** (skeleton_dml_resnet18) | 0.805 | 0.116 | +0.309 |
| `dos_santos_80` | 80 | 0.465 (transformer) | **0.897** (skeleton_dml_resnet18) | 0.897 | 0.069 | +0.432 |
| `bh_plus_eyebrows` | 82 | 0.477 (transformer) | **0.892** (skeleton_dml_resnet18) | 0.892 | 0.077 | +0.415 |
| `bh_plus_eyes` | 94 | 0.469 (bigru_large) | **0.905** (skeleton_dml_resnet18) | 0.905 | 0.070 | +0.435 |
| `bh_plus_lips` | 102 | 0.468 (transformer) | **0.940** (skeleton_dml_resnet18) | 0.940 | 0.042 | +0.472 |
| `dos_santos_118` | 118 | 0.364 (bigru_large) | **0.914** (skeleton_dml_resnet18) | 0.914 | 0.073 | +0.550 |
| `bh_plus_full_face` | 530 | 0.437 (bigru_large) | **0.989** (skeleton_dml_resnet18) | 0.989 | 0.009 | +0.552 |
| `all_543` | 543 | 0.477 (bigru_large) | **0.988** (skeleton_dml_resnet18) | 0.988 | 0.011 | +0.511 |

Across the 15 subsets with more than one adversary, swapping the attacker changes signer-ID accuracy by **0.320 on average** and up to **0.552** (`bh_plus_full_face`). Mean over subsets: 0.359 for the weakest adversary vs **0.680** for the strongest.

That spread is the headline caveat of this study: a privacy claim derived from a single model is not a property of the keypoints.

## Paired comparisons
Permutation test over the matched (split, seed, model) runs, which keeps the pairing that makes the comparison sensitive. CI is a bootstrap over the same paired differences.

| Claim | Comparison | Mean A | Mean B | Difference [95% CI] | p | Verdict |
|---|---|---:|---:|---|---:|---|
| A 21-point hand subset matches or beats the full 543-point set | `one_hand_21` vs `all_543` (sign recognition) | 0.966 | 0.865 | +0.101 [+0.071, +0.129] | 0.0004 | **significant** |
| Ten fingertips match the full set | `fingertips_10` vs `all_543` (sign recognition) | 0.955 | 0.865 | +0.091 [+0.063, +0.116] | 0.0004 | **significant** |
| Adding upper-body pose raises identity leakage | `body_hands_no_face` vs `hands_plus_shoulders` (signer id) | 0.508 | 0.262 | +0.246 [+0.218, +0.280] | 0.0000 | **significant** |
| ...while sign accuracy is unaffected | `body_hands_no_face` vs `hands_plus_shoulders` (sign recognition) | 0.949 | 0.955 | -0.006 [-0.013, +0.000] | 0.0973 | not significant |
| Adding the full face raises identity leakage | `bh_plus_full_face` vs `body_hands_no_face` (signer id) | 0.633 | 0.508 | +0.125 [+0.091, +0.161] | 0.0000 | **significant** |
| Adding lips alone raises identity leakage | `bh_plus_lips` vs `body_hands_no_face` (signer id) | 0.551 | 0.508 | +0.043 [+0.021, +0.064] | 0.0009 | **significant** |
| The full set leaks more identity than pose+hands | `all_543` vs `dos_santos_75` (signer id) | 0.687 | 0.610 | +0.077 [+0.047, +0.108] | 0.0000 | **significant** |

**On interval width.** With 3 seeds a standard deviation is almost uninformative; the intervals above come from resampling the paired run differences. A difference whose CI straddles zero should not be reported as an effect, however large the point estimate.
