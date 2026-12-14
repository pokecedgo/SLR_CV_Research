# Statistical analysis
Built from 225 runs across 1 model(s): `bigru`.

## Worst-case attacker
A privacy figure is a statement about one adversary. An attacker picks their own architecture, so the reportable number per subset is the **maximum** identity recovered by any model tried. Every figure below should be read as *at least this much leaks*, never *only this much leaks*.

| Subset | Pts | Weakest attacker | Strongest attacker | Worst-case signer-ID | Best EER for attacker | Spread |
|---|---:|---|---|---:|---:|---:|
| `wrists_2` | 2 | 0.348 (bigru) | **0.348** (bigru) | 0.348 | 0.457 | +0.000 |
| `fingertips_10` | 10 | 0.179 (bigru) | **0.179** (bigru) | 0.179 | 0.488 | +0.000 |
| `one_hand_21` | 21 | 0.208 (bigru) | **0.208** (bigru) | 0.208 | 0.478 | +0.000 |
| `hands_only` | 42 | 0.212 (bigru) | **0.212** (bigru) | 0.212 | 0.475 | +0.000 |
| `hands_plus_shoulders` | 44 | 0.284 (bigru) | **0.284** (bigru) | 0.284 | 0.467 | +0.000 |
| `body_hands_no_face` | 62 | 0.583 (bigru) | **0.583** (bigru) | 0.583 | 0.331 | +0.000 |
| `lab_68` | 68 | 0.600 (bigru) | **0.600** (bigru) | 0.600 | 0.300 | +0.000 |
| `dos_santos_75` | 75 | 0.659 (bigru) | **0.659** (bigru) | 0.659 | 0.284 | +0.000 |
| `dos_santos_80` | 80 | 0.586 (bigru) | **0.586** (bigru) | 0.586 | 0.310 | +0.000 |
| `bh_plus_eyebrows` | 82 | 0.561 (bigru) | **0.561** (bigru) | 0.561 | 0.301 | +0.000 |
| `bh_plus_eyes` | 94 | 0.571 (bigru) | **0.571** (bigru) | 0.571 | 0.311 | +0.000 |
| `bh_plus_lips` | 102 | 0.552 (bigru) | **0.552** (bigru) | 0.552 | 0.319 | +0.000 |
| `dos_santos_118` | 118 | 0.489 (bigru) | **0.489** (bigru) | 0.489 | 0.355 | +0.000 |
| `bh_plus_full_face` | 530 | 0.629 (bigru) | **0.629** (bigru) | 0.629 | 0.284 | +0.000 |
| `all_543` | 543 | 0.700 (bigru) | **0.700** (bigru) | 0.700 | 0.268 | +0.000 |

## Paired comparisons
Permutation test over the matched (split, seed, model) runs, which keeps the pairing that makes the comparison sensitive. CI is a bootstrap over the same paired differences.

| Claim | Comparison | Mean A | Mean B | Difference [95% CI] | p | Verdict |
|---|---|---:|---:|---|---:|---|
| A 21-point hand subset matches or beats the full 543-point set | `one_hand_21` vs `all_543` (sign recognition) | 0.966 | 0.859 | +0.107 [+0.077, +0.135] | 0.0006 | **significant** |
| Ten fingertips match the full set | `fingertips_10` vs `all_543` (sign recognition) | 0.956 | 0.859 | +0.097 [+0.071, +0.120] | 0.0006 | **significant** |
| Adding upper-body pose raises identity leakage | `body_hands_no_face` vs `hands_plus_shoulders` (signer id) | 0.583 | 0.284 | +0.299 [+0.271, +0.318] | 0.2470 | not significant |
| ...while sign accuracy is unaffected | `body_hands_no_face` vs `hands_plus_shoulders` (sign recognition) | 0.947 | 0.954 | -0.007 [-0.014, -0.002] | 0.0588 | not significant |
| Adding the full face raises identity leakage | `bh_plus_full_face` vs `body_hands_no_face` (signer id) | 0.629 | 0.583 | +0.046 [+0.003, +0.072] | 0.2470 | not significant |
| Adding lips alone raises identity leakage | `bh_plus_lips` vs `body_hands_no_face` (signer id) | 0.552 | 0.583 | -0.031 [-0.069, -0.011] | 0.2470 | not significant |
| The full set leaks more identity than pose+hands | `all_543` vs `dos_santos_75` (signer id) | 0.700 | 0.659 | +0.041 [-0.002, +0.068] | 0.5035 | not significant |

**On interval width.** With 3 seeds a standard deviation is almost uninformative; the intervals above come from resampling the paired run differences. A difference whose CI straddles zero should not be reported as an effect, however large the point estimate.
