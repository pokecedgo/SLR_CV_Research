# Preprocessing ablations

Each row is the identical grid -- same 5 subsets, folds, seeds and training budget -- with exactly one preprocessing flag changed. Differences are therefore attributable to that flag and nothing else.

**Control** (normalization on, velocity on): sign 0.901, signer-ID 0.399, EER 0.395 over 40 runs.

| Ablation | Sign accuracy | Δ | Signer-ID | Δ | EER | Δ |
|---|---:|---:|---:|---:|---:|---:|
| No shoulder normalization | 0.814 | -0.088 | 0.280 | -0.119 | 0.456 | +0.061 |
| No velocity channels | 0.908 | +0.007 | 0.392 | -0.007 | 0.393 | -0.002 |

## What each result means

**No shoulder normalization.** Position in frame and apparent body size are restored. Both are identity cues that the main pipeline deliberately removes.

**No velocity channels.** Signing pace and smoothness are withheld. Motion dynamics identify people independently of anatomy.

Turning normalization off *lowers* signer-ID by **-0.119**, which is the opposite of the expected direction -- most likely the unnormalised inputs are simply harder to fit. This should be investigated before the normalization choice is defended in print.

Dropping velocity changes signer-ID by -0.007 and sign accuracy by +0.007; motion dynamics are not a separable privacy lever here.

