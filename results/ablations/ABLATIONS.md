# Preprocessing ablations

Each row is an identical grid -- same 5 subsets, folds, seeds and training budget -- with exactly one preprocessing flag changed from its control. Differences are therefore attributable to that flag.

**Control** (normalization on, velocity on): sign 0.901, signer-ID 0.399, EER 0.395 over 40 runs; signer-ID training loss at 0.27 of chance.

**Control** (normalization on, velocity on, standardized inputs): sign 0.900, signer-ID 0.602, EER 0.259 over 40 runs; signer-ID training loss at 0.15 of chance.

| Ablation | Sign accuracy | Δ | Signer-ID | Δ | EER | Δ | Fit |
|---|---:|---:|---:|---:|---:|---:|---|
| No shoulder normalization | 0.814 | -0.088 | 0.280 | -0.119 | 0.456 | +0.061 | **0.76 — did not fit** |
| No velocity channels | 0.908 | +0.007 | 0.392 | -0.007 | 0.393 | -0.002 | 0.36 |
| No shoulder normalization, standardized inputs | 0.949 | +0.049 | 0.591 | -0.010 | 0.262 | +0.003 | 0.14 |
| Standardized inputs | 0.900 | -0.002 | 0.602 | +0.202 | 0.259 | -0.136 | 0.15 |

*Fit* is the signer-ID model's final training loss as a fraction of chance-level loss, ln(10). Above 0.5 the model has not learned its own training set, and its test accuracy says nothing about how much identity the inputs carry.

## What each result means

**No shoulder normalization.** Position in frame and apparent body size are restored. Both are identity cues that the main pipeline deliberately removes.

**No velocity channels.** Signing pace and smoothness are withheld. Motion dynamics identify people independently of anatomy.

**No shoulder normalization, standardized inputs.** The same swap with both arms z-scored from training statistics. That removes the input-scale and missing-hand side effects of switching normalization off while keeping position and size, so this is the comparison that isolates normalization.

**Standardized inputs.** Every coordinate is z-scored with training statistics. Nothing is added or removed; only the scale the network sees changes.

**No shoulder normalization: not interpretable.** The signer-ID model did not fit its training data (loss at 0.76 of chance), so the -0.119 change in signer-ID measures failed training, not identity in the inputs. Do not cite it.

**No velocity channels:** signer-ID changes by -0.007 and sign accuracy by +0.007; not a separable privacy lever here.

**No shoulder normalization, standardized inputs:** normalization barely moves signer-ID (-0.010), so the privacy result is not an artefact of it.

**Standardized inputs:** signer-ID rises by **+0.202** and sign accuracy moves -0.002. The identity was in the keypoints all along and the unstandardized network missed it, so its signer-ID figures understate what leaks.

