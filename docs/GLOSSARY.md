# Glossary

**Keypoint / landmark** — one tracked dot on the body in one frame. MediaPipe
Holistic produces 543 of them: 468 face, 21 per hand, 33 body pose.

**Subset** — a chosen group of those 543 points. The independent variable of
this study.

**Sign recognition** — naming *what* was signed. Higher is better.

**Signer identification** — naming *who* signed. Lower is better: it is the
privacy risk, not a capability we want.

**Leave-signers-out** — testing on people absent from training. The honest
protocol for recognition.

**Held-out repetitions** — testing on new attempts by people the model has
already seen. Easier, and flattering.

**EER (equal error rate)** — for "are these two clips the same person?", the
error rate where false accepts equal false rejects. 50% means identities cannot
be told apart at all; near 0% means near-perfect identification.

**Worst-case attacker** — the largest identity recovery achieved by *any*
adversary tried. The only honest basis for a privacy claim, since an attacker
picks their own model.

**Underpowered comparison** — one where the test could not have returned
significance for any effect size, because too few paired runs exist. Reported
explicitly so it is never mistaken for "no effect".
