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

**Macro-F1** — the average per-class F1 score, giving each sign equal weight.
It falls when a model is accurate overall but ignores rare classes, which plain
accuracy hides.

**Top-3 accuracy** — how often the correct answer is among the model's three
best guesses. For identification it is the more alarming number: a shortlist of
three out of ten people is already a serious privacy loss.

**Split / fold** — one way of dividing the clips into training and test. Five
folds means five divisions, each holding out different signs or signers.

**Seed** — the random starting point of one training run. Runs that differ only
in seed see identical clips, so they show how noisy training is, not how well a
result generalises.

**±** — in `RESULTS.md`, how much a number varies between folds. Where there is
only one fold it is the variation between seeds, and where there is one run it
is left out.

**Shoulder normalization** — moving every frame so the shoulders are centred, and
scaling so they are one unit apart. It removes where someone stands and how large
they appear, both of which help identify them.

**Standardization** — rescaling each input so it has mean 0 and spread 1 over the
training clips. Every clip gets the same rescaling, so differences between people
survive. It makes inputs easier to learn from; it does not hide anything.

**Chance-level loss** — the training error of a model that only guesses, equal to
the natural log of the number of classes (2.30 for 10 signers). A model still
near it has not learned its own training clips, and its test accuracy says
nothing about what the inputs contain.
