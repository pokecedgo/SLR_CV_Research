# FAQ

**Why is the full 543-point set not the most accurate?**
It feeds 3258 numbers per frame into roughly 1600 training clips, so the input
layer alone has ~520k parameters. `make overfit` plots train vs test curves, and
they show overfitting: after 30 epochs the 543-point model is at 100% on its
training clips and 79% on unseen signers, while the 21-point model is at 99% and
96%. So the drop comes from the learner, not from missing information. Write
"this model overfits on 543 points", never "more keypoints hurt recognition".
(One fold and one seed; see `results/analysis/overfitting.csv`.)

**Why hold out signs for the signer-ID task rather than clips?**
Holding out clips lets a model identify someone by memorising a sign they
happened to perform, which measures memorisation rather than identity. Holding
out whole signs forces it to recognise the person from signing it never saw them
produce.

**Why is the EER reported as well as accuracy?**
Identification accuracy depends on the number of enrolled identities, so it
would change if LSA64 had 100 signers instead of 10. EER asks "are these two
clips the same person?" and does not depend on a closed set, so it transfers.

**Can I use a different pose estimator?**
Yes. Implement `PoseEstimator.process_video` returning
`(coords, mask, visibility)` and register it. Missing landmarks must be NaN with
`mask=False`, never zero.

**Why is mediapipe pinned so precisely?**
Releases after ~0.10.21 removed `mp.solutions.holistic` entirely. There is no
drop-in replacement that returns face, hands and body in one pass.

**Why does the dashboard refuse to show a single privacy number?**
Because there isn't one. Identity recovery depends on the adversary, so the
dashboard reports the range between the weakest and strongest attacker tried
and warns when only one has been run.

**Is a low signer-ID score proof of anonymity?**
No. It is evidence that the attackers tried could not identify people. A
stronger attacker may still succeed, which is why every figure is phrased as a
lower bound on leakage.
