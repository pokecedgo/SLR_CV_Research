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

**Is identity in the body or in the face?**
Both. Hand points alone give little away: the best attacker tried averages 0.24
over the hand-only subsets, against 0.10 for guessing. Adding upper-body points
*or* face points raises that to about 0.9. `dos_santos_118` has no body points at
all and ResNet-18 still names the signer 91% of the time from it.

**Are people identified by how they sign or by how they are built?**
Mostly by build, on this evidence. A linear classifier that sees only each clip's
average pose, with no motion at all, names the signer 89% of the time on the sets
that include the body, as often as the best network does. Averaging away motion
therefore protects nobody. Hand-only sets stay near 0.19 with the same method.
Camera angle is a caveat: if it was fixed per signer, it would look like build.

**Why didn't the bigger attack model identify people better?**
It memorised its training clips. Its training loss is at the lowest value label
smoothing allows, so extra size or epochs had nothing left to improve. Rescaling
the inputs did help, a lot: see `results/ablations/ABLATIONS.md`. Compare
attackers only in the like-for-like table in `results/analysis/ANALYSIS.md`: the
attack grid uses 3 folds and the others 5, so it also trains on fewer clips.

**Why does one comparison say UNDERPOWERED instead of "not significant"?**
Because with too few test splits, no result could ever pass. This study was bitten
by it: signer-ID first had one split and 3 seeds, so 3 paired runs, and the
smallest p-value that test can give is about 0.25. A gap of +0.30 still came back
"not significant". Signer-ID now uses 5 folds. The sign-accuracy comparisons also
rest on 5 splits, where the floor is 0.0625, so read their intervals instead.

**Why not count every seed as separate evidence?**
Three seeds on one fold share all their training and test clips. `ANALYSIS.md`
averages over seeds first and takes its verdict from the splits.

**Why were 45 runs dropped?**
The first signer-ID split is also fold 1 of the five, so two grids recorded the
same 45 runs. `load_all_results` keeps one copy.

**Why does the main figure have one y-axis?**
Both lines are accuracies from 0 to 1. With two separate axes you could slide one
line up or down and make them cross wherever you like, and where they cross is the
whole point.

**How was the order of the LSA64 file names worked out?**
Files are called `NNN_NNN_NNN.mp4` and the download has no README. But there are
64 signs, 10 signers and 5 repetitions, so counting the different values in each
position shows which is which: `sign_signer_repetition`. Every sign and signer pair
is then checked for exactly 5 clips. Set `dataset.field_order` to override it.

**Why is the ResNet-18 grid so much smaller?**
Time. It takes about 8 minutes per run against 15 seconds for the BiGRU, so the
full grid would take about 30 hours. It covers every subset, on one fold and one
seed. Its rows have no error bars because there is nothing to average, not because
the error is small.

**Is the ResNet-18 an exact copy of the dos Santos model?**
The image encoding is. The rest is a port: LSA64 is not one of that paper's four
datasets, and it is trained with cross-entropy instead of metric learning so every
model gets the same budget. The top of
[`skeleton_dml_resnet.py`](../src/spt/models/skeleton_dml_resnet.py) lists every
difference.
