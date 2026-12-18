"""Plain-language copy and the headline number.

Everything a non-specialist needs to read the dashboard lives here, so the
wording can be revised without touching the app logic. The headline number is
computed from results, never hard-coded, so it cannot drift from the data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# How close to the best sign accuracy a subset must get to count as
# "good enough". 2 accuracy points is the tolerance used throughout.
GOOD_ENOUGH_MARGIN = 0.02


@dataclass
class Headline:
    """The one result the whole project exists to produce."""

    n_points: int
    subset: str
    sign_accuracy: float
    best_sign_accuracy: float
    best_subset: str
    signer_accuracy: float
    signer_chance: float
    signer_eer: float
    total_points: int = 543
    complete: bool = True

    @property
    def reduction_pct(self) -> float:
        return 100 * (1 - self.n_points / self.total_points)

    @property
    def times_chance(self) -> float:
        if not self.signer_chance or np.isnan(self.signer_accuracy):
            return float("nan")
        return self.signer_accuracy / self.signer_chance


def compute_headline(agg: pd.DataFrame, model: str | None = None) -> Headline | None:
    """Smallest subset that still recognises signs about as well as the best one.

    "About as well" = within GOOD_ENOUGH_MARGIN of the best mean accuracy on the
    leave-signers-out protocol (unseen people), which is the honest protocol.
    Returns None if there is not yet enough data.
    """
    if agg is None or agg.empty:
        return None
    d = agg if model is None else agg[agg.model == model]
    if d.empty:
        return None

    sign = d[(d.task == "sign_recognition") & (d.split_kind == "leave_signers_out")]
    ident = d[d.task == "signer_id"]
    if sign.empty:
        return None

    per_subset = (
        sign.groupby(["subset", "n_points"]).accuracy_mean.mean().reset_index()
    )
    best_row = per_subset.loc[per_subset.accuracy_mean.idxmax()]
    threshold = best_row.accuracy_mean - GOOD_ENOUGH_MARGIN

    good = per_subset[per_subset.accuracy_mean >= threshold].sort_values("n_points")
    pick = good.iloc[0]

    id_rows = ident[ident.subset == pick.subset]
    signer_acc = float(id_rows.accuracy_mean.mean()) if len(id_rows) else float("nan")
    signer_eer = float(id_rows.eer_mean.mean()) if len(id_rows) else float("nan")
    chance = float(id_rows.chance.iloc[0]) if len(id_rows) else float("nan")

    # Is every subset represented on both tasks yet?
    complete = (
        sign.subset.nunique() == agg.subset.nunique()
        and not ident.empty
        and ident.subset.nunique() == agg.subset.nunique()
    )

    return Headline(
        n_points=int(pick.n_points),
        subset=str(pick.subset),
        sign_accuracy=float(pick.accuracy_mean),
        best_sign_accuracy=float(best_row.accuracy_mean),
        best_subset=str(best_row.subset),
        signer_accuracy=signer_acc,
        signer_chance=chance,
        signer_eer=signer_eer,
        complete=complete,
    )


# --------------------------------------------------------------------------
# Copy
# --------------------------------------------------------------------------
# HTML, not markdown: this string is injected inside a styled <div>, and
# markdown is not processed inside block-level HTML -- it would render as
# literal asterisks.
WHAT_THIS_IS = """
<p>Software that reads sign language doesn't watch the video directly. It tracks
<strong>keypoints</strong> &mdash; dots placed on the hands, face and body in
every frame &mdash; and reads the sign from how those dots move.</p>

<p>The problem: the same dots also carry the signer's identity. How someone holds
their shoulders, how wide their hands are, how fast they move. A system built to
understand <em>what</em> was signed can end up recording <em>who</em> signed
it.</p>

<p>This tool measures both at once. It trains one model to name the sign and
another to name the person, over and over, each time using fewer keypoints
&mdash; and finds the point where the sign is still readable but the person is
hardest to pick out.</p>
"""

WHAT_IS_LSA64 = """
**LSA64** is a public research dataset of Argentinian Sign Language: **10 people**
each performing **64 different signs**, **5 times each** — 3200 short videos.

It is used here because it is one of the few sign-language datasets where every
clip is labelled with *who* signed it as well as *what* they signed. Measuring an
identity risk requires knowing the identities.

The videos stay on this machine and are never uploaded.
"""

NUMBERS_GUIDE = [
    (
        "Sign accuracy",
        "Out of 100 signs, how many the model named correctly — tested on people "
        "it had never seen before.",
        "Higher is better. 1.6% would be random guessing among 64 signs.",
    ),
    (
        "Signer-ID accuracy",
        "How often a model, given the same keypoints, correctly picked which of "
        "the 10 people was signing.",
        "Lower is better — it means less identity leaks. 10% is random guessing.",
    ),
    (
        "Equal error rate (EER)",
        "For the question 'are these two clips the same person?', the rate at "
        "which the system is wrong when its mistakes are balanced.",
        "Higher is better here. 50% means it cannot tell people apart at all.",
    ),
    (
        "Keypoints",
        "How many tracked dots the model was allowed to use, out of the 543 that "
        "the tracker produces for each frame.",
        "There is no better direction here, and that is the whole point: fewer "
        "dots hide the person but may also hide the sign. Finding where those "
        "two stop trading off is what this project measures.",
    ),
]

PROTOCOL_NOTE = """
**Why "people it had never seen" matters.** If you test a model on the same
people it trained on, it can recognise the sign by recognising the person's
particular way of doing it, and the score comes out far too high. Every headline
number here holds out whole people from training. The dashboard also shows the
easier protocol (holding out repetitions instead) so you can see the gap.
"""

TAB_HELP = {
    "watch": """
Pick any clip and any set of keypoints. The left panel is the real video with
the selected dots drawn on top, so you can check the tracking is right. The
right panel shows those dots alone — **this is all the model ever receives.**
No pixels, no face, no video. Drop from 543 points to 42 and watch how much of
the sign survives.
""",
    "results": """
One row per set of keypoints, testing protocol and model, averaged over its
random seeds. The **Runs** column says how many: three for the main model, so a
lucky run cannot be mistaken for a real effect, but only one for the slower
models, which is why their ± is empty.
""",
    "tradeoff": """
The whole project in one picture. Left to right: fewer keypoints to more.
Blue is what we want to keep — the sign being recognised. Orange is what we
want to lose — the signer being identified. The best place to stand is wherever
blue is high and orange is low.
""",
    "confusion": """
Each row is the truth and each column what the model guessed, so a bright
diagonal means it is usually right. Experiments that name the sign compare 64
signs: bright spots off the diagonal are signs that look alike to the model.
Experiments called `signer_id` compare the 10 people instead, and there a bright
diagonal is the privacy risk.
""",
}

ATTACKER_EXPLAINER = """
A privacy number is never a fact about the keypoints on their own — it is a
fact about **one particular model trying to identify people**. Train a better
model and more identity comes out of exactly the same data.

That is why this page reports the **worst case**: for each keypoint set, the
most identity that *any* model tried was able to recover. An attacker gets to
pick their own method, so the honest reading of every number here is
**"at least this much leaks"** — never "only this much leaks".

If the strongest and weakest attackers disagree a lot for a keypoint set, that
set's privacy has not really been measured yet; it just has not been attacked
hard enough.
"""

ATTACKER_COMPARABILITY = """
Not directly. The attackers did not all train on the same clips, so a lower score
can mean less training data rather than a worse method. The worst case above is
unaffected: whatever recovered the identity did recover it. For a comparison on
identical clips see `results/analysis/ANALYSIS.md`.
"""

DEPLOY_BUTTON_EXPLAINER = """
**That "Deploy" button is Streamlit's, not part of this project — don't use it.**

It would publish this app to Streamlit's public cloud servers. For this project
that is the one action that could take participants' sign-language videos off
your machine. The dataset's licence and the consent the signers gave are built
around the data staying local.

This dashboard is meant to run only on your own computer, at `localhost`.
"""
