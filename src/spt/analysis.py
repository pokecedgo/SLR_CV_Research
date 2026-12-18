"""Statistics for the claims the paper actually makes.

Three things reviewers ask for that a mean ± std table does not provide:

1. **Confidence intervals**, not just a standard deviation over 3 seeds. With
   n=3 a std is almost uninformative; the reports bootstrap the paired
   differences between subsets. `bootstrap_ci` and `wilson_ci` do the same for
   a single accuracy over test clips.

2. **Paired tests.** "Subset A beats subset B" needs a test that respects the
   pairing — the same folds and seeds were used for both, so an unpaired test
   throws away the thing that makes the comparison sensitive.

3. **Worst-case attacker.** A privacy number produced by one model is a
   statement about that model, not about the keypoints. The honest privacy
   figure is the *maximum* identity extracted by any adversary tried, because
   an attacker gets to pick their architecture.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "bootstrap_ci", "wilson_ci", "PairedResult", "paired_permutation_test",
    "compare_subsets", "worst_case_attacker", "attacker_sensitivity",
    "fit_quality", "FIT_THRESHOLD", "attacker_summary", "matched_attackers",
]

#: A model whose final training loss is above this fraction of chance-level
#: loss, ln(n_classes), has not learned its own training set well enough for
#: its test accuracy to say anything about the inputs. Fitted grids in this
#: study sit at 0.11-0.36; the unstandardized no-normalization signer-ID grid at 0.76.
FIT_THRESHOLD = 0.5


# --------------------------------------------------------------------------
# Intervals
# --------------------------------------------------------------------------
def bootstrap_ci(
    correct: np.ndarray, *, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for an accuracy, resampling test items.

    `correct` is a 0/1 array, one entry per test clip. Returns (mean, lo, hi).
    """
    correct = np.asarray(correct, dtype=float)
    if correct.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, correct.size, size=(n_boot, correct.size))
    means = correct[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(correct.mean()), float(lo), float(hi)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson score interval for k successes in n trials.

    Preferred over the normal approximation near 0 or 1, which is exactly where
    the signer-ID numbers sit.
    """
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


# --------------------------------------------------------------------------
# Paired comparison
# --------------------------------------------------------------------------
@dataclass
class PairedResult:
    subset_a: str
    subset_b: str
    metric: str
    mean_a: float
    mean_b: float
    diff: float
    ci_lo: float
    ci_hi: float
    p_value: float
    n_pairs: int

    @property
    def min_possible_p(self) -> float:
        """Smallest p this test could return given the number of pairs.

        A two-sided sign-flip permutation test over n paired differences has
        only 2**n sign patterns, so p cannot fall below 2/2**n (plus the +1
        correction). With n=3 the floor is about 0.25 -- the test cannot reach
        0.05 no matter how large the effect. Reporting "not significant"
        without this number is misleading.
        """
        if self.n_pairs <= 0:
            return float("nan")
        return min(1.0, 2.0 / (2 ** self.n_pairs))

    @property
    def underpowered(self) -> bool:
        """True when no effect size could have reached significance."""
        return bool(self.min_possible_p > 0.05)

    @property
    def significant(self) -> bool:
        return bool(self.p_value < 0.05 and not (self.ci_lo <= 0 <= self.ci_hi))

    @property
    def ci_excludes_zero(self) -> bool:
        if np.isnan(self.ci_lo) or np.isnan(self.ci_hi):
            return False
        return not (self.ci_lo <= 0 <= self.ci_hi)

    @property
    def verdict(self) -> str:
        if self.underpowered:
            direction = "CI excludes zero" if self.ci_excludes_zero else "CI includes zero"
            return (f"UNDERPOWERED (n={self.n_pairs}, min possible "
                    f"p={self.min_possible_p:.3f}) -- {direction}")
        return "significant" if self.significant else "not significant"

    def describe(self) -> str:
        return (
            f"{self.subset_a} vs {self.subset_b} ({self.metric}): "
            f"{self.mean_a:.3f} vs {self.mean_b:.3f}, "
            f"diff {self.diff:+.3f} [95% CI {self.ci_lo:+.3f}, {self.ci_hi:+.3f}], "
            f"p={self.p_value:.4f} over {self.n_pairs} paired runs -- {self.verdict}"
        )


def paired_permutation_test(
    a: np.ndarray, b: np.ndarray, *, n_perm: int = 20_000, seed: int = 0
) -> tuple[float, float, float, float]:
    """Exact-ish paired permutation test on the mean difference.

    Returns (mean_diff, ci_lo, ci_hi, p_value). Sign-flipping the paired
    differences is the permutation that respects the pairing; no normality
    assumption, which matters for 9-18 paired runs.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")

    d = a - b
    observed = float(d.mean())

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    null = (signs * d).mean(axis=1)
    # Two-sided, with the +1 correction so p is never exactly 0.
    p = float((np.abs(null) >= abs(observed) - 1e-12).sum() + 1) / (n_perm + 1)

    boot = rng.integers(0, d.size, size=(10_000, d.size))
    means = d[boot].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return observed, float(lo), float(hi), p


def compare_subsets(
    results: pd.DataFrame,
    subset_a: str,
    subset_b: str,
    *,
    task: str = "sign_recognition",
    metric: str = "accuracy",
    model: str | None = None,
    unit: str = "run",
) -> PairedResult | None:
    """Paired comparison of two subsets over matching (split, seed) runs.

    `unit="run"` pairs every (split, seed, model). `unit="split"` first
    averages over seeds, so one pair is one model on one split. Seeds of the
    same split share every training and test clip and differ only in
    initialisation, so treating them as independent overstates the evidence;
    the split-level test is the conservative one.
    """
    if unit not in ("run", "split"):
        raise ValueError(f"unit must be 'run' or 'split', got {unit!r}")
    d = results[results.task == task]
    if model:
        d = d[d.model == model]

    key = ["split_name", "seed", "model"]
    a = d[d.subset == subset_a].set_index(key)[metric]
    b = d[d.subset == subset_b].set_index(key)[metric]
    if unit == "split":
        # Average only seeds both subsets ran, so the pairing stays exact.
        shared = a.index.intersection(b.index)
        a, b = (x.loc[shared].groupby(level=["split_name", "model"]).mean()
                for x in (a, b))
    common = a.index.intersection(b.index)
    if len(common) < 2:
        return None

    av, bv = a.loc[common].to_numpy(), b.loc[common].to_numpy()
    diff, lo, hi, p = paired_permutation_test(av, bv)
    return PairedResult(
        subset_a=subset_a, subset_b=subset_b, metric=metric,
        mean_a=float(av.mean()), mean_b=float(bv.mean()),
        diff=diff, ci_lo=lo, ci_hi=hi, p_value=p, n_pairs=len(common),
    )


# --------------------------------------------------------------------------
# Worst-case attacker
# --------------------------------------------------------------------------
def worst_case_attacker(results: pd.DataFrame) -> pd.DataFrame:
    """Per subset, the strongest identity extraction achieved by any model.

    A privacy claim must assume the adversary picks their own architecture, so
    the reportable number is the maximum signer-ID accuracy (and the minimum
    EER) across every attacker tried -- not the average, and not whichever
    model happened to be the study's main one.
    """
    ident = results[results.task == "signer_id"]
    if ident.empty:
        return pd.DataFrame()

    per_model = (
        ident.groupby(["subset", "n_points", "model"])
        .agg(accuracy=("accuracy", "mean"),
             eer=("eer", "mean"),
             top3=("top3", "mean"),
             runs=("accuracy", "size"))
        .reset_index()
    )

    rows = []
    for (subset, n_points), g in per_model.groupby(["subset", "n_points"]):
        best = g.loc[g.accuracy.idxmax()]
        low_eer = g.loc[g.eer.idxmin()] if g.eer.notna().any() else best
        rows.append({
            "subset": subset,
            "n_points": n_points,
            "worst_case_signer_acc": float(best.accuracy),
            "worst_case_attacker": str(best.model),
            "best_eer_for_attacker": float(low_eer.eer) if pd.notna(low_eer.eer) else np.nan,
            "eer_attacker": str(low_eer.model),
            "weakest_signer_acc": float(g.accuracy.min()),
            "weakest_attacker": str(g.loc[g.accuracy.idxmin()].model),
            "attackers_tried": int(g.model.nunique()),
            "spread": float(g.accuracy.max() - g.accuracy.min()),
        })
    return pd.DataFrame(rows).sort_values("n_points")


def attacker_sensitivity(results: pd.DataFrame) -> dict:
    """How much the privacy conclusion depends on which attacker you train."""
    wc = worst_case_attacker(results)
    if wc.empty or wc.attackers_tried.max() < 2:
        return {}
    multi = wc[wc.attackers_tried >= 2]
    return {
        "subsets_with_multiple_attackers": int(len(multi)),
        "mean_spread": float(multi.spread.mean()),
        "max_spread": float(multi.spread.max()),
        "max_spread_subset": str(multi.loc[multi.spread.idxmax()].subset),
        "mean_worst_case": float(multi.worst_case_signer_acc.mean()),
        "mean_weakest": float(multi.weakest_signer_acc.mean()),
    }


def attacker_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Per attacker: what it was trained on, how well it fitted, how it did.

    Grids differ in protocol, so a mean per attacker is not by itself a
    ranking. Reporting training clips and splits next to it shows when two
    means are not comparable; `matched_attackers` gives the ones that are.
    """
    d = results[results.task == "signer_id"]
    if d.empty:
        return pd.DataFrame()
    d = d.assign(_loss=d.final_train_loss / np.log(d.n_classes))
    return (
        d.groupby("model")
        .agg(runs=("accuracy", "size"), splits=("split_name", "nunique"),
             seeds=("seed", "nunique"), n_train=("n_train", "mean"),
             epochs=("epochs", "max"), n_parameters=("n_parameters", "median"),
             loss_vs_chance=("_loss", "mean"), test_acc=("accuracy", "mean"))
        .reset_index()
    )


def matched_attackers(results: pd.DataFrame) -> pd.DataFrame:
    """attacker_summary over only the runs every attacker has in common.

    Runs match on subset, split, seed *and* partition sizes: fold 1 of a
    3-fold split and fold 1 of a 5-fold split share a name but hold out
    different signs.
    """
    d = results[results.task == "signer_id"]
    key = ["subset", "split_name", "seed", "n_train", "n_test"]
    n_models = d.model.nunique()
    if n_models < 2:
        return pd.DataFrame()
    shared = d.groupby(key).model.transform("nunique") == n_models
    return attacker_summary(d[shared])


def fit_quality(results: pd.DataFrame) -> dict:
    """Per task: mean final training loss as a fraction of chance-level loss.

    Chance-level loss is ln(n_classes), the cross-entropy of a uniform guess.
    A test accuracy is only evidence about the inputs if the model first fit
    its training data; this is the check that says whether it did. Returns
    {task: {"loss": .., "loss_vs_chance": .., "fitted": bool}}.
    """
    if "final_train_loss" not in results or results.empty:
        return {}
    out = {}
    for task, g in results.groupby("task"):
        g = g.dropna(subset=["final_train_loss", "n_classes"])
        if g.empty:
            continue
        ratio = float((g.final_train_loss / np.log(g.n_classes)).mean())
        out[str(task)] = {
            "loss": float(g.final_train_loss.mean()),
            "loss_vs_chance": ratio,
            "fitted": ratio <= FIT_THRESHOLD,
        }
    return out
