"""Metrics: sign accuracy / macro-F1, signer-ID accuracy and top-k, and
equal error rate for signer *verification*.

Identification vs verification
------------------------------
Identification asks "which of the 10 enrolled signers is this?" -- chance is
1/n_signers. Verification asks "are these two clips the same person?" and is
threshold-based, so it is summarised by the equal error rate (EER), the point
where false-accept rate equals false-reject rate. EER is the more honest
privacy number: it does not depend on a closed set of enrolled identities, so
it still means something for a signer the system never enrolled.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "accuracy", "top_k_accuracy", "macro_f1", "confusion_matrix",
    "equal_error_rate", "verification_pairs", "verification_eer",
    "summarize", "chance_level",
]

#: Floor for vector norms, so a zero-length embedding cannot divide by zero.
EPS = 1e-12


# --------------------------------------------------------------- classification
def accuracy(logits: np.ndarray, y_true: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float((np.asarray(logits).argmax(axis=1) == np.asarray(y_true)).mean())


def top_k_accuracy(logits: np.ndarray, y_true: np.ndarray, k: int = 3) -> float:
    """Fraction of samples whose true class is within the top k scores.

    `k` is clamped to the number of classes, so top-3 on a 2-class problem
    returns 1.0 rather than raising.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    logits = np.asarray(logits)
    y_true = np.asarray(y_true)
    if len(y_true) == 0:
        return float("nan")
    k = min(k, logits.shape[1])
    # argpartition is O(n); take the k highest columns per row.
    topk = np.argpartition(-logits, kth=k - 1, axis=1)[:, :k]
    return float((topk == y_true[:, None]).any(axis=1).mean())


def macro_f1(logits: np.ndarray, y_true: np.ndarray, n_classes: int | None = None) -> float:
    """Unweighted mean per-class F1, averaged over classes present in y_true.

    Classes absent from y_true are skipped rather than scored 0, so the number
    is comparable across splits that hold out different class counts.
    """
    y_pred = np.asarray(logits).argmax(axis=1)
    y_true = np.asarray(y_true)
    if len(y_true) == 0:
        return float("nan")
    classes = np.unique(y_true) if n_classes is None else np.arange(n_classes)

    f1s = []
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        if tp + fn == 0:  # class not in ground truth
            continue
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn)
        f1s.append(2 * precision * recall / (precision + recall) if (precision + recall) else 0.0)
    return float(np.mean(f1s)) if f1s else float("nan")


def confusion_matrix(logits: np.ndarray, y_true: np.ndarray, n_classes: int) -> np.ndarray:
    y_pred = np.asarray(logits).argmax(axis=1)
    y_true = np.asarray(y_true)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


# ---------------------------------------------------------------- verification
def equal_error_rate(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """EER and the threshold achieving it.

    `scores`: higher = more likely to be the same identity.
    `labels`: 1 = genuine (same identity), 0 = impostor.

    Returns (eer, threshold). Computed by sweeping every distinct score as a
    threshold and finding where FAR and FRR cross; the crossing value is
    linearly interpolated so the result is not quantised by sample count.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    if len(scores) == 0 or labels.sum() == 0 or (1 - labels).sum() == 0:
        return float("nan"), float("nan")

    order = np.argsort(-scores, kind="mergesort")
    scores, labels = scores[order], labels[order]

    n_genuine = labels.sum()
    n_impostor = len(labels) - n_genuine

    # Accepting the top i samples: TP = cumulative genuine, FP = cumulative impostor.
    tp = np.cumsum(labels)
    fp = np.cumsum(1 - labels)
    # Prepend the "accept nothing" operating point.
    tp = np.concatenate([[0], tp])
    fp = np.concatenate([[0], fp])
    thresholds = np.concatenate([[np.inf], scores])

    far = fp / n_impostor          # false accept rate
    frr = 1.0 - tp / n_genuine     # false reject rate

    diff = far - frr
    # Find the first index where far >= frr (diff changes sign).
    idx = int(np.argmax(diff >= 0))
    if idx == 0:
        return float((far[0] + frr[0]) / 2), float(thresholds[0])

    # Linear interpolation between idx-1 and idx.
    d0, d1 = diff[idx - 1], diff[idx]
    t = 0.0 if d1 == d0 else -d0 / (d1 - d0)
    eer = float(far[idx - 1] + t * (far[idx] - far[idx - 1]))
    thr = float(thresholds[idx - 1] + t * (thresholds[idx] - thresholds[idx - 1]))
    return max(0.0, min(1.0, eer)), thr


def verification_pairs(
    embeddings: np.ndarray,
    identities: np.ndarray,
    *,
    max_pairs: int | None = 200_000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """All-vs-all cosine similarity pairs, subsampled if huge.

    Returns (scores, labels) suitable for `equal_error_rate`.
    """
    emb = np.asarray(embeddings, dtype=np.float64)
    ids = np.asarray(identities)
    if len(ids) < 2:
        return np.array([]), np.array([])

    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), EPS)
    # numpy on Apple Accelerate raises spurious divide/overflow/invalid FP flags
    # from inside BLAS matmul even for finite, well-scaled inputs. Silence the
    # flags, then assert the result really is finite so a genuine NaN -- which
    # would silently corrupt the EER -- still fails loudly.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sim = emb @ emb.T
    if not np.isfinite(sim).all():
        raise FloatingPointError(
            "non-finite cosine similarities; check for zero-norm or NaN embeddings"
        )
    iu = np.triu_indices(len(ids), k=1)
    scores = sim[iu]
    labels = (ids[iu[0]] == ids[iu[1]]).astype(int)

    if max_pairs is not None and len(scores) > max_pairs:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(scores), size=max_pairs, replace=False)
        scores, labels = scores[keep], labels[keep]
    return scores, labels


def verification_eer(
    embeddings: np.ndarray, identities: np.ndarray, *, seed: int = 0
) -> float:
    scores, labels = verification_pairs(embeddings, identities, seed=seed)
    return equal_error_rate(scores, labels)[0]


# ------------------------------------------------------------------ aggregation
def summarize(values: list[float]) -> tuple[float, float]:
    """Mean and population std over seeds, NaN-safe."""
    arr = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std())


def chance_level(n_classes: int) -> float:
    """Accuracy a uniform random guesser achieves over `n_classes`.

    The reference point every accuracy in this study is read against: 1/64 for
    LSA64 signs, 1/10 for its signers.
    """
    return 1.0 / n_classes if n_classes else float("nan")
