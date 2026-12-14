"""Metric correctness, especially EER which is easy to get subtly wrong."""

from __future__ import annotations

import numpy as np
import pytest

from spt.metrics import (
    accuracy,
    chance_level,
    confusion_matrix,
    equal_error_rate,
    macro_f1,
    summarize,
    top_k_accuracy,
    verification_eer,
    verification_pairs,
)


# ------------------------------------------------------------ classification
def test_accuracy_perfect_and_zero():
    logits = np.eye(4)
    assert accuracy(logits, np.arange(4)) == 1.0
    assert accuracy(logits, (np.arange(4) + 1) % 4) == 0.0


def test_top_k_is_monotone_in_k():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(200, 10))
    y = rng.integers(0, 10, size=200)
    accs = [top_k_accuracy(logits, y, k=k) for k in (1, 2, 3, 5, 10)]
    assert accs == sorted(accs)
    assert accs[0] == pytest.approx(accuracy(logits, y))
    assert accs[-1] == 1.0, "top-10 of 10 classes must be 1.0"


def test_top_k_clamps_k_to_n_classes():
    logits = np.eye(3)
    assert top_k_accuracy(logits, np.arange(3), k=99) == 1.0


def test_macro_f1_perfect():
    assert macro_f1(np.eye(5), np.arange(5)) == pytest.approx(1.0)


def test_macro_f1_ignores_classes_absent_from_truth():
    """Only classes present in y_true are averaged."""
    logits = np.array([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0]])
    y = np.array([0, 1])
    assert macro_f1(logits, y) == pytest.approx(1.0)


def test_macro_f1_penalises_majority_collapse():
    """Predicting one class for an imbalanced set gives high acc, low macro-F1."""
    y = np.array([0] * 90 + [1] * 10)
    logits = np.zeros((100, 2))
    logits[:, 0] = 1.0  # always predict class 0
    assert accuracy(logits, y) == pytest.approx(0.90)
    assert macro_f1(logits, y) < 0.5


def test_confusion_matrix_counts():
    logits = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    y = np.array([0, 1, 1])
    cm = confusion_matrix(logits, y, n_classes=2)
    assert cm.tolist() == [[1, 0], [1, 1]]
    assert cm.sum() == 3


def test_empty_input_is_nan_not_crash():
    empty = np.zeros((0, 5))
    assert np.isnan(accuracy(empty, np.array([])))
    assert np.isnan(macro_f1(empty, np.array([])))
    assert np.isnan(top_k_accuracy(empty, np.array([])))


# -------------------------------------------------------------------- EER
def test_eer_perfect_separation_is_zero():
    scores = np.array([0.9, 0.95, 0.1, 0.05])
    labels = np.array([1, 1, 0, 0])
    eer, _ = equal_error_rate(scores, labels)
    assert eer == pytest.approx(0.0, abs=1e-9)


def test_eer_inverted_scores_is_one():
    """Perfectly wrong ordering -> EER 1.0."""
    scores = np.array([0.1, 0.05, 0.9, 0.95])
    labels = np.array([1, 1, 0, 0])
    eer, _ = equal_error_rate(scores, labels)
    assert eer == pytest.approx(1.0, abs=1e-9)


def test_eer_random_scores_near_half():
    rng = np.random.default_rng(0)
    n = 20000
    labels = rng.integers(0, 2, size=n)
    scores = rng.normal(size=n)  # independent of labels
    eer, _ = equal_error_rate(scores, labels)
    assert 0.45 < eer < 0.55, f"chance EER should be ~0.5, got {eer}"


def test_eer_known_analytic_case():
    """Half the genuines above all impostors, half below -> EER = 0.5."""
    scores = np.array([2.0, 1.0, 0.0, -1.0])
    labels = np.array([1, 0, 1, 0])
    eer, _ = equal_error_rate(scores, labels)
    assert eer == pytest.approx(0.5, abs=0.01)


def test_eer_improves_with_separation():
    rng = np.random.default_rng(1)
    labels = np.array([1] * 2000 + [0] * 2000)
    prev = 1.0
    for shift in (0.0, 0.5, 1.0, 2.0, 4.0):
        scores = np.concatenate([
            rng.normal(shift, 1.0, 2000),
            rng.normal(0.0, 1.0, 2000),
        ])
        eer, _ = equal_error_rate(scores, labels)
        assert eer <= prev + 1e-6, "more separation must not worsen EER"
        prev = eer
    assert prev < 0.05


def test_eer_degenerate_inputs_are_nan():
    assert np.isnan(equal_error_rate(np.array([]), np.array([]))[0])
    assert np.isnan(equal_error_rate(np.array([1.0, 2.0]), np.array([1, 1]))[0])
    assert np.isnan(equal_error_rate(np.array([1.0, 2.0]), np.array([0, 0]))[0])


# --------------------------------------------------------- verification pairs
def test_verification_pairs_labels_and_count():
    emb = np.eye(4)
    ids = np.array([1, 1, 2, 2])
    scores, labels = verification_pairs(emb, ids)
    assert len(scores) == 6 == len(labels)       # C(4,2)
    assert labels.sum() == 2                     # (0,1) and (2,3)


def test_verification_eer_identical_embeddings_per_identity_is_zero():
    """Clusters that are identical within identity and orthogonal across -> EER 0."""
    emb = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    ids = np.array([1, 1, 2, 2])
    assert verification_eer(emb, ids) == pytest.approx(0.0, abs=1e-9)


def test_verification_eer_random_embeddings_near_chance():
    rng = np.random.default_rng(3)
    emb = rng.normal(size=(300, 32))
    ids = rng.integers(1, 11, size=300)
    eer = verification_eer(emb, ids)
    assert 0.35 < eer < 0.65, f"random embeddings should be near chance, got {eer}"


def test_verification_pairs_subsampling_is_deterministic():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(200, 8))
    ids = rng.integers(1, 5, size=200)
    a = verification_pairs(emb, ids, max_pairs=500, seed=4)
    b = verification_pairs(emb, ids, max_pairs=500, seed=4)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert len(a[0]) == 500


def test_verification_pairs_too_few_samples():
    scores, labels = verification_pairs(np.ones((1, 4)), np.array([1]))
    assert len(scores) == 0


# ------------------------------------------------------------------ helpers
def test_summarize_mean_std_and_nan_handling():
    mean, std = summarize([0.1, 0.2, 0.3])
    assert mean == pytest.approx(0.2)
    assert std == pytest.approx(np.std([0.1, 0.2, 0.3]))
    assert summarize([float("nan"), 0.4])[0] == pytest.approx(0.4)
    assert np.isnan(summarize([])[0])


def test_chance_level():
    assert chance_level(10) == pytest.approx(0.10)
    assert chance_level(64) == pytest.approx(1 / 64)


def test_top_k_rejects_k_below_one():
    with pytest.raises(ValueError, match="k must be >= 1"):
        top_k_accuracy(np.eye(3), np.arange(3), k=0)
