"""Subset definitions must match their published sources exactly."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from spt import layout
from spt.subsets import SubsetError, load_subsets

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE = REPO_ROOT / "tests" / "reference" / "islr_landmark_subsets.py"


def _load_reference():
    """Import the vendored dos Santos subset module (MIT, see its LICENSE)."""
    spec = importlib.util.spec_from_file_location("islr_reference", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def subsets():
    """Resolved against the committed, auto-generated face_regions.yaml.

    No face index is ever hand-written in this repo -- see
    scripts/derive_face_regions.py and tests/test_face_regions.py.
    """
    return load_subsets()


@pytest.fixture(scope="module")
def reference():
    return _load_reference()


# ----------------------------------------------------------------- provenance
@pytest.mark.parametrize(
    "our_name, ref_func",
    [
        ("all_543", "all_landmarks"),
        ("dos_santos_118", "subset_1st"),
        ("dos_santos_80", "subset_2nd"),
        ("dos_santos_75", "subset_arcanjo"),
    ],
)
def test_verbatim_subsets_match_reference_exactly(subsets, reference, our_name, ref_func):
    """Index list AND order must match the published implementation."""
    expected = getattr(reference, ref_func)()
    assert list(subsets[our_name].indices) == expected, (
        f"{our_name} diverges from islr-subset {ref_func}(); "
        "configs/subsets.yaml was transcribed incorrectly"
    )


def test_lab_68_matches_laines_plus_derived_point(subsets, reference):
    """lab_68 is the 67 Laines source points plus one derived chest midpoint."""
    sub = subsets["lab_68"]
    assert list(sub.indices) == reference.subset_laines()
    assert len(sub.indices) == 67
    assert sub.derived == ("chest_midpoint",)
    assert sub.n_points == 68


@pytest.mark.parametrize(
    "name, n_points",
    [
        ("all_543", 543),
        ("lab_68", 68),
        ("dos_santos_118", 118),
        ("dos_santos_80", 80),
        ("dos_santos_75", 75),
        ("body_hands_no_face", 62),
        ("hands_only", 42),
        ("hands_plus_shoulders", 44),
        ("one_hand_21", 21),
        ("fingertips_10", 10),
        ("wrists_2", 2),
    ],
)
def test_expected_cardinalities(subsets, name, n_points):
    assert subsets[name].n_points == n_points


# -------------------------------------------------------------------- hygiene
def test_all_indices_in_range_and_unique(subsets):
    for name, sub in subsets.items():
        assert len(set(sub.indices)) == len(sub.indices), f"{name} has duplicate indices"
        assert all(0 <= i < layout.N_TOTAL for i in sub.indices), f"{name} out of range"


def test_no_face_subsets_really_have_no_face(subsets):
    for name in ("dos_santos_75", "body_hands_no_face", "hands_only",
                 "one_hand_21", "fingertips_10", "wrists_2", "hands_plus_shoulders"):
        assert subsets[name].n_face == 0, f"{name} unexpectedly contains face points"


def test_ablation_ladder_is_strictly_nested(subsets):
    """Each bh_plus_* must be a strict superset of the trunk, differing only in face."""
    trunk = set(subsets["body_hands_no_face"].indices)
    for name in ("bh_plus_lips", "bh_plus_eyebrows", "bh_plus_eyes", "bh_plus_full_face"):
        got = set(subsets[name].indices)
        assert trunk < got, f"{name} is not a strict superset of the trunk"
        added = got - trunk
        assert all(layout.region_of(i) == "face" for i in added), (
            f"{name} adds non-face points {sorted(i for i in added if layout.region_of(i) != 'face')}"
        )


def test_every_subset_documented(subsets):
    for name, sub in subsets.items():
        assert sub.comment, f"{name} has no comment in subsets.yaml"


def test_shoulder_indices_are_where_layout_claims():
    assert layout.LEFT_SHOULDER == 500
    assert layout.RIGHT_SHOULDER == 501
    assert layout.describe(500) == "pose:left_shoulder"
    assert layout.describe(501) == "pose:right_shoulder"


def test_fingertips_are_actual_fingertips():
    for idx in (472, 476, 480, 484, 488):
        assert layout.describe(idx).endswith("_tip"), layout.describe(idx)
    for idx in (526, 530, 534, 538, 542):
        assert layout.describe(idx).endswith("_tip"), layout.describe(idx)


# ------------------------------------------------------------------- failures
def test_unknown_face_region_raises():
    with pytest.raises(SubsetError, match="unknown face_region"):
        load_subsets(face_regions={"lips": [0]})


def test_out_of_range_index_raises(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("subsets:\n  x:\n    comment: bad\n    include:\n      - indices: [9999]\n")
    with pytest.raises(SubsetError, match="out of range"):
        load_subsets(path=bad, face_regions={})


def test_circular_ref_raises(tmp_path):
    bad = tmp_path / "circ.yaml"
    bad.write_text(
        "subsets:\n"
        "  a:\n    comment: a\n    include:\n      - ref: b\n"
        "  b:\n    comment: b\n    include:\n      - ref: a\n"
    )
    with pytest.raises(SubsetError, match="circular"):
        load_subsets(path=bad, face_regions={})


def test_pose_index_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown pose landmark"):
        layout.pose_index("left_elbowe")


def test_region_of_rejects_out_of_range():
    with pytest.raises(ValueError, match="out of range"):
        layout.region_of(layout.N_TOTAL)


def test_region_counts_sum_to_real_point_total(subsets):
    for name, sub in subsets.items():
        assert sum(sub.region_counts.values()) == len(sub.indices), name
