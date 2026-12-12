"""The committed face_regions.yaml must never drift from the installed MediaPipe.

configs/face_regions.yaml is committed so the exact indices behind published
results stay auditable from a fresh clone. The risk of committing generated
data is staleness, so this test re-derives it and compares. If MediaPipe
changes its FaceMesh topology, or someone edits the file by hand, this fails.
"""

from __future__ import annotations

import pytest

from spt.subsets import SubsetError, load_face_regions

mp_solutions = pytest.importorskip(
    "mediapipe.python.solutions", reason="mediapipe not installed"
)


def _flatten(connections) -> set[int]:
    verts: set[int] = set()
    for a, b in connections:
        verts.add(int(a))
        verts.add(int(b))
    return {v for v in verts if v < 468}


@pytest.fixture(scope="module")
def committed():
    return load_face_regions()


@pytest.fixture(scope="module")
def fmc():
    from mediapipe.python.solutions import face_mesh_connections

    return face_mesh_connections


@pytest.mark.parametrize(
    "region, constant",
    [
        ("lips", "FACEMESH_LIPS"),
        ("left_eye", "FACEMESH_LEFT_EYE"),
        ("right_eye", "FACEMESH_RIGHT_EYE"),
        ("left_eyebrow", "FACEMESH_LEFT_EYEBROW"),
        ("right_eyebrow", "FACEMESH_RIGHT_EYEBROW"),
        ("face_oval", "FACEMESH_FACE_OVAL"),
    ],
)
def test_committed_matches_installed_mediapipe(committed, fmc, region, constant):
    expected = _flatten(getattr(fmc, constant))
    assert set(committed[region]) == expected, (
        f"configs/face_regions.yaml '{region}' disagrees with mediapipe "
        f"{constant}. Re-run `python scripts/derive_face_regions.py`."
    )


def test_composite_regions_are_consistent(committed):
    assert set(committed["eyes"]) == set(committed["left_eye"]) | set(committed["right_eye"])
    assert set(committed["eyebrows"]) == (
        set(committed["left_eyebrow"]) | set(committed["right_eyebrow"])
    )
    assert committed["full_face"] == list(range(468))


def test_expected_region_sizes(committed):
    """Guards against a silently truncated regeneration."""
    assert len(committed["lips"]) == 40
    assert len(committed["left_eye"]) == 16
    assert len(committed["right_eye"]) == 16
    assert len(committed["eyes"]) == 32
    assert len(committed["eyebrows"]) == 20


def test_all_face_indices_within_holistic_face_model(committed):
    """Holistic emits 468 face points; refined-iris indices (>=468) must be gone."""
    for region, idx in committed.items():
        assert all(0 <= i < 468 for i in idx), f"{region} has out-of-range indices"


def test_missing_file_gives_actionable_error(tmp_path):
    with pytest.raises(SubsetError, match="derive_face_regions"):
        load_face_regions(tmp_path / "absent.yaml")
