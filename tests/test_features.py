"""Normalization, derived points, subset selection, resampling, trimming."""

from __future__ import annotations

import numpy as np
import pytest

from spt import layout
from spt.features import (
    chest_midpoint,
    impute_linear,
    motion_energy,
    normalize,
    resample_mask,
    resample_time,
    select_subset,
    shoulder_frame,
    trim_idle,
)
from spt.subsets import load_subsets

N = layout.N_TOTAL
LS, RS = layout.LEFT_SHOULDER, layout.RIGHT_SHOULDER


def make_clip(T=10, *, shoulders=True, shoulder_width=0.2, centre=(0.5, 0.4)):
    """A synthetic clip with everything observed unless stated."""
    coords = np.zeros((T, N, 3), dtype=np.float32)
    mask = np.ones((T, N), dtype=bool)
    cx, cy = centre
    coords[:, :, 0] = cx
    coords[:, :, 1] = cy
    coords[:, LS, 0] = cx + shoulder_width / 2
    coords[:, RS, 0] = cx - shoulder_width / 2
    coords[:, LS, 1] = cy
    coords[:, RS, 1] = cy
    if not shoulders:
        mask[:, [LS, RS]] = False
        coords[:, [LS, RS], :] = np.nan
    return coords, mask


# ------------------------------------------------------------- normalization
def test_normalization_centres_shoulders_at_origin():
    coords, mask = make_clip()
    out, report = normalize(coords, mask)
    mid = (out[:, LS, :2] + out[:, RS, :2]) / 2
    assert np.allclose(mid, 0.0, atol=1e-5)
    assert not report.fallback_used
    assert report.shoulder_coverage == 1.0


def test_normalization_scales_shoulder_width_to_one():
    coords, mask = make_clip(shoulder_width=0.2)
    out, _ = normalize(coords, mask)
    width = np.linalg.norm(out[:, LS, :2] - out[:, RS, :2], axis=1)
    assert np.allclose(width, 1.0, atol=1e-5)


def test_normalization_is_invariant_to_position_and_scale():
    """The whole point: two clips differing only in position/size must match."""
    a, ma = make_clip(shoulder_width=0.2, centre=(0.5, 0.4))
    b, mb = make_clip(shoulder_width=0.4, centre=(0.2, 0.8))
    na, _ = normalize(a, ma)
    nb, _ = normalize(b, mb)
    assert np.allclose(na[:, :, :2], nb[:, :, :2], atol=1e-5)


def test_normalization_preserves_nan_for_missing():
    coords, mask = make_clip()
    mask[:, 468:489] = False           # left hand absent
    coords[:, 468:489, :] = np.nan
    out, _ = normalize(coords, mask)
    assert np.isnan(out[:, 468:489, :]).all()
    assert np.isfinite(out[:, RS, :]).all()


def test_missing_shoulders_backfill_from_nearest_frame():
    coords, mask = make_clip(T=10)
    mask[3:6, [LS, RS]] = False
    coords[3:6, [LS, RS], :] = np.nan
    _, _, report = shoulder_frame(coords, mask)
    assert report.frames_with_shoulders == 7
    assert report.frames_backfilled == 3
    assert not report.fallback_used


def test_no_shoulders_at_all_triggers_flagged_fallback():
    coords, mask = make_clip(shoulders=False)
    out, report = normalize(coords, mask)
    assert report.fallback_used
    assert report.frames_with_shoulders == 0
    assert np.isfinite(out[:, 0, :]).all(), "non-shoulder points should still be finite"


def test_degenerate_shoulder_width_treated_as_unusable():
    """Signer fully side-on: shoulders coincide, so scale is unusable."""
    coords, mask = make_clip(shoulder_width=0.0)
    _, report = normalize(coords, mask)
    assert report.fallback_used


# --------------------------------------------------------------- derived point
def test_chest_midpoint_is_between_shoulders():
    coords, mask = make_clip(shoulder_width=0.2, centre=(0.5, 0.4))
    point, ok = chest_midpoint(coords, mask)
    assert ok.all()
    assert np.allclose(point[:, 0], 0.5, atol=1e-6)
    assert np.allclose(point[:, 1], 0.4, atol=1e-6)


def test_chest_midpoint_missing_when_shoulders_missing():
    coords, mask = make_clip(shoulders=False)
    point, ok = chest_midpoint(coords, mask)
    assert not ok.any()
    assert np.isnan(point).all()


# ------------------------------------------------------------ subset selection
@pytest.fixture(scope="module")
def subsets():
    return load_subsets()


def test_select_subset_shapes_match_n_points(subsets):
    coords, mask = make_clip(T=7)
    for name, sub in subsets.items():
        c, m = select_subset(coords, mask, sub)
        assert c.shape == (7, sub.n_points, 3), name
        assert m.shape == (7, sub.n_points), name


def test_select_subset_appends_derived_last(subsets):
    coords, mask = make_clip(T=5)
    sub = subsets["lab_68"]
    c, _ = select_subset(coords, mask, sub)
    expected_mid = (coords[:, LS, :] + coords[:, RS, :]) / 2
    assert np.allclose(c[:, -1, :], expected_mid, atol=1e-6)


def test_select_subset_picks_the_right_landmarks(subsets):
    """Give each landmark a unique x so selection is verifiable."""
    coords, mask = make_clip(T=3)
    coords[:, :, 0] = np.arange(N, dtype=np.float32)
    sub = subsets["dos_santos_75"]
    c, _ = select_subset(coords, mask, sub)
    assert c[0, :, 0].tolist() == [float(i) for i in sub.indices]


def test_hands_only_excludes_face_and_pose(subsets):
    coords, mask = make_clip(T=3)
    mask[:] = False
    mask[:, 468:489] = True
    mask[:, 522:543] = True
    _, m = select_subset(coords, mask, subsets["hands_only"])
    assert m.all(), "hands_only should select exactly the observed hand points"


# -------------------------------------------------------------------- imputation
def test_impute_linear_fills_interior_gap():
    coords = np.zeros((5, 1, 3), dtype=np.float32)
    mask = np.ones((5, 1), dtype=bool)
    coords[:, 0, 0] = [0.0, np.nan, np.nan, 3.0, 4.0]
    mask[1:3, 0] = False
    out = impute_linear(coords, mask)
    assert out[:, 0, 0].tolist() == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0])


def test_impute_linear_edge_holds():
    coords = np.zeros((4, 1, 3), dtype=np.float32)
    mask = np.ones((4, 1), dtype=bool)
    coords[:, 0, 0] = [np.nan, 1.0, 2.0, np.nan]
    mask[[0, 3], 0] = False
    out = impute_linear(coords, mask)
    assert out[0, 0, 0] == pytest.approx(1.0)
    assert out[3, 0, 0] == pytest.approx(2.0)


def test_impute_never_observed_landmark_becomes_zero():
    coords = np.full((4, 1, 3), np.nan, dtype=np.float32)
    mask = np.zeros((4, 1), dtype=bool)
    out = impute_linear(coords, mask)
    assert np.all(out == 0.0)
    assert np.isfinite(out).all()


# ------------------------------------------------------------------ resampling
@pytest.mark.parametrize("T, n_out", [(10, 32), (60, 32), (32, 32), (1, 16), (3, 100)])
def test_resample_time_output_length(T, n_out):
    arr = np.random.default_rng(0).normal(size=(T, 5, 3)).astype(np.float32)
    assert resample_time(arr, n_out).shape == (n_out, 5, 3)


def test_resample_time_preserves_endpoints():
    arr = np.linspace(0, 1, 10, dtype=np.float32).reshape(10, 1, 1)
    out = resample_time(arr, 25)
    assert out[0, 0, 0] == pytest.approx(0.0)
    assert out[-1, 0, 0] == pytest.approx(1.0)


def test_resample_time_is_linear_on_a_ramp():
    arr = np.arange(11, dtype=np.float32).reshape(11, 1, 1)
    out = resample_time(arr, 21)
    assert out[:, 0, 0] == pytest.approx(np.linspace(0, 10, 21), abs=1e-5)


def test_resample_mask_length_and_dtype():
    mask = np.array([[True], [False], [True], [True]])
    out = resample_mask(mask, 8)
    assert out.shape == (8, 1) and out.dtype == bool


# -------------------------------------------------------------------- trimming
def test_motion_energy_zero_for_static_clip():
    coords, mask = make_clip(T=12)
    assert np.allclose(motion_energy(coords, mask), 0.0)


def test_trim_idle_removes_static_head_and_tail():
    coords, mask = make_clip(T=40)
    # Frames 15..25 have moving hands; the rest are static.
    for t in range(15, 26):
        coords[t, 468:489, 0] += 0.02 * (t - 15)
        coords[t, 522:543, 0] += 0.02 * (t - 15)
    start, end = trim_idle(coords, mask)
    assert start > 5, f"did not trim the static head (start={start})"
    assert end < 38, f"did not trim the static tail (end={end})"
    assert start < 15 < end


def test_trim_idle_never_returns_empty_range():
    coords, mask = make_clip(T=30)
    start, end = trim_idle(coords, mask)
    assert end - start >= 4


def test_trim_idle_short_clip_untouched():
    coords, mask = make_clip(T=5)
    assert trim_idle(coords, mask) == (0, 5)


def test_resample_time_rejects_non_positive_length():
    with pytest.raises(ValueError, match="n_out must be >= 1"):
        resample_time(np.zeros((4, 2, 3), dtype=np.float32), 0)
