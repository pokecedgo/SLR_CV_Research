"""LSA64 filename parsing, including the inventory-based field-order proof."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from spt.datasets.base import DatasetError
from spt.datasets.lsa64 import LSA64Adapter

N_SIGNS, N_SIGNERS, N_REPS = 64, 10, 5


def make_tree(root: Path, order: str = "sign_signer_repetition", *, complete: bool = True) -> Path:
    """Create an empty-file LSA64-shaped tree with a given filename order."""
    root.mkdir(parents=True, exist_ok=True)
    signs = range(1, N_SIGNS + 1) if complete else range(1, 6)
    for s in signs:
        for p in range(1, N_SIGNERS + 1):
            for r in range(1, N_REPS + 1):
                fields = {"sign": s, "signer": p, "repetition": r}
                a, b, c = order.split("_")
                name = f"{fields[a]:03d}_{fields[b]:03d}_{fields[c]:03d}.mp4"
                (root / name).touch()
    return root


# ------------------------------------------------------------ order inference
def test_infers_sign_signer_repetition(tmp_path):
    root = make_tree(tmp_path / "lsa64")
    adapter = LSA64Adapter(root, field_order="auto")
    records = adapter.discover()

    assert adapter.resolved_order == "sign_signer_repetition"
    assert len(records) == 3200
    assert len({r.sign_id for r in records}) == 64
    assert len({r.signer_id for r in records}) == 10
    assert len({r.repetition for r in records}) == 5
    adapter.verify(records)


def test_infers_a_permuted_order_correctly(tmp_path):
    """If the real convention were signer-first, inference must still be right."""
    root = make_tree(tmp_path / "lsa64", order="signer_sign_repetition")
    adapter = LSA64Adapter(root, field_order="auto")
    records = adapter.discover()

    assert adapter.resolved_order == "signer_sign_repetition"
    adapter.verify(records)
    # The *first* filename field is the signer here, so file 001_007_003.mp4
    # must parse as signer 1, sign 7, repetition 3.
    rec = next(r for r in records if r.path.name == "001_007_003.mp4")
    assert (rec.sign_id, rec.signer_id, rec.repetition) == (7, 1, 3)


def test_explicit_order_overrides_inference(tmp_path):
    root = make_tree(tmp_path / "lsa64", order="sign_signer_repetition")
    adapter = LSA64Adapter(root, field_order="sign_signer_repetition")
    records = adapter.discover()
    assert adapter.resolved_order == "sign_signer_repetition"
    rec = next(r for r in records if r.path.name == "012_003_004.mp4")
    assert (rec.sign_id, rec.signer_id, rec.repetition) == (12, 3, 4)


def test_incomplete_download_cannot_be_inferred(tmp_path):
    """Partial data has the wrong cardinalities -- refuse rather than mislabel."""
    root = make_tree(tmp_path / "lsa64", complete=False)
    with pytest.raises(DatasetError, match="cannot infer"):
        LSA64Adapter(root, field_order="auto").discover()


def test_bad_field_order_name_rejected(tmp_path):
    with pytest.raises(DatasetError, match="field_order must be"):
        LSA64Adapter(tmp_path, field_order="nonsense")


# ----------------------------------------------------------------- discovery
def test_missing_root_raises(tmp_path):
    with pytest.raises(DatasetError, match="does not exist"):
        LSA64Adapter(tmp_path / "nope").discover()


def test_empty_root_raises(tmp_path):
    (tmp_path / "lsa64").mkdir()
    with pytest.raises(DatasetError, match="no video files"):
        LSA64Adapter(tmp_path / "lsa64").discover()


def test_unparseable_filename_raises(tmp_path):
    root = make_tree(tmp_path / "lsa64")
    (root / "random_clip.mp4").touch()
    with pytest.raises(DatasetError, match="filename pattern"):
        LSA64Adapter(root).discover()


def test_nested_directories_are_searched(tmp_path):
    """Archives sometimes nest videos one directory deep."""
    root = tmp_path / "lsa64"
    inner = root / "all"
    make_tree(inner)
    adapter = LSA64Adapter(root)
    assert len(adapter.discover()) == 3200


def test_hidden_and_non_video_files_ignored(tmp_path):
    root = make_tree(tmp_path / "lsa64")
    (root / "._001_001_001.mp4").touch()
    (root / "README.txt").write_text("notes")
    assert len(LSA64Adapter(root).discover()) == 3200


# ------------------------------------------------------------------ metadata
def test_verify_rejects_truncated_inventory(tmp_path):
    root = make_tree(tmp_path / "lsa64")
    (root / "001_001_001.mp4").unlink()
    adapter = LSA64Adapter(root, field_order="sign_signer_repetition")
    records = adapter.discover()
    with pytest.raises(DatasetError, match="expected 3200 clips"):
        adapter.verify(records)


def test_metadata_csv_has_expected_shape(tmp_path):
    root = make_tree(tmp_path / "lsa64")
    out = tmp_path / "metadata.csv"
    adapter = LSA64Adapter(root)
    records = adapter.write_metadata_csv(out)

    assert len(records) == 3200
    with out.open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3200
    assert set(rows[0]) == {
        "clip_id", "path", "sign_id", "signer_id", "repetition", "sign_label", "dataset",
    }
    # Paths are stored relative to the dataset root so the CSV stays portable.
    assert not rows[0]["path"].startswith("/")
    assert len({r["clip_id"] for r in rows}) == 3200
    assert rows[0]["dataset"] == "lsa64"


def test_clip_id_is_stable_and_unique(tmp_path):
    root = make_tree(tmp_path / "lsa64")
    records = LSA64Adapter(root).discover()
    ids = [r.clip_id for r in records]
    assert len(set(ids)) == len(ids)
    rec = next(r for r in records if r.path.name == "001_002_003.mp4")
    assert rec.clip_id == "lsa64_s001_p002_r003"


def test_video_record_row_keeps_path_relative(tmp_path):
    root = make_tree(tmp_path / "lsa64")
    rec = LSA64Adapter(root).discover()[0]
    row = rec.as_row(root=root)
    assert not row["path"].startswith("/")
    assert row["path"].endswith(".mp4")


def test_verify_detects_duplicate_clip_ids(tmp_path):
    root = make_tree(tmp_path / "lsa64")
    adapter = LSA64Adapter(root, field_order="sign_signer_repetition")
    records = adapter.discover()
    problems = adapter.verify(records + [records[0]], strict=False)
    assert any("duplicate" in p for p in problems)
