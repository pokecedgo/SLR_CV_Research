"""ASL Citizen adapter, against synthetic releases.

The real data is not downloaded yet, so these pin the contract: column aliasing,
id assignment, the synthesised repetition index, and the signer-disjoint-splits
trap. When the real release arrives, run the adapter on it and reconcile any
difference here rather than loosening the tests.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from spt.datasets import REGISTRY
from spt.datasets.asl_citizen import ASLCitizenAdapter
from spt.datasets.base import DatasetError

SIGNERS = [f"P{i:03d}" for i in range(1, 6)]
GLOSSES = ["HELLO", "THANK_YOU", "LATE", "NOT_YET"]


def build_release(root: Path, *, header=None, nest_videos=False,
                  missing_video=False) -> Path:
    """A miniature ASL Citizen release: split CSVs plus video files."""
    root.mkdir(parents=True, exist_ok=True)
    header = header or ["Participant ID", "Video file", "Gloss"]
    vid_dir = root / "videos" if nest_videos else root
    vid_dir.mkdir(parents=True, exist_ok=True)

    # Official splits are signer-disjoint, as in the real release.
    assignment = {"train": SIGNERS[:3], "val": SIGNERS[3:4], "test": SIGNERS[4:]}
    for split, signers in assignment.items():
        rows = []
        for s in signers:
            for g in GLOSSES:
                for rep in range(2):
                    name = f"{s}_{g}_{rep}.mp4"
                    rows.append({header[0]: s, header[1]: name, header[2]: g})
                    if not missing_video:
                        (vid_dir / name).touch()
        with (root / f"{split}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=header)
            w.writeheader()
            w.writerows(rows)
    return root


# ------------------------------------------------------------------ registry
def test_registered_and_not_a_stub():
    assert REGISTRY["asl_citizen"] is ASLCitizenAdapter
    assert not ASLCitizenAdapter.__module__.endswith("stubs")


# ------------------------------------------------------------------ discovery
def test_discovers_every_clip(tmp_path):
    root = build_release(tmp_path / "aslc")
    records = ASLCitizenAdapter(root).discover()
    assert len(records) == len(SIGNERS) * len(GLOSSES) * 2
    assert {r.dataset for r in records} == {"asl_citizen"}


def test_ids_are_contiguous_and_stable(tmp_path):
    root = build_release(tmp_path / "aslc")
    a = ASLCitizenAdapter(root)
    records = a.discover()
    assert sorted(a.signer_vocab.values()) == list(range(1, len(SIGNERS) + 1))
    assert sorted(a.sign_vocab.values()) == list(range(1, len(GLOSSES) + 1))
    # Re-running must give identical ids, or results stop being comparable.
    again = ASLCitizenAdapter(root).discover()
    assert [(r.sign_id, r.signer_id) for r in records] == \
           [(r.sign_id, r.signer_id) for r in again]


def test_sign_labels_round_trip(tmp_path):
    root = build_release(tmp_path / "aslc")
    a = ASLCitizenAdapter(root)
    a.discover()
    labels = a.sign_labels()
    assert set(labels.values()) == set(GLOSSES)


def test_repetition_is_per_gloss_signer_occurrence(tmp_path):
    root = build_release(tmp_path / "aslc")
    records = ASLCitizenAdapter(root).discover()
    for (sign, signer) in {(r.sign_id, r.signer_id) for r in records}:
        reps = sorted(r.repetition for r in records
                      if r.sign_id == sign and r.signer_id == signer)
        assert reps == [1, 2], "repetition must count occurrences from 1"


def test_videos_found_when_nested(tmp_path):
    root = build_release(tmp_path / "aslc", nest_videos=True)
    assert len(ASLCitizenAdapter(root).discover()) == len(SIGNERS) * len(GLOSSES) * 2


# ------------------------------------------------------------ column aliases
@pytest.mark.parametrize("header", [
    ["Participant ID", "Video file", "Gloss"],
    ["participant", "filename", "sign"],
    ["Signer ID", "video", "label"],
])
def test_accepts_known_column_spellings(tmp_path, header):
    root = build_release(tmp_path / f"aslc_{header[0]}", header=header)
    assert len(ASLCitizenAdapter(root).discover()) > 0


def test_unknown_columns_report_the_actual_header(tmp_path):
    root = build_release(tmp_path / "aslc", header=["who", "what", "which"])
    with pytest.raises(DatasetError) as exc:
        ASLCitizenAdapter(root).discover()
    msg = str(exc.value)
    assert "header found" in msg
    assert "who" in msg, "the error must show the real header, not just fail"


# ---------------------------------------------------------------- filtering
def test_gloss_filter(tmp_path):
    root = build_release(tmp_path / "aslc")
    records = ASLCitizenAdapter(root, glosses=["LATE", "NOT_YET"]).discover()
    assert {r.sign_label for r in records} == {"LATE", "NOT_YET"}


def test_min_clips_per_signer_filter(tmp_path):
    root = build_release(tmp_path / "aslc")
    # Every signer has 8 clips here, so a threshold of 99 removes everyone.
    with pytest.raises(DatasetError, match="no signer has"):
        ASLCitizenAdapter(root, min_clips_per_signer=99).discover()


def test_empty_gloss_filter_raises(tmp_path):
    root = build_release(tmp_path / "aslc")
    with pytest.raises(DatasetError, match="no rows left"):
        ASLCitizenAdapter(root, glosses=["NOT_A_GLOSS"]).discover()


# ------------------------------------------------------------------ failures
def test_missing_root(tmp_path):
    with pytest.raises(DatasetError, match="does not exist"):
        ASLCitizenAdapter(tmp_path / "nope").discover()


def test_no_csvs(tmp_path):
    (tmp_path / "aslc").mkdir()
    with pytest.raises(DatasetError, match="no split CSVs"):
        ASLCitizenAdapter(tmp_path / "aslc").discover()


def test_csv_rows_with_no_video_files(tmp_path):
    root = build_release(tmp_path / "aslc", missing_video=True)
    with pytest.raises(DatasetError, match="matched a file"):
        ASLCitizenAdapter(root).discover()


# ------------------------------------------------- the signer-disjoint trap
def test_official_splits_are_signer_disjoint_so_unusable_for_signer_id(tmp_path):
    """Documents exactly why our own splits are required for identification.

    ASL Citizen puts each participant in one official partition. Training on
    the official train split and testing signer ID on the official test split
    would ask the model to name people it has never seen -- unlearnable by
    construction, and a quiet source of a near-zero result.
    """
    root = build_release(tmp_path / "aslc")
    a = ASLCitizenAdapter(root)
    a.discover()
    by_split: dict[str, set[str]] = {}
    for video, split in a.official_splits.items():
        by_split.setdefault(split, set()).add(video.split("_")[0])
    assert set(by_split) == {"train", "val", "test"}
    assert not (by_split["train"] & by_split["test"]), (
        "fixture must reproduce the real release's signer-disjoint splits"
    )


def test_custom_signer_id_split_is_learnable(tmp_path):
    """Our split keeps every signer in training, which is the whole point."""
    import pandas as pd

    from spt.splits import build_splits

    root = build_release(tmp_path / "aslc")
    records = ASLCitizenAdapter(root).discover()
    df = pd.DataFrame([r.as_row(root=root) for r in records])

    (split,) = build_splits(df, "signer_id_held_out_signs",
                            n_test_signs=1, n_val_signs=1, n_folds=1)
    train_signers = set(df.iloc[split.train].signer_id)
    test_signers = set(df.iloc[split.test].signer_id)
    assert test_signers <= train_signers
    assert not (set(df.iloc[split.train].sign_id) & set(df.iloc[split.test].sign_id))
