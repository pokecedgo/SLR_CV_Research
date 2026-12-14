"""Dataset adapter interface.

Adding a dataset means implementing `discover()` and declaring the expected
(n_signs, n_signers, n_repetitions). Everything downstream -- extraction,
splits, training -- consumes only `VideoRecord` and the metadata CSV, so no
other module needs to know which corpus is in use.
"""

from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

#: Column order of the metadata CSV. Downstream code reads these by name, but
#: the order is fixed so a diff of two corpora's metadata lines up.
METADATA_COLUMNS = [
    "clip_id", "path", "sign_id", "signer_id", "repetition", "sign_label", "dataset",
]


@dataclass(frozen=True)
class VideoRecord:
    """One video clip: a (sign, signer, repetition) triple on disk."""

    path: Path
    sign_id: int
    signer_id: int
    repetition: int
    sign_label: str = ""
    dataset: str = ""

    @property
    def clip_id(self) -> str:
        """Stable identifier, independent of absolute path."""
        return f"{self.dataset}_s{self.sign_id:03d}_p{self.signer_id:03d}_r{self.repetition:03d}"

    def as_row(self, root: Path | None = None) -> dict:
        path = self.path
        if root is not None:
            try:
                path = self.path.relative_to(root)
            except ValueError:
                pass
        return {
            "clip_id": self.clip_id,
            "path": str(path),
            "sign_id": self.sign_id,
            "signer_id": self.signer_id,
            "repetition": self.repetition,
            "sign_label": self.sign_label,
            "dataset": self.dataset,
        }


class DatasetError(RuntimeError):
    pass


class DatasetAdapter(ABC):
    """Base class for corpus adapters."""

    name: str = "unnamed"
    #: Expected counts. Used to verify the discovered inventory; None = unknown.
    n_signs: int | None = None
    n_signers: int | None = None
    n_repetitions: int | None = None
    video_suffixes: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv", ".webm")

    def __init__(self, root: Path | str):
        self.root = Path(root).expanduser().resolve()

    @abstractmethod
    def discover(self) -> list[VideoRecord]:
        """Find every clip under `self.root` and parse its metadata."""

    def sign_labels(self) -> dict[int, str]:
        """Optional sign_id -> human-readable gloss."""
        return {}

    # -------------------------------------------------------------- validation
    def verify(self, records: list[VideoRecord], *, strict: bool = True) -> list[str]:
        """Check the inventory looks like the documented corpus.

        Returns a list of human-readable problems. Raises if `strict`.
        """
        problems: list[str] = []
        if not records:
            problems.append(f"no videos found under {self.root}")
            if strict:
                raise DatasetError("; ".join(problems))
            return problems

        signs = {r.sign_id for r in records}
        signers = {r.signer_id for r in records}
        reps = {r.repetition for r in records}

        for label, got, want in (
            ("signs", signs, self.n_signs),
            ("signers", signers, self.n_signers),
            ("repetitions", reps, self.n_repetitions),
        ):
            if want is not None and len(got) != want:
                problems.append(
                    f"expected {want} distinct {label}, found {len(got)} "
                    f"(min={min(got)}, max={max(got)})"
                )

        dupes = [k for k, v in Counter(r.clip_id for r in records).items() if v > 1]
        if dupes:
            problems.append(f"{len(dupes)} duplicate clip_ids, e.g. {dupes[:3]}")

        if self.n_signs and self.n_signers and self.n_repetitions:
            expected_total = self.n_signs * self.n_signers * self.n_repetitions
            if len(records) != expected_total:
                problems.append(f"expected {expected_total} clips, found {len(records)}")

            # Every (sign, signer) cell should hold the full set of repetitions.
            cells = Counter((r.sign_id, r.signer_id) for r in records)
            ragged = {c: n for c, n in cells.items() if n != self.n_repetitions}
            if ragged:
                sample = list(ragged.items())[:3]
                problems.append(
                    f"{len(ragged)} (sign, signer) cells do not have "
                    f"{self.n_repetitions} repetitions, e.g. {sample}"
                )

        if problems and strict:
            raise DatasetError(
                f"{self.name} inventory failed verification:\n  - "
                + "\n  - ".join(problems)
            )
        return problems

    # ---------------------------------------------------------------- metadata
    def write_metadata_csv(self, out_path: Path | str, *, strict: bool = True) -> list[VideoRecord]:
        records = sorted(
            self.discover(), key=lambda r: (r.sign_id, r.signer_id, r.repetition)
        )
        self.verify(records, strict=strict)

        labels = self.sign_labels()
        if labels:
            records = [
                VideoRecord(**{**asdict(r), "path": r.path,
                               "sign_label": labels.get(r.sign_id, r.sign_label)})
                for r in records
            ]

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=METADATA_COLUMNS)
            writer.writeheader()
            for r in records:
                writer.writerow(r.as_row(root=self.root))
        return records
