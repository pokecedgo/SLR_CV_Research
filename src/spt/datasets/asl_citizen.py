"""ASL Citizen adapter (Microsoft Research).

~52 signers, crowdsourced ASL, faces left unblurred. Chosen as the second
corpus because 52 identities makes the signer-identification task far less of a
toy than LSA64's 10, and because its licence does not carry the
linguistic-research-only restriction that the Public DGS Corpus does.

METADATA LIVES IN CSVs, NOT FILENAMES
-------------------------------------
Unlike LSA64 there is nothing to infer from the file names. The release ships
split CSVs (train/val/test) whose rows carry the participant, the gloss and the
video file. Column spellings have varied between releases, so this adapter
accepts several aliases and fails with the actual header it found rather than a
KeyError.

A TRAP WORTH KNOWING
--------------------
ASL Citizen's official splits are **signer-disjoint** -- a participant appears
in exactly one of train/val/test. That is the right design for benchmarking
sign recognition, and it is exactly wrong for signer identification: a model
cannot learn to recognise people it never trains on. So for the signer-ID task
the official splits must be ignored and our own built, which is what
`spt.splits.signer_id_held_out_signs` does. `official_split` is preserved on
every record so the published protocol stays reproducible for the recognition
side.

NOT YET VALIDATED AGAINST THE REAL RELEASE
------------------------------------------
This was written from the documented schema before the data was in hand. The
column aliases and the glob patterns are best-effort; run
`verify(strict=False)` on the real download first and reconcile anything it
reports.
"""

from __future__ import annotations

import csv
from pathlib import Path

from .base import DatasetAdapter, DatasetError, VideoRecord

#: Accepted spellings for each field, lowercased and stripped for matching.
COLUMN_ALIASES = {
    "participant": ("participant id", "participantid", "participant",
                    "signer id", "signer", "user id"),
    "gloss": ("gloss", "sign", "label", "asl-lex code", "asllex code"),
    "video": ("video file", "video_file", "videofile", "filename",
              "file", "video", "path"),
}

SPLIT_FILES = {
    "train": ("train.csv", "ASL_Citizen_train.csv", "splits/train.csv"),
    "val": ("val.csv", "ASL_Citizen_val.csv", "splits/val.csv"),
    "test": ("test.csv", "ASL_Citizen_test.csv", "splits/test.csv"),
}


def _resolve_columns(header: list[str]) -> dict[str, str]:
    """Map our field names onto whatever this release calls them."""
    lowered = {h.strip().lower(): h for h in header}
    resolved: dict[str, str] = {}
    for field, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lowered:
                resolved[field] = lowered[alias]
                break
    missing = set(COLUMN_ALIASES) - set(resolved)
    if missing:
        raise DatasetError(
            f"ASL Citizen CSV is missing column(s) for {sorted(missing)}.\n"
            f"  header found: {header}\n"
            f"  accepted aliases: "
            + "; ".join(f"{k}={list(v)}" for k, v in COLUMN_ALIASES.items()
                        if k in missing)
        )
    return resolved


class ASLCitizenAdapter(DatasetAdapter):
    name = "asl_citizen"
    # Deliberately unset: the gloss vocabulary and participant count depend on
    # which release and which gloss filter is applied, so a hard-coded
    # expectation would produce false verification failures.
    n_signs = None
    n_signers = None
    n_repetitions = None
    video_suffixes = (".mp4", ".webm", ".mov")

    def __init__(self, root: Path | str, min_clips_per_signer: int = 0,
                 glosses: list[str] | None = None):
        super().__init__(root)
        self.min_clips_per_signer = min_clips_per_signer
        self.glosses = set(glosses) if glosses else None
        self.sign_vocab: dict[str, int] = {}
        self.signer_vocab: dict[str, int] = {}

    # ------------------------------------------------------------- discovery
    def _split_csvs(self) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for split, candidates in SPLIT_FILES.items():
            for cand in candidates:
                p = self.root / cand
                if p.exists():
                    found[split] = p
                    break
        if not found:
            # Fall back to any CSV that looks like a split table.
            for p in sorted(self.root.glob("*.csv")):
                found[p.stem.lower()] = p
        if not found:
            raise DatasetError(
                f"no split CSVs under {self.root}. Expected one of "
                f"{[c[0] for c in SPLIT_FILES.values()]}."
            )
        return found

    def _video_index(self) -> dict[str, Path]:
        """Basename -> path, so CSV entries resolve wherever videos live."""
        index: dict[str, Path] = {}
        for p in self.root.rglob("*"):
            if p.is_file() and p.suffix.lower() in self.video_suffixes:
                index.setdefault(p.name, p)
                index.setdefault(p.stem, p)
        return index

    def discover(self) -> list[VideoRecord]:
        if not self.root.exists():
            raise DatasetError(f"ASL Citizen root {self.root} does not exist")

        videos = self._video_index()
        rows: list[tuple[str, str, str, str]] = []  # participant, gloss, video, split

        for split, path in self._split_csvs().items():
            with path.open(newline="", encoding="utf-8-sig") as fh:
                reader = csv.DictReader(fh)
                if not reader.fieldnames:
                    raise DatasetError(f"{path} has no header row")
                cols = _resolve_columns(list(reader.fieldnames))
                for row in reader:
                    rows.append((
                        str(row[cols["participant"]]).strip(),
                        str(row[cols["gloss"]]).strip(),
                        str(row[cols["video"]]).strip(),
                        split,
                    ))

        if not rows:
            raise DatasetError("split CSVs contained no rows")

        if self.glosses:
            rows = [r for r in rows if r[1] in self.glosses]
            if not rows:
                raise DatasetError(
                    f"no rows left after filtering to {len(self.glosses)} gloss(es)"
                )

        if self.min_clips_per_signer:
            from collections import Counter

            counts = Counter(r[0] for r in rows)
            keep = {s for s, n in counts.items() if n >= self.min_clips_per_signer}
            rows = [r for r in rows if r[0] in keep]
            if not rows:
                raise DatasetError(
                    f"no signer has >= {self.min_clips_per_signer} clips"
                )

        # Stable integer ids, assigned in sorted order so they are reproducible.
        self.sign_vocab = {g: i + 1 for i, g in enumerate(sorted({r[1] for r in rows}))}
        self.signer_vocab = {s: i + 1 for i, s in enumerate(sorted({r[0] for r in rows}))}

        # `repetition` is synthesised: ASL Citizen has no fixed repeat count, so
        # it is the occurrence index of this (gloss, participant) pair.
        from collections import defaultdict

        seen: dict[tuple[str, str], int] = defaultdict(int)
        records: list[VideoRecord] = []
        missing: list[str] = []

        for participant, gloss, video, split in sorted(rows):
            path = videos.get(video) or videos.get(Path(video).name) \
                or videos.get(Path(video).stem)
            if path is None:
                missing.append(video)
                continue
            key = (gloss, participant)
            seen[key] += 1
            records.append(VideoRecord(
                path=path,
                sign_id=self.sign_vocab[gloss],
                signer_id=self.signer_vocab[participant],
                repetition=seen[key],
                sign_label=gloss,
                dataset=self.name,
            ))

        if missing and not records:
            raise DatasetError(
                f"none of the {len(missing)} CSV video entries matched a file "
                f"under {self.root}; e.g. {missing[:3]}"
            )
        if missing:
            print(f"[asl_citizen] warning: {len(missing)} CSV rows had no matching "
                  f"video file, e.g. {missing[:3]}")

        self.official_splits = {r[2]: r[3] for r in rows}
        return records

    def sign_labels(self) -> dict[int, str]:
        return {i: g for g, i in self.sign_vocab.items()}
