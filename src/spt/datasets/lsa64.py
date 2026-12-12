"""LSA64 adapter (Argentinian Sign Language, Ronchetti et al. 2016).

64 signs x 10 signers x 5 repetitions = 3200 videos, 1920x1080 @ 60fps.
Licensed CC BY-NC-SA 4.0 -- see docs/LSA64_LICENSE_NOTES.md.

FILENAME ORDER
--------------
The official dataset page does not document the filename convention, so this
adapter does not hard-code one. Filenames carry three zero-padded integers
(e.g. `001_002_003.mp4`). Because the three fields have *distinct*
cardinalities -- 64 signs, 10 signers, 5 repetitions -- the assignment of
field position to meaning is uniquely determined by the file inventory itself.

`field_order: auto` (the default) infers it by counting distinct values per
position and matching against (64, 10, 5). That is a proof from the data, not
a guess. Set `field_order` explicitly (e.g. "sign_signer_repetition") to
override, which also makes the expected order assertable in tests.

The archive's own README is additionally parsed when present and recorded in
the run log for cross-checking.
"""

from __future__ import annotations

import re
from pathlib import Path

from .base import DatasetAdapter, DatasetError, VideoRecord

FILENAME_RE = re.compile(r"^(\d+)[_-](\d+)[_-](\d+)$")

FIELD_NAMES = ("sign", "signer", "repetition")

#: Accepted explicit orders, mapping name -> position of each field.
KNOWN_ORDERS = {
    "sign_signer_repetition": (0, 1, 2),
    "signer_sign_repetition": (1, 0, 2),
    "sign_repetition_signer": (0, 2, 1),
}


class LSA64Adapter(DatasetAdapter):
    name = "lsa64"
    n_signs = 64
    n_signers = 10
    n_repetitions = 5
    video_suffixes = (".mp4", ".avi")

    def __init__(self, root: Path | str, field_order: str = "auto"):
        super().__init__(root)
        if field_order != "auto" and field_order not in KNOWN_ORDERS:
            raise DatasetError(
                f"field_order must be 'auto' or one of {sorted(KNOWN_ORDERS)}, "
                f"got {field_order!r}"
            )
        self.field_order = field_order
        self.resolved_order: str | None = None

    # ------------------------------------------------------------- discovery
    def _video_paths(self) -> list[Path]:
        if not self.root.exists():
            raise DatasetError(
                f"LSA64 root {self.root} does not exist. "
                "Download the dataset first (see scripts/download_lsa64.py)."
            )
        paths = [
            p
            for p in sorted(self.root.rglob("*"))
            if p.is_file()
            and p.suffix.lower() in self.video_suffixes
            and not p.name.startswith(".")
        ]
        if not paths:
            raise DatasetError(
                f"no video files ({', '.join(self.video_suffixes)}) found under {self.root}"
            )
        return paths

    @staticmethod
    def _parse_fields(path: Path) -> tuple[int, int, int] | None:
        m = FILENAME_RE.match(path.stem)
        if not m:
            return None
        return tuple(int(g) for g in m.groups())  # type: ignore[return-value]

    def _infer_order(self, triples: list[tuple[int, int, int]]) -> tuple[int, int, int]:
        """Determine which filename position holds which field."""
        distinct = [len({t[pos] for t in triples}) for pos in range(3)]
        expected = {self.n_signs: "sign", self.n_signers: "signer",
                    self.n_repetitions: "repetition"}

        if len(set(distinct)) != 3 or sorted(distinct) != sorted(expected):
            raise DatasetError(
                "cannot infer LSA64 filename field order from the inventory.\n"
                f"  distinct values per filename position: {distinct}\n"
                f"  expected the multiset {sorted(expected)} "
                f"({self.n_signs} signs, {self.n_signers} signers, "
                f"{self.n_repetitions} repetitions)\n"
                "This usually means the download is incomplete. Pass an explicit "
                f"field_order ({sorted(KNOWN_ORDERS)}) to override."
            )

        role_at_pos = [expected[d] for d in distinct]
        order = tuple(role_at_pos.index(f) for f in FIELD_NAMES)
        self.resolved_order = "_".join(role_at_pos)
        return order  # type: ignore[return-value]

    def discover(self) -> list[VideoRecord]:
        paths = self._video_paths()

        triples: list[tuple[int, int, int]] = []
        parsed_paths: list[Path] = []
        unparsed: list[Path] = []
        for p in paths:
            fields = self._parse_fields(p)
            if fields is None:
                unparsed.append(p)
            else:
                triples.append(fields)
                parsed_paths.append(p)

        if unparsed:
            raise DatasetError(
                f"{len(unparsed)} file(s) do not match the expected "
                f"NNN_NNN_NNN filename pattern, e.g. {[p.name for p in unparsed[:5]]}"
            )

        if self.field_order == "auto":
            order = self._infer_order(triples)
        else:
            order = KNOWN_ORDERS[self.field_order]
            self.resolved_order = self.field_order

        sign_pos, signer_pos, rep_pos = order
        return [
            VideoRecord(
                path=p,
                sign_id=t[sign_pos],
                signer_id=t[signer_pos],
                repetition=t[rep_pos],
                dataset=self.name,
            )
            for p, t in zip(parsed_paths, triples)
        ]

    # --------------------------------------------------------------- extras
    def archive_readme(self) -> str | None:
        """Return the text of a README shipped inside the dataset, if any."""
        for cand in sorted(self.root.rglob("*")):
            if cand.is_file() and cand.name.lower().startswith("readme"):
                try:
                    return cand.read_text(errors="replace")
                except OSError:
                    continue
        return None
