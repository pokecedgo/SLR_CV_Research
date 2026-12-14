"""Load and resolve keypoint subset definitions from configs/subsets.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import layout

__all__ = [
    "Subset", "SubsetError", "load_subsets", "get_subset", "load_face_regions",
    "DERIVED_POINTS", "SUBSETS_PATH", "FACE_REGIONS_PATH",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
SUBSETS_PATH = REPO_ROOT / "configs" / "subsets.yaml"
FACE_REGIONS_PATH = REPO_ROOT / "configs" / "face_regions.yaml"

# Synthetic points appended after the selected real landmarks. Each is a
# function of real landmarks, computed in features.py.
DERIVED_POINTS = ("chest_midpoint",)


@dataclass(frozen=True)
class Subset:
    """A resolved keypoint subset."""

    name: str
    indices: tuple[int, ...]
    derived: tuple[str, ...] = ()
    comment: str = ""
    source: str = ""
    verbatim: bool = False

    @property
    def n_points(self) -> int:
        """Total points the model sees, including derived ones."""
        return len(self.indices) + len(self.derived)

    @property
    def n_face(self) -> int:
        return sum(1 for i in self.indices if layout.region_of(i) == "face")

    @property
    def region_counts(self) -> dict[str, int]:
        counts = {r: 0 for r in layout.REGIONS}
        for i in self.indices:
            counts[layout.region_of(i)] += 1
        return counts

    def describe(self) -> str:
        rc = self.region_counts
        parts = [f"{k}={v}" for k, v in rc.items() if v]
        if self.derived:
            parts.append(f"derived={len(self.derived)}")
        return f"{self.name} ({self.n_points} pts: {', '.join(parts)})"


class SubsetError(ValueError):
    pass


def load_face_regions(path: Path | None = None) -> dict[str, list[int]]:
    """Load auto-generated FaceMesh region indices."""
    path = path or FACE_REGIONS_PATH
    if not path.exists():
        raise SubsetError(
            f"{path} is missing. It is generated from MediaPipe's own constants -- "
            "run `python scripts/derive_face_regions.py` after installing requirements. "
            "Face indices are never hand-written in this repo."
        )
    data = yaml.safe_load(path.read_text()) or {}
    return {k: [int(i) for i in v] for k, v in data.items()}


def _resolve_entry(
    entry: dict[str, Any],
    face_regions: dict[str, list[int]],
    raw: dict[str, Any],
    resolving: tuple[str, ...],
) -> tuple[list[int], list[str]]:
    """Resolve one `include` entry to (indices, derived_names)."""
    if len(entry) != 1:
        raise SubsetError(f"include entry must have exactly one key, got {sorted(entry)}")
    kind, value = next(iter(entry.items()))

    if kind == "region":
        if value not in layout.REGIONS:
            raise SubsetError(f"unknown region {value!r}; expected one of {sorted(layout.REGIONS)}")
        lo, hi = layout.REGIONS[value]
        return list(range(lo, hi)), []

    if kind == "face_region":
        if value not in face_regions:
            raise SubsetError(
                f"unknown face_region {value!r}; configs/face_regions.yaml has "
                f"{sorted(face_regions)}"
            )
        return list(face_regions[value]), []

    if kind == "pose_points":
        try:
            return [layout.pose_index(n) for n in value], []
        except ValueError as exc:
            raise SubsetError(f"unknown pose landmark name in {value!r}") from exc

    if kind == "indices":
        idx = [int(i) for i in value]
        bad = [i for i in idx if not 0 <= i < layout.N_TOTAL]
        if bad:
            raise SubsetError(f"indices out of range [0,{layout.N_TOTAL}): {bad}")
        return idx, []

    if kind == "derived":
        names = [value] if isinstance(value, str) else list(value)
        bad = [n for n in names if n not in DERIVED_POINTS]
        if bad:
            raise SubsetError(f"unknown derived point(s) {bad}; known: {list(DERIVED_POINTS)}")
        return [], names

    if kind == "ref":
        if value in resolving:
            raise SubsetError(f"circular subset reference: {' -> '.join(resolving + (value,))}")
        if value not in raw:
            raise SubsetError(f"ref to unknown subset {value!r}")
        sub = _resolve_subset(value, raw, face_regions, resolving + (value,))
        return list(sub.indices), list(sub.derived)

    raise SubsetError(f"unknown include kind {kind!r}")


def _resolve_subset(
    name: str,
    raw: dict[str, Any],
    face_regions: dict[str, list[int]],
    resolving: tuple[str, ...] = (),
) -> Subset:
    spec = raw[name]
    indices: list[int] = []
    derived: list[str] = []
    for entry in spec.get("include", []):
        got_idx, got_derived = _resolve_entry(entry, face_regions, raw, resolving or (name,))
        indices.extend(got_idx)
        derived.extend(got_derived)

    # De-duplicate, preserving first-appearance order (matches the reference
    # implementation's dict.fromkeys behaviour).
    indices = list(dict.fromkeys(indices))
    derived = list(dict.fromkeys(derived))

    if not indices:
        raise SubsetError(f"subset {name!r} resolved to zero real landmarks")

    return Subset(
        name=name,
        indices=tuple(indices),
        derived=tuple(derived),
        comment=(spec.get("comment") or "").strip(),
        source=(spec.get("source") or "").strip(),
        verbatim=bool(spec.get("verbatim", False)),
    )


def load_subsets(
    path: Path | None = None,
    face_regions: dict[str, list[int]] | None = None,
) -> dict[str, Subset]:
    """Load every subset definition, resolved to concrete index tuples."""
    path = path or SUBSETS_PATH
    raw = (yaml.safe_load(path.read_text()) or {}).get("subsets") or {}
    if not raw:
        raise SubsetError(f"no subsets found in {path}")

    needs_face_regions = any(
        "face_region" in entry
        for spec in raw.values()
        for entry in spec.get("include", [])
    )
    if face_regions is None:
        face_regions = load_face_regions() if needs_face_regions else {}

    return {name: _resolve_subset(name, raw, face_regions) for name in raw}


def get_subset(name: str, **kw) -> Subset:
    subsets = load_subsets(**kw)
    if name not in subsets:
        raise SubsetError(f"unknown subset {name!r}; available: {sorted(subsets)}")
    return subsets[name]
