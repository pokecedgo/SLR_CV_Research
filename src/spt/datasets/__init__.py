"""Dataset registry.

Adapters are constructed from a Config, never directly, so the dataset name in
a YAML file is the single place a corpus is selected.

To add a corpus: subclass DatasetAdapter, implement discover(), register it
here. Nothing else in the codebase changes.
"""

from __future__ import annotations

import csv
from pathlib import Path

from .base import DatasetAdapter, DatasetError, VideoRecord
from .asl_citizen import ASLCitizenAdapter
from .lsa64 import LSA64Adapter
from .stubs import DGSCorpusAdapter, WLASLAdapter

REGISTRY: dict[str, type[DatasetAdapter]] = {
    "lsa64": LSA64Adapter,
    "wlasl": WLASLAdapter,
    "asl_citizen": ASLCitizenAdapter,
    "dgs_corpus": DGSCorpusAdapter,
}

__all__ = [
    "DatasetAdapter", "DatasetError", "VideoRecord",
    "LSA64Adapter", "WLASLAdapter", "ASLCitizenAdapter", "DGSCorpusAdapter",
    "REGISTRY", "build_adapter", "load_sign_labels",
]


def load_sign_labels(csv_path: Path | str) -> dict[int, str]:
    """Read a sign_id -> label CSV, if present."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return {}
    with csv_path.open() as fh:
        return {int(r["sign_id"]): r["sign_label"] for r in csv.DictReader(fh)}


def build_adapter(cfg) -> DatasetAdapter:
    """Construct the adapter named by a Config object."""
    name = cfg.dataset.name
    if name not in REGISTRY:
        raise DatasetError(f"unknown dataset {name!r}; available: {sorted(REGISTRY)}")

    cls = REGISTRY[name]
    root = cfg.paths.resolve("data_root")

    kwargs = {}
    if cls is LSA64Adapter:
        kwargs["field_order"] = cfg.dataset.field_order
    adapter = cls(root, **kwargs)

    labels_path = cfg.dataset.sign_labels_csv
    if labels_path:
        p = Path(labels_path)
        if not p.is_absolute():
            from ..config import REPO_ROOT

            p = REPO_ROOT / p
        labels = load_sign_labels(p)
        if labels:
            adapter.sign_labels = lambda: labels  # type: ignore[method-assign]
    return adapter
