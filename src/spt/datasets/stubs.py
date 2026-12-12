"""Adapters for corpora not yet downloaded: WLASL, ASL Citizen, DGS Corpus.

These are deliberately unimplemented-but-wired: the registry knows them, the
config can name them, and each documents exactly what its `discover()` must do
and where the signer identity actually comes from. They raise
NotImplementedError with the specific next step rather than pretending to work.

Why each needs real work rather than a filename regex:

WLASL
    Metadata lives in a JSON index (`WLASL_v0.3.json`), not in filenames:
    gloss -> instances, each with video_id, signer_id, split, frame bounds, bbox.
    The ASL100 subset is the 100 most frequent glosses. Signer counts vary per
    gloss, so the "22 signers" figure refers to a filtered subset -- you must
    filter to signers with enough coverage before a leave-signers-out split is
    meaningful. Clips also need cropping to the given frame range and bbox.

ASL Citizen
    Ships train/val/test CSVs with a Participant ID column. Its official splits
    are already signer-disjoint, which makes it a good external check on the
    sign-recognition numbers -- but for signer identification you must build
    your own splits, because the official ones put each signer in exactly one
    partition (so signer ID would be unlearnable by construction).

DGS Corpus
    Continuous, not isolated, signing with multi-tier ELAN/iLex annotation.
    Isolated signs must be cut from gloss tier intervals, and the licence
    requires per-user registration. Expect to implement a segmenter, not a
    parser, and note that recordings are dialogues (two signers per file).
"""

from __future__ import annotations

from .base import DatasetAdapter, VideoRecord


class _Unimplemented(DatasetAdapter):
    #: Subclasses fill these in.
    doc_url: str = ""
    next_steps: str = ""

    def discover(self) -> list[VideoRecord]:
        raise NotImplementedError(
            f"{self.name} adapter is a stub.\n"
            f"  docs: {self.doc_url}\n"
            f"  to implement: {self.next_steps}\n"
            f"  expected root: {self.root}\n"
            "Implement discover() to return VideoRecord(path, sign_id, signer_id, "
            "repetition) and set n_signs / n_signers / n_repetitions so verify() "
            "can check the inventory."
        )


class WLASLAdapter(_Unimplemented):
    name = "wlasl"
    doc_url = "https://dxli94.github.io/WLASL/"
    next_steps = (
        "parse WLASL_v0.3.json (gloss -> instances with video_id, signer_id, "
        "frame_start/frame_end, bbox, split); filter to the ASL100 gloss subset "
        "and to signers with sufficient per-gloss coverage; map each instance's "
        "signer_id through to VideoRecord; synthesise `repetition` as the "
        "per-(gloss, signer) occurrence index, since WLASL has no fixed "
        "repetition count"
    )
    # Unknown until the gloss/signer filter is chosen, so verify() stays lenient.
    n_signs = None
    n_signers = None
    n_repetitions = None


class ASLCitizenAdapter(_Unimplemented):
    name = "asl_citizen"
    doc_url = "https://www.microsoft.com/en-us/research/project/asl-citizen/"
    next_steps = (
        "read the shipped train/val/test CSVs; use the Participant ID column as "
        "signer_id and Gloss as sign_id; keep the official signer-disjoint "
        "splits for sign recognition, but build custom splits for signer ID "
        "because the official ones place each signer in exactly one partition"
    )
    n_signs = None
    n_signers = None
    n_repetitions = None


class DGSCorpusAdapter(_Unimplemented):
    name = "dgs_corpus"
    doc_url = "https://www.sign-lang.uni-hamburg.de/meinedgs/"
    next_steps = (
        "register for access; parse the ELAN/iLex gloss tiers to cut isolated "
        "sign intervals out of continuous dialogue recordings; each recording "
        "has two signers, so signer_id must come from the tier's participant "
        "attribution and the correct camera view must be selected per signer"
    )
    n_signs = None
    n_signers = None
    n_repetitions = None
