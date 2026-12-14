#!/usr/bin/env python3
"""Download and unpack LSA64.

LSA64 is CC BY-NC-SA 4.0 -- academic/personal use is allowed, commercial use is
not, and derivatives must keep the same license. Read
docs/LSA64_LICENSE_NOTES.md before running this.

    python scripts/download_lsa64.py --dest data/raw

KNOWN UPSTREAM ISSUE
--------------------
The official page lists Google Drive links for both the "raw" (1.9gb) and
"cut/temporally segmented" (1.5gb) versions, but BOTH point at the same file
id (1C7k_m2m4n5VzI4lljMoezc-uowDEgIUh). Only the Mega links differ. So the cut
version is not reachable over Drive. This script downloads the Drive file and
reports which version it actually turned out to be, by size and by mean clip
duration. If you specifically need the upstream cut version, use the Mega link
(requires mega-cmd) or trim locally -- `scripts/extract_keypoints.py --trim`
reproduces the same idle-frame removal from the extracted keypoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DRIVE_IDS = {
    # Listed on the page as the raw version; also (erroneously) as the cut one.
    "drive": "1C7k_m2m4n5VzI4lljMoezc-uowDEgIUh",
    "preprocessed": "18VuWBAxHaSBbO7wx57kQVre78FN7GYzQ",
}
MEGA_LINKS = {
    "raw": "https://mega.nz/#!kJBDxLSL!zamibF1KPtgQFHn3RM0L1WBuhcBUvo0N0Uec9hczK_M",
    "cut": "https://mega.nz/#!FQJGCYba!uJKGKLW1VlpCpLCrGVu89wyQnm9b4sKquCOEAjW5zMo",
}
EXPECTED_VIDEOS = 3200
VIDEO_SUFFIXES = (".mp4", ".avi")


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{n}B"
        n /= 1024.0
    return f"{n:.1f}GB"


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(dest_zip: Path, *, quiet: bool = False) -> Path:
    """Fetch the archive with gdown, resuming if partially present."""
    if dest_zip.exists() and dest_zip.stat().st_size > 0:
        print(f"[skip] {dest_zip.name} already present ({human(dest_zip.stat().st_size)})")
        return dest_zip

    try:
        import gdown  # noqa: F401
    except ImportError:
        sys.exit("gdown is required: pip install gdown")

    url = f"https://drive.google.com/uc?id={DRIVE_IDS['drive']}"
    print(f"[download] {url}\n           -> {dest_zip}")
    dest_zip.parent.mkdir(parents=True, exist_ok=True)

    # Call the CLI rather than the API so resume and the large-file confirm
    # token are handled by gdown's own logic.
    cmd = [sys.executable, "-m", "gdown", url, "-O", str(dest_zip), "--continue"]
    if quiet:
        cmd.append("--quiet")
    result = subprocess.run(cmd)
    if result.returncode != 0 or not dest_zip.exists():
        sys.exit(
            "gdown failed. Google Drive rate-limits large public files.\n"
            "Fall back to downloading manually in a browser:\n"
            f"  https://drive.google.com/file/d/{DRIVE_IDS['drive']}/view\n"
            f"then move the archive to {dest_zip} and re-run this script.\n"
            f"Mega alternatives (need mega-cmd): {json.dumps(MEGA_LINKS, indent=2)}"
        )
    return dest_zip


def unpack(zip_path: Path, out_dir: Path) -> list[Path]:
    """Extract videos, flattening whatever directory layout the archive uses."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = [p for p in out_dir.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES]
    if len(existing) >= EXPECTED_VIDEOS:
        print(f"[skip] {len(existing)} videos already extracted in {out_dir}")
        return existing

    if not zipfile.is_zipfile(zip_path):
        sys.exit(
            f"{zip_path} is not a zip archive. It may be an HTML error page from "
            "Drive's rate limiter -- delete it and retry, or download manually."
        )

    print(f"[unpack] {zip_path.name} -> {out_dir}")
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if Path(m).suffix.lower() in VIDEO_SUFFIXES]
        if not members:
            sys.exit(f"no video files inside {zip_path}")
        need = sum(zf.getinfo(m).file_size for m in members)
        if need > free_bytes(out_dir) * 0.95:
            sys.exit(
                f"not enough disk space: need ~{human(need)}, "
                f"free {human(free_bytes(out_dir))}. Free space and retry."
            )
        for i, m in enumerate(members, 1):
            target = out_dir / Path(m).name
            if not target.exists():
                with zf.open(m) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            if i % 400 == 0:
                print(f"           {i}/{len(members)}")
    return [p for p in out_dir.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES]


def identify_version(videos: list[Path], zip_size: int) -> dict:
    """Guess raw vs cut from archive size and mean clip duration."""
    info: dict = {"zip_bytes": zip_size, "zip_human": human(zip_size)}
    gb = zip_size / 1024**3
    info["size_suggests"] = "raw (~1.9gb)" if gb > 1.7 else "cut (~1.5gb)" if gb > 1.2 else "unknown"

    try:
        import cv2
    except ImportError:
        return info

    durations = []
    for p in videos[:120]:
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        if frames > 0:
            durations.append(frames / fps)
    if durations:
        mean = sum(durations) / len(durations)
        info["mean_clip_seconds"] = round(mean, 2)
        info["sampled_clips"] = len(durations)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default="data/raw", help="where to put the archive and videos")
    ap.add_argument("--keep-zip", action="store_true",
                    help="keep the archive after extraction (default: delete to save disk)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--version", action="version", version=f"spt {__spt_version__}")
    args = ap.parse_args()

    dest = (REPO_ROOT / args.dest).resolve() if not Path(args.dest).is_absolute() else Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "lsa64_drive.zip"
    video_dir = dest / "lsa64"

    print(f"[disk] {human(free_bytes(dest))} free at {dest}")
    if free_bytes(dest) < 4 * 1024**3:
        print("[warn] under 4GB free; archive + extraction needs ~3.5GB. "
              "Free space now or the unpack step will stop safely.")

    t0 = time.time()
    download(zip_path, quiet=args.quiet)
    zip_size = zip_path.stat().st_size
    print(f"[ok] archive {human(zip_size)} in {time.time() - t0:.0f}s")

    videos = unpack(zip_path, video_dir)
    print(f"[ok] {len(videos)} videos in {video_dir}")

    info = identify_version(videos, zip_size)
    info["sha256"] = sha256(zip_path) if zip_path.exists() else None
    info["n_videos"] = len(videos)
    (dest / "download_info.json").write_text(json.dumps(info, indent=2))
    print("[info] " + json.dumps(info, indent=2))

    if len(videos) != EXPECTED_VIDEOS:
        print(f"[FAIL] expected {EXPECTED_VIDEOS} videos, found {len(videos)}", file=sys.stderr)
        return 1

    if not args.keep_zip and zip_path.exists():
        zip_path.unlink()
        print(f"[clean] removed {zip_path.name}; {human(free_bytes(dest))} free")

    print("\nNext: python scripts/build_metadata.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
