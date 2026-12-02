#!/usr/bin/env python3
"""Safely extract the combined ETH3D sfm_lab_room_1 ZIP into data/eth3d/."""
from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "eth3d"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="Path to eth3d_sfm_lab_room_1_combined.zip")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Extraction folder (default: data/eth3d)")
    args = parser.parse_args()
    archive = Path(args.archive).expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not archive.is_file():
        parser.error(f"Archive not found: {archive}")
    output.mkdir(parents=True, exist_ok=True)

    # Guard against path traversal entries inside an archive.
    with zipfile.ZipFile(archive) as zf:
        destination = output.resolve()
        for member in zf.infolist():
            target = (output / member.filename).resolve()
            if target != destination and destination not in target.parents:
                raise ValueError(f"Unsafe path in ZIP archive: {member.filename}")
        zf.extractall(output)

    expected = output / "sfm_lab_room_1"
    if not (expected / "rgb").is_dir() or not (expected / "rgb2").is_dir():
        raise RuntimeError(
            f"Extraction completed but expected stereo folders were not found under {expected}."
        )
    print(f"ETH3D dataset extracted to: {expected}")
    print("You can now run: streamlit run app\\app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
