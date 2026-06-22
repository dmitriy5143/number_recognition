#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import zipfile
from pathlib import Path

DEFAULT_COMPETITION = "asr-2026-spoken-numbers-recognition-challenge"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and unpack Kaggle competition data.")
    parser.add_argument("--competition", default=DEFAULT_COMPETITION)
    parser.add_argument("--output", default="data/asr_numbers")
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "kaggle",
            "competitions",
            "download",
            "-c",
            args.competition,
            "-p",
            str(output),
        ],
        check=True,
    )

    for zip_path in output.glob("*.zip"):
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(output)
        if not args.keep_zip:
            zip_path.unlink()

    print(f"data ready in {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
