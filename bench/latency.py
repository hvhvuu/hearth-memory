"""Recall latency benchmark. Same as `hearth bench latency`; writes JSON to bench/results/.

Usage (from the repo root):
    python bench/latency.py --facts 10000            # real bge-small model
    python bench/latency.py --facts 10000 --embedder random   # storage + fusion only
"""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

from hearthmem.cli import main

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--out" not in args:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out = (
            Path(__file__).parent / "results" / f"latency-{platform.system().lower()}-{stamp}.json"
        )
        args += ["--out", str(out)]
    sys.exit(main(["bench", "latency", *args]))
