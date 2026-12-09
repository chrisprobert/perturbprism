#!/usr/bin/env python3
"""Stage 3b: Fit & predict Deep Generative (`scVI`, `CPA/scGen`) and Single-Cell Foundation Models
(`Stack`, `STATE`, `UCE`, `scGPT`, `TranscriptFormer`, `Geneformer V2`), or import verified GPU checkpoints.
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.cli import main_fit_dl  # noqa: E402

if __name__ == "__main__":
    main_fit_dl()
