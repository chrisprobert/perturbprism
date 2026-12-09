#!/usr/bin/env python3
"""Stage 5: Render publication-ready PDF + PNG figures directly from checkpointed JSON summaries."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.cli import main_figures

if __name__ == "__main__":
    main_figures()
