#!/usr/bin/env python3
"""Stage 1: Download raw single-cell perturbation benchmark datasets (HuggingFace + CZ CELLxGENE)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.cli import main_download

if __name__ == "__main__":
    main_download()
