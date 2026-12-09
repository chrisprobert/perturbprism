#!/usr/bin/env python3
"""Stage 3: Fit & predict linear/subspace baselines strictly on blind `(context, test_ctrl)` bundles."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.cli import main_fit

if __name__ == "__main__":
    main_fit()
