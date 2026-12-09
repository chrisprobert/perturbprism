#!/usr/bin/env python3
"""Stage 2: Align 15,012 HGNC genes and construct air-gapped zero-shot counterfactual splits."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.cli import main_prepare

if __name__ == "__main__":
    main_prepare()
