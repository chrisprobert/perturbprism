#!/usr/bin/env python3
"""Stage 4: Score predictions with checkpointing and 10,000-draw perturbation-clustered bootstrap CIs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.cli import main_evaluate

if __name__ == "__main__":
    main_evaluate()
