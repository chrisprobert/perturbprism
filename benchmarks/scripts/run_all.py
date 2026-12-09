#!/usr/bin/env python3
"""End-to-end checkpoint-aware pipeline runner for the Subspace baseline benchmark suite.

Stages executed sequentially (each stage skips work whose checkpoints already exist unless `--force` is passed):
  1. Download raw public `.h5ad` benchmark files (skipped with `--skip-download` or `--stage-prebuilt-gcs`)
  2. Prepare 15,012-gene air-gapped zero-shot splits (`public_blind` + `private_gt` + optional `h5ad_splits`)
  3a. Fit & predict all 6 linear/subspace baselines (+ optional stepwise ablations)
  3b. Fit/predict or import verified checkpoints for Deep Generative (`scVI`, `CPA/scGen`) and Foundation Models
      (`Stack`, `STATE`, `UCE`, `scGPT`, `TranscriptFormer`, `Geneformer V2`)
  4. Evaluate all models with 10,000-draw perturbation-clustered bootstrap CIs & paired Wilcoxon comparisons
  5. Render publication-ready PDF & PNG figures strictly from lightweight JSON checkpoints
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.config import (  # noqa: E402
    ALL_CANONICAL_MODEL_IDS,
    DEFAULT_DATA_DIR,
    DEFAULT_FIGURES_DIR,
    DEFAULT_RESULTS_DIR,
    DL_AND_SCFM_MODEL_IDS,
    PRIMARY_MODEL_IDS,
    SUITE_CANONICAL,
    SUITE_MAXPERTURB,
    SUITE_SPECS,
)
from benchmarks.dl_baselines import import_verified_dl_checkpoints_from_gcs  # noqa: E402
from benchmarks.download import download_datasets  # noqa: E402
from benchmarks.evaluate import evaluate_suite_with_checkpoints  # noqa: E402
from benchmarks.baselines import SUBSPACE_ABLATION_CONFIGS, run_model_on_public_bundle, save_prediction_npz  # noqa: E402
from benchmarks.plotting import generate_all_figures_from_checkpoints  # noqa: E402
from benchmarks.splits import prepare_suite_splits, stage_prebuilt_splits_from_gcs  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Run full Subspace + DL + Foundation Model benchmark pipeline with checkpointing.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    ap.add_argument("--suites", nargs="+", default=[SUITE_CANONICAL, SUITE_MAXPERTURB], choices=[SUITE_CANONICAL, SUITE_MAXPERTURB])
    ap.add_argument("--linear-models", nargs="+", default=list(PRIMARY_MODEL_IDS))
    ap.add_argument("--include-ablations", action="store_true", default=True)
    ap.add_argument(
        "--import-verified-dl-gcs",
        action="store_true",
        help="Import verified 112-split GPU DL & Foundation Model checkpoints from GCS for canonical_4suite.",
    )
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--use-gcs-mirror", action="store_true")
    ap.add_argument("--stage-prebuilt-gcs", action="store_true")
    ap.add_argument("--figures-only", action="store_true", help="Render figures strictly from existing JSON checkpoints.")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if not args.figures_only:
        if args.stage_prebuilt_gcs:
            stage_prebuilt_splits_from_gcs(data_dir=args.data_dir, suites=args.suites, force=args.force)
        else:
            if not args.skip_download:
                download_datasets(
                    data_dir=args.data_dir,
                    suites=args.suites,
                    use_gcs_mirror=args.use_gcs_mirror,
                    force=args.force,
                )
            prepare_suite_splits(
                data_dir=args.data_dir,
                suites=args.suites,
                use_gcs_mirror_raw=args.use_gcs_mirror,
                force=args.force,
            )

        splits_dir = args.data_dir / "splits"
        preds_dir = args.data_dir / "predictions"
        models_to_run = list(args.linear_models)
        if args.include_ablations:
            for k in SUBSPACE_ABLATION_CONFIGS:
                if k not in models_to_run:
                    models_to_run.append(k)

        for suite in args.suites:
            for spec in SUITE_SPECS[suite]:
                pub_path = splits_dir / suite / "public_blind" / f"{spec.name}.npz"
                needed = [
                    m for m in models_to_run if args.force or not (preds_dir / suite / m / f"{spec.name}.npz").exists()
                ]
                if not needed:
                    continue
                with np.load(str(pub_path), allow_pickle=True) as z:
                    pub_dict = {k: z[k] for k in z.files}
                for m in needed:
                    pred = run_model_on_public_bundle(m, pub_dict)
                    save_prediction_npz(pred, preds_dir / suite / m / f"{spec.name}.npz")

        if args.import_verified_dl_gcs and SUITE_CANONICAL in args.suites:
            import_verified_dl_checkpoints_from_gcs(
                results_dir=args.results_dir,
                model_ids=DL_AND_SCFM_MODEL_IDS,
                suite=SUITE_CANONICAL,
                force=args.force,
            )

        for suite in args.suites:
            if suite == SUITE_CANONICAL and args.import_verified_dl_gcs:
                eval_models = list(ALL_CANONICAL_MODEL_IDS)
            else:
                eval_models = list(args.linear_models)
            evaluate_suite_with_checkpoints(
                suite=suite,
                splits_dir=splits_dir,
                preds_dir=preds_dir,
                results_dir=args.results_dir,
                model_ids=eval_models,
                n_bootstrap=args.n_bootstrap,
                output_stem=f"{suite}_summary",
                force=False,  # Reuse freshly imported DL checkpoints + newly scored linear predictions
            )

        if args.include_ablations and SUITE_CANONICAL in args.suites:
            evaluate_suite_with_checkpoints(
                suite=SUITE_CANONICAL,
                splits_dir=splits_dir,
                preds_dir=preds_dir,
                results_dir=args.results_dir,
                model_ids=list(SUBSPACE_ABLATION_CONFIGS.keys()),
                reference_model_ids=("ablate_step0_perturb_mean",),
                n_bootstrap=args.n_bootstrap,
                output_stem="ablation_4suite_summary",
                force=args.force,
            )

    written = generate_all_figures_from_checkpoints(
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        formats=("pdf", "png"),
        dpi=400,
    )
    for p in written:
        print(f"[figure] Wrote {p}")


if __name__ == "__main__":
    main()
