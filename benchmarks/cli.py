"""Command-line entrypoints for all reproduction stages (lazy imports so `05_make_figures.py` needs only numpy + matplotlib)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from .config import (
    ALL_CANONICAL_MODEL_IDS,
    BUNDLED_GENE_LIST_PATH,
    DEFAULT_DATA_DIR,
    DEFAULT_FIGURES_DIR,
    DEFAULT_RESULTS_DIR,
    DL_AND_SCFM_MODEL_IDS,
    PRIMARY_MODEL_IDS,
    SUITE_CANONICAL,
    SUITE_MAXPERTURB,
    SUITE_SPECS,
)


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def main_download() -> None:
    _setup_logging()
    from .download import download_datasets

    ap = argparse.ArgumentParser(description="Stage 1: Download raw public benchmark datasets (HF & CZ CELLxGENE).")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--suites", nargs="+", default=[SUITE_CANONICAL], choices=[SUITE_CANONICAL, SUITE_MAXPERTURB])
    ap.add_argument("--use-gcs-mirror", action="store_true", help="Stage raw .h5ad files from GCS mirror.")
    ap.add_argument("--dry-run", action="store_true", help="Print download plan without fetching multi-GB files.")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    res = download_datasets(
        data_dir=args.data_dir,
        suites=args.suites,
        use_gcs_mirror=args.use_gcs_mirror,
        force=args.force,
        dry_run=args.dry_run,
    )
    print(json.dumps(res["plan"], indent=2))


def main_prepare() -> None:
    _setup_logging()
    from .splits import prepare_suite_splits, stage_prebuilt_splits_from_gcs

    ap = argparse.ArgumentParser(description="Stage 2: Align 15,012 genes and construct air-gapped zero-shot splits.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--suites", nargs="+", default=[SUITE_CANONICAL], choices=[SUITE_CANONICAL, SUITE_MAXPERTURB])
    ap.add_argument("--use-gcs-mirror-raw", action="store_true")
    ap.add_argument("--export-h5ad-splits", action="store_true", help="Also export context.h5ad & test_ctrl.h5ad for GPU DL/scFM models.")
    ap.add_argument("--stage-prebuilt-gcs", action="store_true", help="Stage pre-compiled air-gapped splits from GCS.")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.stage_prebuilt_gcs:
        res = stage_prebuilt_splits_from_gcs(data_dir=args.data_dir, suites=args.suites, force=args.force)
    else:
        res = prepare_suite_splits(
            data_dir=args.data_dir,
            suites=args.suites,
            use_gcs_mirror_raw=args.use_gcs_mirror_raw,
            export_h5ad_splits=args.export_h5ad_splits,
            force=args.force,
        )
    print(json.dumps(res, indent=2))


def main_fit() -> None:
    _setup_logging()
    import numpy as np
    from .baselines import SUBSPACE_ABLATION_CONFIGS, run_model_on_public_bundle, save_prediction_npz

    ap = argparse.ArgumentParser(description="Stage 3a: Fit & predict linear/subspace baselines on blind public bundles.")
    ap.add_argument("--splits-dir", type=Path, default=DEFAULT_DATA_DIR / "splits")
    ap.add_argument("--preds-dir", type=Path, default=DEFAULT_DATA_DIR / "predictions")
    ap.add_argument("--suites", nargs="+", default=[SUITE_CANONICAL], choices=[SUITE_CANONICAL, SUITE_MAXPERTURB])
    ap.add_argument("--models", nargs="+", default=list(PRIMARY_MODEL_IDS))
    ap.add_argument("--include-ablations", action="store_true", help="Also run stepwise Subspace ablation models.")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    models_to_run = list(args.models)
    if args.include_ablations:
        for k in SUBSPACE_ABLATION_CONFIGS:
            if k not in models_to_run:
                models_to_run.append(k)

    for suite in args.suites:
        for spec in SUITE_SPECS[suite]:
            pub_path = args.splits_dir / suite / "public_blind" / f"{spec.name}.npz"
            if not pub_path.exists():
                raise FileNotFoundError(f"Missing blind public bundle: {pub_path}")
            needed = [
                m for m in models_to_run if args.force or not (args.preds_dir / suite / m / f"{spec.name}.npz").exists()
            ]
            if not needed:
                logging.info("[checkpoint] All predictions already exist for %s/%s.", suite, spec.name)
                continue
            with np.load(str(pub_path), allow_pickle=True) as z:
                pub_dict = {k: z[k] for k in z.files}
            for m in needed:
                pred = run_model_on_public_bundle(m, pub_dict)
                out_npz = args.preds_dir / suite / m / f"{spec.name}.npz"
                save_prediction_npz(pred, out_npz)
                logging.info("Wrote %s", out_npz)


def main_fit_dl() -> None:
    _setup_logging()
    import numpy as np
    from .dl_baselines import (
        import_verified_dl_checkpoints_from_gcs,
        run_dl_or_scfm_model_on_benchmark,
        save_cell_level_prediction_npz,
    )
    from .preprocess import load_target_genes

    ap = argparse.ArgumentParser(
        description="Stage 3b: Run GPU Deep Generative (scVI, CPA/scGen) & Foundation Models (Stack, STATE, UCE, scGPT, TranscriptFormer, Geneformer V2), or import verified GPU checkpoints."
    )
    ap.add_argument("--splits-dir", type=Path, default=DEFAULT_DATA_DIR / "splits")
    ap.add_argument("--preds-dir", type=Path, default=DEFAULT_DATA_DIR / "predictions")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_DATA_DIR / "dl_work")
    ap.add_argument("--suite", default=SUITE_CANONICAL, choices=[SUITE_CANONICAL, SUITE_MAXPERTURB])
    ap.add_argument("--models", nargs="+", default=list(DL_AND_SCFM_MODEL_IDS))
    ap.add_argument(
        "--import-verified-gcs",
        action="store_true",
        help="Import pre-verified 112-split GPU evaluation checkpoints from GCS instead of running multi-hour GPU jobs.",
    )
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.import_verified_gcs:
        imported = import_verified_dl_checkpoints_from_gcs(
            results_dir=args.results_dir,
            model_ids=args.models,
            suite=args.suite,
            force=args.force,
        )
        print(f"[dl-checkpoints] Imported {len(imported)} benchmark checkpoint files into {args.results_dir / 'checkpoints'}")
        return

    target_genes = load_target_genes(BUNDLED_GENE_LIST_PATH)
    for spec in SUITE_SPECS[args.suite]:
        h5_dir = args.splits_dir / args.suite / "h5ad_splits" / spec.name
        ctx_h5 = h5_dir / "context.h5ad"
        test_h5 = h5_dir / "test_ctrl.h5ad"
        pub_npz = args.splits_dir / args.suite / "public_blind" / f"{spec.name}.npz"
        if not (ctx_h5.exists() and test_h5.exists()):
            raise FileNotFoundError(
                f"Missing AnnData splits at {h5_dir}. Run `02_prepare_splits.py --export-h5ad-splits` first."
            )
        with np.load(str(pub_npz), allow_pickle=True) as z:
            non_ctrl_perts = [str(p) for p in z["non_ctrl_perts"].tolist()]

        for m_id in args.models:
            if m_id == "stack_retrained":
                logging.info("Skipping live training of 959M stack_retrained; use `stack` for published HuggingFace weights.")
                continue
            out_npz = args.preds_dir / args.suite / m_id / f"{spec.name}.npz"
            if out_npz.exists() and not args.force:
                logging.info("[checkpoint] %s already exists; skipping.", out_npz)
                continue
            preds_by_p, syn_ctrl = run_dl_or_scfm_model_on_benchmark(
                m_id,
                ctx_h5,
                test_h5,
                pert_col=spec.perturbation_col,
                ctrl_val=spec.control_value,
                ctx_col=spec.context_col,
                non_ctrl_perts=non_ctrl_perts,
                target_genes=target_genes,
                work_dir=args.work_dir / m_id,
            )
            save_cell_level_prediction_npz(
                out_path=out_npz,
                target_genes=target_genes,
                non_ctrl_perts=non_ctrl_perts,
                pred_log_by_pert=preds_by_p,
                pred_syn_ctrl_log=syn_ctrl,
            )
            logging.info("Wrote cell-level prediction bundle %s", out_npz)


def main_evaluate() -> None:
    _setup_logging()
    from .evaluate import evaluate_suite_with_checkpoints
    from .baselines import SUBSPACE_ABLATION_CONFIGS

    ap = argparse.ArgumentParser(description="Stage 4: Evaluate predictions with checkpointing & 10,000-draw bootstrap CIs.")
    ap.add_argument("--splits-dir", type=Path, default=DEFAULT_DATA_DIR / "splits")
    ap.add_argument("--preds-dir", type=Path, default=DEFAULT_DATA_DIR / "predictions")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--suites", nargs="+", default=[SUITE_CANONICAL], choices=[SUITE_CANONICAL, SUITE_MAXPERTURB])
    ap.add_argument("--models", nargs="+", default=None, help="Explicit model IDs (defaults to all available models per suite).")
    ap.add_argument(
        "--include-dl-checkpoints",
        action="store_true",
        help="Include all deep generative (scVI, CPA/scGen) & foundation model (Stack, STATE, UCE, scGPT, TranscriptFormer, Geneformer) checkpoints on canonical_4suite.",
    )
    ap.add_argument("--include-ablations", action="store_true")
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for suite in args.suites:
        if args.models is not None:
            suite_models = list(args.models)
        elif suite == SUITE_CANONICAL and args.include_dl_checkpoints:
            suite_models = list(ALL_CANONICAL_MODEL_IDS)
        else:
            suite_models = list(PRIMARY_MODEL_IDS)

        summary = evaluate_suite_with_checkpoints(
            suite=suite,
            splits_dir=args.splits_dir,
            preds_dir=args.preds_dir,
            results_dir=args.results_dir,
            model_ids=suite_models,
            n_bootstrap=args.n_bootstrap,
            output_stem=f"{suite}_summary",
            force=args.force,
        )
        print(f"[{suite}] Saved {args.results_dir / f'{suite}_summary.json'}")
        for m_id, m_doc in summary["models"].items():
            bm = m_doc["benchmark_macro"]
            print(
                f"  {m_id:24s} | ΔHVG={bm['d_hvg']['mean']:.4f} [{bm['d_hvg']['ci95_low']:.4f}, {bm['d_hvg']['ci95_high']:.4f}] "
                f"| ΔDEG50={bm['d_deg50']['mean']:.4f} | PDS={bm['pds']['mean']:.4f}"
            )

    if args.include_ablations and SUITE_CANONICAL in args.suites:
        ab_ids = list(SUBSPACE_ABLATION_CONFIGS.keys())
        evaluate_suite_with_checkpoints(
            suite=SUITE_CANONICAL,
            splits_dir=args.splits_dir,
            preds_dir=args.preds_dir,
            results_dir=args.results_dir,
            model_ids=ab_ids,
            reference_model_ids=("ablate_step0_perturb_mean",),
            n_bootstrap=args.n_bootstrap,
            output_stem="ablation_4suite_summary",
            force=args.force,
        )
        print(f"[ablations] Saved {args.results_dir / 'ablation_4suite_summary.json'}")


def main_figures() -> None:
    _setup_logging()
    from .plotting import generate_all_figures_from_checkpoints

    ap = argparse.ArgumentParser(description="Stage 5: Render publication figures strictly from checkpointed JSON summaries.")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"])
    ap.add_argument("--dpi", type=int, default=400)
    args = ap.parse_args()

    written = generate_all_figures_from_checkpoints(
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        formats=args.formats,
        dpi=args.dpi,
    )
    for p in written:
        print(f"[figure] Wrote {p}")
