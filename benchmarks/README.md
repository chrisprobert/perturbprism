# PerturbPrism Benchmarks & Reproduction Suite

This directory contains all benchmark infrastructure, dataset downloaders, air-gapped zero-shot split builders, comparator baselines (linear, deep generative, and single-cell foundation models), calibrated and conventional evaluation metrics, checkpointed bootstrap summaries, and plotting scripts used in the PerturbPrism paper.

## Contents

- [`config.py`](config.py) — Public dataset URLs, 11 zero-shot benchmark split definitions (`canonical_4suite` & `maxperturb_7suite`), and full comparator registry.
- [`download.py`](download.py) — Stage 1: Download raw `.h5ad` datasets from HuggingFace and CZ CELLxGENE.
- [`preprocess.py`](preprocess.py) — 15,012-gene HGNC CSR alignment, exact UMI count recovery (`log1p_min_quantum`, `linear_min_quantum`), and `log1p_10k` normalization.
- [`splits.py`](splits.py) — Stage 2: Air-gapped zero-shot split builder (`public_blind` vs. `private_gt`) with automated zero-leakage assertions.
- [`baselines.py`](baselines.py) — Linear comparators (`zero_ctrl`, `perturb_mean`, `nearest_celltype`, `pca_ridge` [Ahlmann-Eltze et al., 2025], `linear_ridge_transfer`), PerturbPrism wrapper (delegating to [`../perturbprism.py`](../perturbprism.py)), and stepwise ablations.
- [`dl_baselines.py`](dl_baselines.py) — GPU deep generative autoencoders (`scvi`, `cpa_scgen`) and single-cell foundation models (`stack`, `state`, `uce`, `scgpt`, `transcriptformer`, `geneformer`).
- [`metrics.py`](metrics.py) — Calibrated perturbation metrics (`WMSE`, `WMSE Skill`, `DEG-Weighted R²`, `r(Δ_pert DEGs)`, `NIR`, `Mean Calibrated Score` per Miller et al., 2026) and conventional metrics (`ΔHVG`, `ΔDEG50`, `PDS`, `DirMatch`).
- [`evaluate.py`](evaluate.py) — Stage 4: Checkpointed evaluation + 10,000-draw perturbation-clustered bootstrap CIs and paired Wilcoxon tests.
- [`plotting.py`](plotting.py) — Stage 5: Checkpoint-only benchmark figure renderer.
- [`scripts/`](scripts/) — Numbered CLI entrypoints (`01_download_data.py` .. `05_make_figures.py`, `run_all.py`).
- [`data/vocab/stack_15012_genes.txt`](data/vocab/stack_15012_genes.txt) — Canonical 15,012 human HGNC protein-coding gene vocabulary.
- [`results/`](results/) — Precomputed bootstrap JSON summaries (`calibrated_paper_summary.json`, `canonical_4suite_summary.json`, `maxperturb_7suite_summary.json`, `ablation_4suite_summary.json`), checkpoints, and summary tables.
- [`docs/`](docs/) — Detailed [`DATA_AND_SPLITS.md`](docs/DATA_AND_SPLITS.md) and [`METHODS_AND_METRICS.md`](docs/METHODS_AND_METRICS.md).

## Reproducing Paper Figures Without Recomputation (`< 3` seconds)

All publication figures in [`../figures/`](../figures/) are rendered directly from lightweight JSON summaries in [`results/`](results/) with zero `.h5ad` loading:

```bash
uv run --with matplotlib --with numpy python3 paper/make_paper_figures.py
```

## Full End-to-End Benchmark Reproduction

Run from the repository root:

```bash
# Stage 1: Download public .h5ad benchmark datasets (HuggingFace & CZ CELLxGENE)
uv run --with huggingface-hub python3 benchmarks/scripts/01_download_data.py \
    --suites canonical_4suite maxperturb_7suite

# Stage 2: Align 15,012 HGNC genes, recover raw UMI counts, and build air-gapped zero-shot splits
uv run --with numpy --with scipy --with scikit-learn --with pandas --with anndata --with h5py \
    python3 benchmarks/scripts/02_prepare_splits.py --suites canonical_4suite maxperturb_7suite --export-h5ad-splits

# Stage 3a (CPU): Fit & predict PerturbPrism + all linear baselines + stepwise ablations
uv run --with numpy --with scipy --with scikit-learn \
    python3 benchmarks/scripts/03_fit_and_predict.py \
    --suites canonical_4suite maxperturb_7suite \
    --models perturbprism zero_ctrl perturb_mean nearest_celltype pca_ridge linear_ridge_transfer \
    --include-ablations

# Stage 3b (GPU): Run scVI, CPA/scGen, Stack, STATE, UCE, scGPT, TranscriptFormer & Geneformer V2
uv run python3 benchmarks/scripts/03b_fit_dl_and_foundation.py \
    --suite canonical_4suite --models scvi cpa_scgen stack state uce scgpt transcriptformer geneformer

# Stage 4: Score predictions with checkpointing & 10,000-draw perturbation-clustered bootstrap CIs
uv run --with numpy --with scipy \
    python3 benchmarks/scripts/04_evaluate.py \
    --suites canonical_4suite maxperturb_7suite --include-dl-checkpoints --include-ablations

# Stage 5: Render benchmark figures from JSON checkpoints
uv run --with matplotlib --with numpy python3 benchmarks/scripts/05_make_figures.py
```
