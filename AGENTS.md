# Working on PerturbPrism (`perturbprism` & `benchmarks/`)

## Repository Structure

- **`perturbprism.py`** — Single-file Python package (`perturbprism`) implementing the complete closed-form PerturbPrism method with AnnData, NumPy, and precomputed bundle APIs.
- **`benchmarks/`** — Full benchmark reproduction suite (datasets, 15,012-gene preprocessing, air-gapped zero-shot splits, linear/DL/foundation comparators, calibrated & conventional metrics, bootstrap evaluation, scripts, precomputed `results/`, and `docs/`).
- **`paper/`** — Typst manuscript (`subspace_brief_communication.typ`), compiled PDF, `compile_paper.py`, and `make_paper_figures.py` (reads `benchmarks/results/calibrated_paper_summary.json` and writes to `figures/`).
- **`figures/`** — Publication figures (vector PDF + 400-DPI PNG).
- **`tests/`** — Fast synthetic unit and end-to-end tests (`test_perturbprism.py` and `test_benchmarks.py`).

## Guardrails

- **Standalone package**: Neither `perturbprism.py` nor `benchmarks/` may import from parent repository modules (`campaigns`, `evaluation`, `training`, `upstream`, `data_pipeline`).
- **Host memory safety**: Never load large `.h5ad` datasets or GPU model checkpoints locally on the host VM; use synthetic arrays for unit tests and lightweight JSON summaries in `benchmarks/results/` for figure iteration.
- **Always run tests after edits**:
  ```bash
  uv run --with pytest --with numpy --with scipy --with scikit-learn --with pandas --with anndata --with h5py --with matplotlib pytest tests/ -v
  ```
