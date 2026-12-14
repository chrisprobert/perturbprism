<p align="center">
  <img src="https://raw.githubusercontent.com/chrisprobert/perturbprism/main/perturbprism-logo.svg" alt="PerturbPrism" width="420"/>
</p>

<h3 align="center">Closed-form cross-cell-type single-cell perturbation prediction</h3>

---

**PerturbPrism** predicts single-cell transcriptional responses to chemical, genetic (CRISPRi), cytokine, or donor perturbations in an **unmeasured target cell type** given only:
1. Perturbed and unperturbed control cells from one or more reference cell types, and
2. Unperturbed control cells from the target cell type(s).

The entire method lives in a single, readable, self-contained file: **[`perturbprism.py`](https://github.com/chrisprobert/perturbprism/blob/main/perturbprism.py)**.

## Installation

```bash
pip install perturbprism                # core package (numpy, scipy, scikit-learn)
pip install "perturbprism[anndata]"     # with AnnData / pandas support
```

Or from source with [`uv`](https://docs.astral.sh/uv/):

```bash
uv pip install -e ".[anndata]"
```

## Quickstart

PerturbPrism expects **log1p-normalized expression** (e.g., `sc.pp.normalize_total(adata, target_sum=1e4); sc.pp.log1p(adata)`).

### AnnData (`scanpy` / `pertpy` workflow)

```python
import perturbprism as pp

model = pp.PerturbPrism()
model.fit(
    reference_adata,
    perturbation_key="drug",
    control_label="DMSO",
    cell_type_key="cell_type",
)

# Predict single-cell perturbed expression in unseen target cell types -> AnnData
pred_adata = model.predict(target_ctrl_adata, cell_type_key="cell_type")

# Or predict only specific perturbations
pred_sub = model.predict(target_ctrl_adata, perturbations=["Belinostat", "Dabrafenib"])

# Or inspect pseudobulk shifts directly as a DataFrame
shifts = model.predict_shifts(target_ctrl_adata)
df = shifts.to_dataframe(target_cell_type="myeloid leukocyte")
```

Or as a one-liner:

```python
import perturbprism as pp

pred_adata = pp.predict(
    reference_adata,
    target_ctrl_adata,
    perturbation_key="drug",
    control_label="DMSO",
    cell_type_key="cell_type",
)
```

### Pure NumPy / SciPy arrays

```python
import perturbprism as pp

model = pp.PerturbPrism().fit(
    X_ref,
    perturbations=ref_perts,
    control_label="DMSO",
    cell_types=ref_cell_types,
    gene_names=genes,
)
# Returns dict[perturbation_name -> float32 ndarray (n_target_cells, n_genes)]
pred_cells = model.predict(X_target_ctrl, cell_types=target_cell_types)
```

---

## How PerturbPrism Works

<p align="center">
  <img src="https://raw.githubusercontent.com/chrisprobert/perturbprism/main/figures/paper_fig1_perturbprism_method.png" alt="Fig. 1: Architecture, response formulation, and cross-cell-type benchmark accuracy of PerturbPrism" width="100%"/>
</p>

> **Fig. 1 | Architecture, response formulation, and cross-cell-type benchmark accuracy of PerturbPrism.** Closed-form pseudobulk transfer equation and non-negative single-cell realization (top), analytical response curves of the four closed-form operations (**a–d**), stepwise component ablation across 111 held-out pre-test validation tasks (**e**), and held-out cross-cell-type Mean Calibrated Score across primary human PBMC drugs, multi-lineage CRISPRi knockdowns, and Tahoe-100M cancer drugs (**f**).

Everything is implemented transparently in [`perturbprism.py`](perturbprism.py) across four closed-form components plus non-negative single-cell realization:

1. **Weight similar reference cell types** (`compute_context_weights`):
   Pool reference cell-type shifts with weights $w_{p,q,c} \propto \sqrt{n_{p,c}} \max(\cos(\mu_{q,H}, \mu_{c,H}), 0)^2$ over the top-2,000 control-only highly variable genes.
2. **Denoise background genes** (`denoise_splithalf_james_stein`):
   Project the pooled shift onto a 64-dimensional joint SVD basis $V_J$ and shrink low-rank coordinates by split-half Spearman–Brown reliability $\beta_{\text{sub}} = 2 r_+ / (1 + r_+)$. Orthogonal gene residuals pass through a positive-part empirical-Bayes James–Stein noise gate driven by leave-one-perturbation-out (vs-rest) Welch $t$-statistics, $(t^2 - 1)_+ / (t^2 + 2)$, zeroing ~70% of null background genes while passing true DEGs unshrunk.
3. **Smooth shifts by basal expression & direct CRISPRi knockdown** (`apply_basal_gate_and_knockdown`):
   Rational scaling factors attenuate downregulation of genes silent in target controls ($\gamma^\downarrow = \min(1.2, (\mu_q + 0.05)/(\bar{\mu}_c + 0.05))$) and unsupported cell-type-specific induction ($\gamma^\uparrow$). For genetic knockdowns of an expressed target gene $g^\star$, direct physical repression sets $\delta_{g^\star} = -0.88\,\mu_{q, g^\star}$.
4. **Map to target manifold & restore zero-bias contrast** (`project_to_target_manifold`, `restore_contrast`):
   Blend gated shifts onto the 32-dimensional target control SVD manifold $V_q$ with weight $\lambda_q = 0.35 - 0.20\,r_{\text{ctrl}}^2$, and restore perturbation-specific contrast around the cohort mean whenever off-diagonal cosine collinearity exceeds $0.72$.
5. **Closed-form multiplicative single-cell realization** (`realize_single_cells`):
   Apply additive translation $\hat{x}_{i,g} = x_{i,g} + \hat{\delta}_{p,q,g}$ for induced genes and proportional scaling $\hat{x}_{i,g} = x_{i,g}(1 + \hat{\delta}_{p,q,g} / \mu_{q,g}) \ge 0.08\,x_{i,g} \ge 0$ for repressed genes — guaranteeing non-negativity and **exact** pseudobulk mean preservation with zero `max(0, ·)` clipping bias.

---

## Headline Benchmark Results

<p align="center">
  <img src="https://raw.githubusercontent.com/chrisprobert/perturbprism/main/figures/paper_fig2_benchmark_comparison.png" alt="Fig. 2: Zero-shot cross-cell-type perturbation prediction across model families" width="100%"/>
</p>

> **Fig. 2 | Zero-shot cross-cell-type perturbation prediction across model families.** Synchronized comparison of PerturbPrism against 12 published foundation, deep generative, and linear comparators anchored between constant negative controls and 50/50 split-half pseudoreplicates across three held-out cross-cell-type perturbation benchmarks (**a–d**; error bars show 95% perturbation-clustered bootstrap CIs, $B = 10{,}000$), per-dataset accuracy across drug, CRISPRi, and human liver donor benchmarks (**e**), and scaling across seven screens ($P = 713$ perturbations, $S = 986$ cell-type splits; **f**).

Equal-weighted mean across three held-out cross-cell-type perturbation benchmarks — **Human PBMC Drugs** (Burkhardt et al., 2023; 14 drugs), **Unseen Multi-Lineage Replogle CRISPRi** (Replogle et al., 2022; 20 knockdowns), and **Tahoe-100M Cancer Drugs** (Zhang et al., 2025; 8 drugs) — evaluated on calibrated metrics anchored between constant negative controls ($\mu_0$, $\mu_{\text{all}}$) and synthetic 50/50 split-half pseudoreplicates (Miller et al., *Nat. Biotechnol.* 2026; $B = 10{,}000$ perturbation-clustered bootstrap draws):

| Method | Category | Params | Mean Cal. Score `[95% CI]` | DEG-Weighted $R^2$ | WMSE Skill | $r(\Delta_{\text{pert}}\text{ DEGs})$ | NIR ($L_2$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *50/50 Split-Half Pseudoreplicate* | *Pos. Ctrl* | *—* | *0.544 `[0.482, 0.606]`* | *0.251* | *0.250* | *0.544* | *0.837* |
| **PerturbPrism (Ours, #1)** | **Closed-Form** | **21†** | **0.537 `[0.472, 0.599]`** | **0.333** | **0.280** | **0.531** | **0.773** |
| Nearest Cell-Type Shift | Linear | 0 | 0.451 `[0.385, 0.515]` | 0.210 | 0.142 | 0.466 | 0.712 |
| CPA / scGen | Deep Gen. | 15.8M | 0.451 `[0.384, 0.518]` | 0.157 | 0.112 | 0.459 | 0.758 |
| scVI | Deep Gen. | 19.4M | 0.441 `[0.380, 0.501]` | 0.161 | 0.109 | 0.438 | 0.751 |
| Pooled Mean Shift | Linear | 0 | 0.440 `[0.378, 0.501]` | 0.203 | 0.137 | 0.459 | 0.691 |
| Cross-Context PC Ridge | Linear | 0.97M | 0.411 `[0.345, 0.475]` | 0.225 | 0.154 | 0.406 | 0.638 |
| PCA + Ridge (Ahlmann-Eltze, 2025) | Linear | 0.03M | 0.396 `[0.339, 0.451]` | 0.165 | 0.099 | 0.390 | 0.665 |
| CellGemma-E4B\* | Published FM | 4.5B | 0.350 `[0.281, 0.418]` | 0.106 | 0.035 | 0.335 | 0.645 |
| TranscriptFormer | Published FM | 430M | 0.347 `[0.278, 0.416]` | 0.170 | 0.093 | 0.317 | 0.593 |
| Geneformer V2 | Published FM | 316M | 0.345 `[0.279, 0.412]` | 0.156 | 0.082 | 0.317 | 0.599 |
| UCE | Published FM | 650M | 0.334 `[0.263, 0.405]` | 0.164 | 0.088 | 0.294 | 0.581 |
| scGPT | Published FM | 52M | 0.263 `[0.186, 0.338]` | 0.078 | −0.001 | 0.195 | 0.555 |
| Stack | Published FM | 218M | 0.225 `[0.150, 0.300]` | −0.015 | −0.112 | 0.164 | 0.574 |
| *Unperturbed Target Cells ($\mu_0$)* | *Neg. Ctrl* | *0* | *0.124 `[0.041, 0.208]`* | *−0.046* | *−0.134* | *−0.039* | *0.500* |

*\*Tahoe-100M is included in CellGemma-E4B training. †21 hyperparameters, no data-dependent parameters.* Across all **seven large-scale screens** ($P = 713$ perturbations, $S = 986$ cell-type splits), PerturbPrism ranks **#1 on all 7 screens** (0.559 equal-weighted screen mean; 0.535 across all 713 perturbations).

---

## Repository Layout

- **[`perturbprism.py`](https://github.com/chrisprobert/perturbprism/blob/main/perturbprism.py)** — Complete, self-contained PerturbPrism package (single file).
- **[`benchmarks/`](https://github.com/chrisprobert/perturbprism/tree/main/benchmarks)** — Full benchmark reproduction suite: dataset downloaders, 15,012-gene alignment & air-gapped zero-shot split builders, all linear / deep generative / foundation model comparators, calibrated & conventional metrics, 10,000-draw bootstrap evaluation scripts, precomputed JSON results, and detailed docs. See **[`benchmarks/README.md`](https://github.com/chrisprobert/perturbprism/blob/main/benchmarks/README.md)**.
- **[`paper/`](https://github.com/chrisprobert/perturbprism/tree/main/paper)** — Manuscript Typst source, compiled PDF, and zero-recomputation figure generator (`make_paper_figures.py`).
- **[`figures/`](https://github.com/chrisprobert/perturbprism/tree/main/figures)** — Publication figures (vector PDF + 400-DPI PNG).
- **[`tests/`](https://github.com/chrisprobert/perturbprism/tree/main/tests)** — Fast unit & synthetic end-to-end tests (`pytest tests/ -v`).

## Running Tests

```bash
uv run --with pytest --with numpy --with scipy --with scikit-learn --with pandas --with anndata --with h5py --with matplotlib pytest tests/ -v
```

## Citation

```bibtex
@article{probert2026perturbprism,
  title={Perturbation prediction via closed-form shrinkage},
  author={Probert, Chris},
  year={2026}
}
```
