# Benchmarked Methods, Closed-Form `Subspace` Estimator, and Statistical Metrics

This document details all **15 benchmarked models** across Linear/Subspace (`models.py`), Deep Generative Autoencoders (`dl_baselines.py`), and Single-Cell Foundation Models (`dl_baselines.py`), together with all differential expression, specificity, and 10,000-draw perturbation-clustered bootstrap confidence interval formulas (`metrics.py`, `evaluate.py`).

---

## 1. Summary of All Covered Methods & Weight Provenance

For published deep learning and foundation model baselines, we use **official published pretrained weights and official repositories/CLIs** wherever available, fitting lightweight context transfer/transition heads strictly on `context.h5ad` (zero test leakage) only when a pretrained model does not natively accept arbitrary small-molecule/donor perturbation tokens:

| Model ID | Method | Family | Params | Official Code & Published Weights | Split Fitting Regime |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `zero_ctrl` | **Unperturbed Control (`ZeroShift`)** | Floor | `0` | Built-in (`models.py`) | Identity query control ($\hat{X}_{p,q} = X_{0,q}$) |
| `perturb_mean` | **Linear Shift (`PerturbMean`)** | Linear | `0` | Built-in (`models.py`) | Pooled context shift $\max(0, X_{0,q} + \bar{\Delta}_p)$ |
| `nearest_celltype` | **Nearest Cell Type** | Linear | `0` | Built-in (`models.py`) | HVG-2,000 control cosine-matched prompt lineage shift |
| `pca_ridge` | **PCA + Ridge (Ahlmann-Eltze, 2025)** | Linear | `0.03M` | Verbatim `solve_y_axb` (`models.py`) | Bilinear PCA + Ridge (`K=10, λ=0.1`) on prompt pseudobulks |
| `linear_ridge_transfer` | **Linear Ridge Transfer** | Linear | `0.97M` | Built-in (`models.py`, `RidgeCV`) | Leave-one-context-out `RidgeCV` on 64d SVD gene modules |
| **`subspace`** | **`Subspace` (Ours)** | **Subspace** | **`0` (19 consts)** | **Built-in (`models.py`)** | **Closed-form context-weighted Wiener subspace + basal gate + multiplicative realization** |
| `scvi` | **scVI** | Deep Generative | `19.4M` | `scvi-tools` (`scvi.model.SCVI`, NB-VAE) | Trained per split on `concat(context.h5ad, test_ctrl.h5ad)` |
| `cpa_scgen` | **CPA / scGen** | Deep Generative | `15.8M` | `CPAScGenAutoencoder` (`dl_baselines.py`) | Adversarial gradient-reversal basal AE + latent vector shift on `(context, test_ctrl)` |
| `stack` | **Stack (Published Weights)** | Foundation Model | `217.8M` | `ArcInstitute/stack` + HF `arcinstitute/Stack-Large-Aligned` | **Pure zero-shot ICL (`mode="mdm"`, `num_steps=5`, 0 retraining)** |
| `stack_retrained` | **Stack (Retrained/Aligned)** | Foundation Model | `959.0M` | `ArcInstitute/stack` (`ICL_FinetunedModel`) | Pretrained + aligned on split-disjoint corpus (`0%` benchmark overlap); zero-shot ICL |
| `state` | **STATE (`SE-600M` + `ST`)** | Foundation Model | `600.0M` | `ArcInstitute/state` + HF `arcinstitute/SE-600M` | Published `SE-600M` embeddings + `state tx train` strictly on `context.h5ad` |
| `uce` | **UCE (33-Layer)** | Foundation Model | `674.8M` | `snap-stanford/UCE` + HF `minwoosun/uce-650m` | Published 33L `UCE` embeddings + `context.h5ad` Ridge/FiLM-MLP transfer |
| `scgpt` | **scGPT (Whole-Human)** | Foundation Model | `51.9M` | `bowang-lab/scGPT` + HF `perturblab/scgpt-human` | Published `best_model.pt` + top-2 transformer & MVC decoder fine-tuned on `context.h5ad` |
| `transcriptformer` | **TranscriptFormer (`TF-Sapiens`)** | Foundation Model | `429.9M` | `czi-ai/transcriptformer` (`tf-sapiens`) | Published `tf-sapiens` cell embeddings + `context.h5ad` Ridge/FiLM-MLP transfer |
| `geneformer` | **Geneformer V2 (`Genecorpus-104M`)** | Foundation Model | `316.4M` | HF `ctheodoris/Geneformer` (`Geneformer-V2-316M`) | Published `V2-316M` rank-value CLS embeddings + `context.h5ad` Ridge/FiLM-MLP transfer |

---

## 2. Linear & Subspace Baseline Formulations (`models.py`)

Let $\mathcal{C}_{\text{ctx}} = \{1, \dots, C\}$ denote prompt lineages, $\mathcal{C}_{\text{query}} = \{1, \dots, Q\}$ denote held-out query lineages, $\mu_c^{\text{ctrl}}, \Delta_{p,c} \in \mathbb{R}^{15012}$ denote prompt control means and shifts, and $X_{q,0} \in \mathbb{R}^{n_{q,0} \times 15012}_{\ge 0}$ denote unperturbed query control cells with mean $\mu_q^{\text{ctrl}}$.

- **Linear Shift (`PerturbMean`)**: $\hat{X}_{p,q} = \max(0,\, X_{q,0} + \mathbf{1}\Delta_{p,\text{pool}}^\top)$.
- **Nearest Cell Type**: Selects $c^\star(q) = \arg\max_{c} \cos(\mu_{q,H}^{\text{ctrl}}, \mu_{c,H}^{\text{ctrl}})$ over blind top-2,000 HVGs $H$ ($n_{c,0}, n_{p,c} \ge 3$) and applies $\max(0,\, X_{q,0} + \mathbf{1}\Delta_{p,c^\star(q)}^\top)$.
- **PCA + Ridge (Ahlmann-Eltze et al., *Nature Methods* 2025)**: Solves $Y_{\text{train}} = A W B_{\text{train}} + c\mathbf{1}^\top$ (`solve_y_axb`, $K=10$ unscaled PCs, $\lambda_A = \lambda_B = 0.1$) on prompt pseudobulks and predicts $\hat{\Delta}_{\text{all}} = A W B_{\text{cond}} + c\mathbf{1}^\top$.
- **Linear Ridge Transfer**: Projects onto top $K=64$ joint SVD gene modules $V_{64}$ of centered `context + query_ctrl`, fits leave-one-context-out `RidgeCV` predicting module residuals $(\Delta_{p,c} - \bar{\Delta}_{p,-c})V_{64}$ from $[\bar{\Delta}_{p,-c}V_{64},\, z_c,\, z_c \odot (\bar{\Delta}_{p,-c}V_{64})]$, and blends raw shift, basal down-regulation ratio gating, and module-transferred shift via a second `RidgeCV` gate.

### Closed-Form `Subspace` Estimator (`predict_subspace`)

1. **Sample-size & cosine-similarity context weighting**:
   $$w_{p,q,c} \propto \sqrt{n_{p,c}} \cdot \max\!\big(\cos(\mu_{q,H}^{\text{ctrl}}, \mu_{c,H}^{\text{ctrl}}),\, 0\big)^2, \qquad \bar{\Delta}_{p,q} = \sum_c w_{p,q,c}\Delta_{p,c}, \quad \bar{\mu}_{p,q}^{\text{ctx}} = \sum_c w_{p,q,c}\mu_c^{\text{ctrl}}.$$
2. **Orthogonal split-half Spearman–Brown + $t^4$ Butterworth–Wiener denoising**:
   Using orthonormalized $r_{\text{joint}} = 64$ joint SVD basis $V_J$, decompose $\bar{\Delta}_{p,q} = \Delta_{\text{sub}} + \Delta_{\text{res}}$ ($\Delta_{\text{sub}} = (\bar{\Delta}_{p,q}V_J)V_J^\top$). From 50/50 context cell split-halves, compute Spearman–Brown reliabilities $\beta_{\text{sub}}, \beta_{\text{res}} \in [0, 1]$ and $t$-statistic $t_{p,q}$ ($\tau = 2.8$):
   $$\Delta^{\text{den}}_{p,q} = \beta_{\text{sub}}\Delta_{\text{sub}} + \left(\beta_{\text{res}}^2 + (1 - \beta_{\text{res}}^2)\frac{t_{p,q}^4}{t_{p,q}^4 + \tau^4}\right) \odot \Delta_{\text{res}}.$$
3. **Smooth rational basal gating**:
   $$\gamma^{\downarrow}_{g} = \min\!\left(1.20,\; \frac{\mu_{q,g}^{\text{ctrl}} + 0.05}{\bar{\mu}_{p,q,g}^{\text{ctx}} + 0.05}\right), \quad \gamma^{\uparrow}_{g} = \frac{\mu_{q,g}^{\text{ctrl}} + 0.02}{\mu_{q,g}^{\text{ctrl}} + 0.02 + 0.10\max(\bar{\mu}_{p,q,g}^{\text{ctx}} - 5\mu_{q,g}^{\text{ctrl}},\, 0)}.$$
4. **Query control manifold projection ($V_{q,16}$)**:
   Blends $(1 - \lambda_q)\Delta^{\text{basal}}_{p,q} + \lambda_q(\Delta^{\text{basal}}_{p,q}V_{q,16})V_{q,16}^\top$ with $\lambda_q = \operatorname{clip}(0.35 - 0.20\,r_{\text{ctrl}}^2, 0, 1)$.
5. **Direct CRISPRi target knockdown**: Sets $\Delta_{p,q,g^\star} = -0.88\,\mu_{q,g^\star}^{\text{ctrl}}$ when perturbation $p$ targets expressed gene $g^\star$.
6. **Scale-safe off-diagonal shared-drift filter (`P >= 3`)**: Subtracts $\alpha_{\text{sh}} = 0.30\,\max(0, \bar{c}_{\text{off}} - 0.25)/0.75$ of cross-perturbation mean $\bar{\Delta}_{\cdot,q}$ when mean off-diagonal cosine $\bar{c}_{\text{off}} > 0.25$, floored at $-0.92\,\mu_q^{\text{ctrl}}$ to yield desired shift $\delta_{p,q}$.
7. **Closed-form multiplicative repression (`realize_closed_form_multiplicative`, zero clipping bias)**:
   For $\delta_{p,q,g} < 0$, applies cell shift $\hat{d}_{p,q,g} = \delta_{p,q,g}$ and centered basal slope $\hat{b}_{p,q,g} = \delta_{p,q,g} / \mu_{q,g}^{\text{ctrl}} \in [-0.92, 0]$:
   $$\hat{x}_{i,g} = \max\!\Big(0,\; x_{i,g} + \delta_{p,q,g} + (x_{i,g} - \mu_{q,g}^{\text{ctrl}})\frac{\delta_{p,q,g}}{\mu_{q,g}^{\text{ctrl}}}\Big) = x_{i,g}\!\left(1 + \frac{\delta_{p,q,g}}{\mu_{q,g}^{\text{ctrl}}}\right) \ge 0.08\,x_{i,g} \ge 0,$$
   achieving **exact post-`max(0, ·)` mean preservation** ($\bar{\hat{x}}_{\cdot,g} - \mu_{q,g}^{\text{ctrl}} \equiv \delta_{p,q,g}$) with zero iterative root-finding.

---

## 3. Deep Generative & Foundation Model Implementations (`dl_baselines.py`)

- **`scVI` (`run_scvi_on_benchmark`)**: Fits `scvi.model.SCVI` (`n_hidden=256, n_latent=32, n_layers=2, gene_likelihood="nb", encode_covariates=True, deeply_inject_covariates=True`) on raw integer counts of `concat(context.h5ad, test_ctrl.h5ad)` with `batch_key="cell_context_cov"` and `categorical_covariate_keys=["perturbation_cov"]`. Infers posterior basal latents $z_{\text{test}}$, adds context-stratified residual latent shift $\Delta z_p$, and decodes counterfactual Negative Binomial rates under target `perturbation_cov = p` vs. synthetic control `ctrl_val`.
- **`CPA / scGen` (`run_cpa_scgen_on_benchmark`)**: Trains a 3-layer LayerNorm-SiLU basal encoder + decoder (`latent_dim=128, hidden_dim=512`) with gradient-reversal adversarial discriminators (`pert_disc`, `ctx_disc`) on `concat(context.h5ad, test_ctrl.h5ad)` in `log1p_10k` space, then decodes counterfactual query cells via $z_{\text{basal}}(x_i) + e_{\text{pert}}(p) + \Delta z_{p,\text{emp}} + e_{\text{ctx}}(q)$.
- **`Stack` (`run_stack_published_on_benchmark`)**: Downloads official published `arcinstitute/Stack-Large-Aligned` checkpoint from HuggingFace and runs `ICL_FinetunedModel.get_incontext_generation(mode="mdm", num_steps=5, prompt_ratio=0.25, context_ratio=0.40)` directly on `(context_subset, test_ctrl)` for each condition (`ctrl_val` + perturbations).
- **`STATE` (`run_state_on_benchmark`)**: Downloads official published `arcinstitute/SE-600M` (`se600m_epoch16.ckpt`, `protein_embeddings.pt`, `config.yaml`), embeds `context.h5ad` and `test_ctrl.h5ad` via `state emb transform`, trains `StateTransitionPerturbationModel` (`state tx train`, `output_space=all`, `hidden_dim=512`, `1,500` steps) strictly on `context.h5ad`, and runs deterministic paired inference on `test_ctrl` `SE-600M` embeddings.
- **`UCE`, `TranscriptFormer`, `Geneformer V2`, and `scGPT`**: Extract frozen cell embeddings on `context.h5ad` and `test_ctrl.h5ad` using each model's official published weights (`minwoosun/uce-650m` 33L, CZI `tf-sapiens` 429M, `ctheodoris/Geneformer` `Geneformer-V2-316M`, and `perturblab/scgpt-human` 51M), match each perturbed context cell to its $k=16$ nearest context control neighbors in FM embedding space, and train a zero-leakage `Ridge + FiLM-MLP` shift predictor strictly on `context.h5ad` (plus top-2 transformer layer & MVC inner-product decoder fine-tuning for `scGPT`).

---

## 4. Metrics & 10,000-Draw Perturbation-Clustered Bootstrap (`metrics.py`, `evaluate.py`)

- **Per-split metrics**: Welch two-sample $t$-test + Benjamini–Hochberg FDR (`α = 0.05`) ranking ground-truth top-50 DEGs ($D_{50}$) and top-2,000 HVGs ($H_{2000}$):
  - **`ΔHVG`**: $\operatorname{corr}(\Delta^{\text{true}}_{H_{2000}}, \hat{\Delta}_{H_{2000}})$.
  - **`ΔDEG50`**: $\operatorname{corr}(\Delta^{\text{true}}_{D_{50}}, \hat{\Delta}_{D_{50}})$.
  - **`PDS`**: $1 - \frac{\operatorname{rank}_{\ell_1}(p) - 1}{P}$ (or $P-1$ normalization in `cell-eval` convention) over pooled perturbation shifts.
  - **`DirMatch`**: Sign accuracy on $D_{50}$; **`DE Overlap@50`**; **`Unscaled R²_DEG50`**.
- **Error bars (`bootstrap_single_model_error_bars` & `compute_paired_bootstrap_comparison`)**:
  - Resamples perturbation clusters $(1, \dots, P_b)$ with replacement $B = 10{,}000$ times (`seed = 42`) inside each benchmark $b$ to account for within-perturbation correlation across query lineages.
  - Reports `mean`, `SEM`, and percentile `95% CI` (`[2.5%, 97.5%]`) at per-benchmark, **Benchmark-Macro**, and **Perturbation-Macro** levels, plus paired `Subspace − Comparator` `95% CIs`, two-sided bootstrap $p$-values, paired Wilcoxon signed-rank $p$-values, and win/tie/loss counts.
