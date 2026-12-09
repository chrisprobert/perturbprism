# Datasets, Preprocessing, and Zero-Shot Split Protocol

This document specifies the public single-cell perturbation datasets, raw UMI count recovery and normalization rules, and exact air-gapped zero-shot split definitions implemented in [`config.py`](../src/subspace_bench/config.py), [`preprocess.py`](../src/subspace_bench/preprocess.py), and [`splits.py`](../src/subspace_bench/splits.py).

---

## 1. Public Benchmark Datasets & Download Sources

Stage 1 ([`scripts/01_download_data.py`](../scripts/01_download_data.py)) downloads all raw benchmark `.h5ad` files from public HuggingFace repositories and CZ CELLxGENE:

| Dataset Key | Modality | Public Repository / URL | Raw File(s) | Gene Symbol Column | Raw Count Recovery |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `vocab` | Vocabulary | HuggingFace `arcinstitute/Stack-Large` (also bundled as plain text at [`data/vocab/stack_15012_genes.txt`](../data/vocab/stack_15012_genes.txt)) | `basecount_1000per_15000max.pkl` | — | — |
| `openproblems_pbmc` | Small-molecule drugs (primary human PBMCs, Donor 1) | HuggingFace `arcinstitute/Stack-DrugPBMC-Example` | `openproblems_donor1.h5ad` | `var_names` | Already raw integer UMI counts |
| `replogle_perturbseq` | Genome-scale CRISPRi knockdowns (K562, RPE1, Jurkat, HepG2) | HuggingFace `arcinstitute/State-Replogle-Filtered` | `replogle_concat.h5ad` | `gene_name_index` | `log1p_min_quantum` |
| `tahoe_drug` | Cancer cell-line drug screen (Tahoe-100M plates `c36`, `c39`) | HuggingFace `arcinstitute/State-Tahoe-Filtered` | `c36.h5ad`, `c39.h5ad` | `gene_name` | `linear_min_quantum` |
| `liver_atlas` | Healthy human primary liver donors | CZ CELLxGENE (`500364df-df28-4e3c-85a7-6f702ed1a0d9.h5ad`) | `liver_healthy.h5ad` | `feature_name` | Already raw integer UMI counts (uses `adata.raw` when present) |
| `perturb_sapiens` | Ex vivo primary human tissue cytokine & drug screens | HuggingFace `arcinstitute/Perturb-Sapiens` | `PerturbSapiensv1/cytokine/{PBS,ADSF,APRIL,BAFF}.h5ad`, `PerturbSapiensv1/drug/{Dimethyl Sulfoxide,Belinostat,Crizotinib,Dabrafenib}.h5ad` | `var_names` | Already raw integer UMI counts |

```bash
# Inspect exact public download plan without fetching multi-GB files
PYTHONPATH=src uv run python3 scripts/01_download_data.py --suites canonical_4suite maxperturb_7suite --dry-run

# Download raw benchmark datasets with SHA-256 checkpointing
PYTHONPATH=src uv run python3 scripts/01_download_data.py --suites canonical_4suite maxperturb_7suite
```

---

## 2. Gene Vocabulary Alignment & Preprocessing (`preprocess.py`)

Every dataset is mapped identically into the canonical **15,012 human HGNC gene space** (`G = 15,012`) via [`align_adata_to_target_genes_csr()`](../src/subspace_bench/preprocess.py):

1. **Gene symbol matching**: Source columns are matched (case-insensitively) to `stack_15012_genes.txt` (`15,012` unique HGNC gene symbols). Source genes absent from the vocabulary are dropped; vocabulary genes absent from a dataset are zero-padded; if duplicate source columns map to the same HGNC symbol, the canonical first occurrence is preserved.
2. **Exact integer UMI recovery (prior to gene subsetting)**:
   - Public `.h5ad` files in `State-Replogle-Filtered` and `State-Tahoe-Filtered` store library-size normalized values rather than raw integer counts.
   - **`log1p_min_quantum`** (`replogle_perturbseq`): for each cell $i$ with positive entries, let $x_{i,\min} = \min_{g : X_{ig} > 0} X_{ig}$. Dividing $\operatorname{expm1}(X_{ig})$ by $\operatorname{expm1}(x_{i,\min})$ and rounding to nearest integer recovers raw integer UMI counts before 15,012-gene projection.
   - **`linear_min_quantum`** (`tahoe_drug`): dividing $X_{ig}$ by $\min_{g : X_{ig} > 0} X_{ig}$ and rounding recovers integer UMI counts.
3. **Standardized log-normalization (`normalize_log1p_10k`)**:
   After projecting onto the `15,012` target genes, every cell $i$ with aligned raw UMI count vector $c_i \in \mathbb{N}_0^{15012}$ is library-size normalized to target sum $10{,}000$ and $\log(1 + \cdot)$ transformed:
   $$X_{ig} = \log\!\left(1 + 10{,}000 \cdot \frac{c_{ig}}{\max\!\left(\sum_{g'=1}^{15012} c_{ig'},\, 1\right)}\right).$$

---

## 3. Zero-Shot Split Setup (`splits.py`)

### Task Formulation

Each benchmark partitions biological lineages (`cell_line`, `broad_cell_class`, or `cell_type`) into two **strictly disjoint** sets ($\mathcal{C}_{\text{ctx}} \cap \mathcal{C}_{\text{query}} = \emptyset$):
- **Prompt Context Lineages ($\mathcal{C}_{\text{ctx}}$)**: Observed lineages where **both** unperturbed control cells and perturbed cells ($p \in \{1, \dots, P\}$) are provided to the model (`context.h5ad` / `public_blind/*.npz`).
- **Held-Out Query Lineages ($\mathcal{C}_{\text{query}}$)**: Unseen target lineages where **only unperturbed control cells** ($X^{\text{ctrl}}_q$) are provided (`test_ctrl.h5ad` / `public_blind/*.npz`). Held-out perturbed cells ($X^{(p)}_q$) are isolated inside `private_gt/*_gt.npz` and touched exclusively by `04_evaluate.py`.

### Suite 1: `canonical_4suite` (4 Benchmarks, 34 Perturbations, 112 Zero-Shot Splits)

Matches the exact zero-shot evaluation splits of Dong et al. (*Stack*, bioRxiv 2026), on which all 15 linear, deep generative, and foundation model baselines are evaluated head-to-head:

| Benchmark | Modality | Control (`perturbation_col`) | Prompt Context Lineages ($\mathcal{C}_{\text{ctx}}$) | Held-Out Query Lineages ($\mathcal{C}_{\text{query}}$) | Context / Query Ctrl Cells | Perturbations ($P$) | Splits ($S$) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `openproblems_drug_pbmc` | Small-molecule drugs (PBMC Donor 1) | `Dimethyl Sulfoxide` (`sm_name`) | `t cell` (`broad_cell_class`) | `myeloid leukocyte`, `lymphocyte of b lineage` | `7,135` / `2,848` | **14** | **28** |
| `replogle_perturbseq` | CRISPRi knockdowns | `non-targeting` (`gene`) | `jurkat`, `k562`, `rpe1` (`cell_line`) | `hepg2` | `11,604` / `512` | **8** | **8** |
| `tahoe_drug_benchmark` | Oncology drugs (`c36`, `c39`) | `DMSO_TF` (`drug`) | `CVCL_1531` (`cell_line`) | `CVCL_1571` | `2,956` / `512` | **8** | **8** |
| `liver_donor_icl` | Primary human donor variation | `C97` (`donor_id`) | `T cell` (`cell_type`) | 18 non-T hepatic & immune lineages (`hepatocyte`, `Kupffer cell`, `endothelial cell of hepatic sinusoid`, `cholangiocyte`, `macrophage`, `mature B cell`, `NK cell`, etc.) | `5,165` / `4,962` | **4** (`C96`, `C104`, `C105`, `C115`) | **68** |
| **Total (`canonical_4suite`)** | | | | | **`26,860` / `8,834`** | **34** | **112** |

### Suite 2: `maxperturb_7suite` (`MaxPerturb-Bench` — 7 Benchmarks, 713 Perturbations, 986 Zero-Shot Splits)

Scales evaluation by >20× in perturbation count (`713` perturbations across `7` screens) to test high-throughput scaling and eliminate small-$P$ selection variance:

| Benchmark | Modality | Control | Prompt Context Lineages ($\mathcal{C}_{\text{ctx}}$) | Held-Out Query Lineages ($\mathcal{C}_{\text{query}}$) | Context / Query Ctrl Cells | Perturbations ($P$) | Splits ($S$) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `openproblems_full` | Drug (PBMC) | `Dimethyl Sulfoxide` | `t cell` | `myeloid leukocyte`, `lymphocyte of b lineage` | `8,774` / `2,048` | **14** | **28** |
| `replogle_hepg2_full` | CRISPRi | `non-targeting` | `jurkat`, `k562`, `rpe1` | `hepg2` | `78,757` / `512` | **250** | **250** |
| `replogle_rpe1_full` | CRISPRi | `non-targeting` | `jurkat`, `k562` | `rpe1` (non-cancerous retinal pigment epithelium; `0%` HepG2) | `41,136` / `512` | **180** | **180** |
| `tahoe_full` | Drug (Oncology) | `DMSO_TF` | `CVCL_1531` | `CVCL_1571` | `30,218` / `512` | **250** | **250** |
| `perturb_sapiens_cytokine_full` | Cytokine (`ADSF`, `APRIL`, `BAFF`) | `PBS` | `CD4+ alpha-beta T cell`, `CD8+ alpha-beta T cell` | 14 primary tissue & immune lineages (`fibroblast`, `B cell`, `macrophage`, `neutrophil`, `endothelial cell`, etc.) | `7,168` / `7,168` | **3** | **42** |
| `perturb_sapiens_drug_full` | Drug (`Belinostat`, `Crizotinib`, `Dabrafenib`) | `Dimethyl Sulfoxide` | `CD4+ alpha-beta T cell`, `CD8+ alpha-beta T cell` | 14 primary tissue & immune lineages | `7,168` / `7,168` | **3** | **42** |
| `liver_full` | Primary human donor variation | `C97` | `T cell` | 17 non-T hepatic & immune lineages | `5,531` / `4,957` | **13** | **194** |
| **Total (`maxperturb_7suite`)** | | | | | **`178,752` / `22,877`** | **713** | **986** |

---

## 4. Air-Gap Files & Automated Zero-Leakage Audit

Stage 2 (`02_prepare_splits.py`) writes three isolated artifacts per benchmark:
1. **`private_gt/<bench>_gt.npz`** (*Evaluator Only*): Written first, followed immediately by `del gt_norm; gc.collect()` before any model-facing statistics are computed.
2. **`public_blind/<bench>.npz`** (*Linear/Subspace Model Input*): Sufficient statistics (`mu_ctx_ctrl_by_ct`, `delta_ctx_by_ct`, `se_ctx_by_ct`, 50/50 split-halves `delta_half1`/`delta_half2`, `mu_query_ctrl`, `V_joint_128`, `V_query_64_<q>`, `blind_top2000_hvg_idx`) computed strictly from `(context, query_ctrl)`.
3. **`h5ad_splits/<bench>/{context,test_ctrl}.h5ad`** (*GPU Deep Learning & Foundation Model Input*, written with `--export-h5ad-splits`): Aligned raw UMI count AnnData files containing strictly `context` lineages and unperturbed `query` control cells.
4. **`assert_zero_split_leakage()`**: Verifies `context_lineages ∩ query_lineages == ∅` (`zero_context_holdout_overlap == True`) and `100%` control label purity in `test_ctrl` (`query_input_control_purity == 1.0`).
