"""Canonical dataset sources, zero-shot split specifications, and complete model registry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

BENCHMARKS_ROOT = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARKS_ROOT.parent
PACKAGE_ROOT = BENCHMARKS_ROOT
DEFAULT_DATA_DIR = BENCHMARKS_ROOT / "data"
DEFAULT_RESULTS_DIR = BENCHMARKS_ROOT / "results"
DEFAULT_FIGURES_DIR = REPO_ROOT / "figures"

N_STACK_GENES = 15012
VOCAB_FILENAME = "basecount_1000per_15000max.pkl"
VOCAB_HF_REPO = "arcinstitute/Stack-Large"
BUNDLED_GENE_LIST_PATH = BENCHMARKS_ROOT / "data" / "vocab" / "stack_15012_genes.txt"
PREBUILT_SPLITS_GCS_PREFIX = "gs://path-report-extract-arc-stack/staging/beyond_subspace/benchmarks_v1"
PREBUILT_SUITE_DIR_MAP: Dict[str, str] = {
    "canonical_4suite": "canonical_34pert_112split",
    "maxperturb_7suite": "maxperturb_all",
}


@dataclass(frozen=True)
class PublicDatasetSource:
    """Public repository specification for one raw single-cell dataset."""

    key: str
    title: str
    source_type: str  # "huggingface" | "url"
    repo_or_url: str
    filenames: Tuple[str, ...]
    citation: str
    license_note: str
    gene_name_col: Optional[str] = None
    raw_count_recovery: Optional[str] = None  # None | "log1p_min_quantum" | "linear_min_quantum"
    gcs_processed_uris: Tuple[str, ...] = ()


PUBLIC_DATASETS: Dict[str, PublicDatasetSource] = {
    "vocab": PublicDatasetSource(
        key="vocab",
        title="Canonical 15,012 Human HGNC Gene Vocabulary",
        source_type="huggingface",
        repo_or_url=VOCAB_HF_REPO,
        filenames=(VOCAB_FILENAME,),
        citation="Dong et al., Stack: Tabular Single-Cell Foundation Model, bioRxiv 2026.01.09.698608v1",
        license_note="Apache-2.0 / Arc Institute public release",
        gcs_processed_uris=(
            "gs://path-report-extract-arc-stack/processed/vocab/basecount_1000per_15000max.pkl",
        ),
    ),
    "openproblems_pbmc": PublicDatasetSource(
        key="openproblems_pbmc",
        title="OpenProblems NeurIPS Primary Human PBMC Small-Molecule Drug Screen (Donor 1)",
        source_type="huggingface",
        repo_or_url="arcinstitute/Stack-DrugPBMC-Example",
        filenames=("openproblems_donor1.h5ad",),
        citation="OpenProblems Single-Cell Perturbations (NeurIPS 2023); Dong et al., bioRxiv 2026",
        license_note="CC-BY-4.0",
        gene_name_col=None,
        gcs_processed_uris=(
            "gs://path-report-extract-arc-stack/raw/benchmarks/drug_pbmc_openproblems/openproblems_donor1.h5ad",
        ),
    ),
    "replogle_perturbseq": PublicDatasetSource(
        key="replogle_perturbseq",
        title="Replogle Multi-Lineage Genome-Scale CRISPRi Perturb-seq (K562, RPE1, Jurkat, HepG2)",
        source_type="huggingface",
        repo_or_url="arcinstitute/State-Replogle-Filtered",
        filenames=("replogle_concat.h5ad",),
        citation="Replogle et al., Cell 2022; Nadig et al., Nat. Genet. 2025; Adduri et al. (STATE), 2025",
        license_note="CC-BY-4.0",
        gene_name_col="gene_name_index",
        raw_count_recovery="log1p_min_quantum",
        gcs_processed_uris=(
            "gs://path-report-extract-arc-stack/raw/benchmarks/replogle_perturbseq/replogle_concat.h5ad",
        ),
    ),
    "tahoe_drug": PublicDatasetSource(
        key="tahoe_drug",
        title="Tahoe-100M Cancer Cell Line Drug Perturbation Benchmark Plates (c36, c39)",
        source_type="huggingface",
        repo_or_url="arcinstitute/State-Tahoe-Filtered",
        filenames=("c36.h5ad", "c39.h5ad"),
        citation="Zhang et al., Tahoe-100M, bioRxiv 2025; Adduri et al. (STATE), 2025",
        license_note="CC-BY-4.0",
        gene_name_col="gene_name",
        raw_count_recovery="linear_min_quantum",
        gcs_processed_uris=(
            "gs://path-report-extract-arc-stack/raw/benchmarks/tahoe_drug/c36.h5ad",
            "gs://path-report-extract-arc-stack/raw/benchmarks/tahoe_drug/c39.h5ad",
        ),
    ),
    "liver_atlas": PublicDatasetSource(
        key="liver_atlas",
        title="Healthy Human Pediatric & Adult Liver Atlas (CZ CELLxGENE)",
        source_type="url",
        repo_or_url="https://datasets.cellxgene.cziscience.com/500364df-df28-4e3c-85a7-6f702ed1a0d9.h5ad",
        filenames=("liver_healthy.h5ad",),
        citation="MacParland / Andrews / CZ CELLxGENE Human Liver Atlas; Dong et al., bioRxiv 2026 (Fig. 3G)",
        license_note="CC-BY-4.0",
        gene_name_col="feature_name",
        gcs_processed_uris=(
            "gs://path-report-extract-arc-stack/raw/benchmarks/liver_atlas_healthy/liver_healthy.h5ad",
        ),
    ),
    "perturb_sapiens": PublicDatasetSource(
        key="perturb_sapiens",
        title="Perturb-Sapiens Ex Vivo Primary Human Tissue Cytokine & Drug Screens",
        source_type="huggingface",
        repo_or_url="arcinstitute/Perturb-Sapiens",
        filenames=(
            "PerturbSapiensv1/cytokine/PBS.h5ad",
            "PerturbSapiensv1/cytokine/ADSF.h5ad",
            "PerturbSapiensv1/cytokine/APRIL.h5ad",
            "PerturbSapiensv1/cytokine/BAFF.h5ad",
            "PerturbSapiensv1/drug/Dimethyl Sulfoxide.h5ad",
            "PerturbSapiensv1/drug/Belinostat.h5ad",
            "PerturbSapiensv1/drug/Crizotinib.h5ad",
            "PerturbSapiensv1/drug/Dabrafenib.h5ad",
        ),
        citation="Arc Institute Perturb-Sapiens v1, 2025",
        license_note="CC-BY-4.0",
        gene_name_col=None,
        gcs_processed_uris=(
            "gs://path-report-extract-arc-stack/raw/benchmarks/perturb_sapiens/PerturbSapiensv1/cytokine/ADSF.h5ad",
            "gs://path-report-extract-arc-stack/raw/benchmarks/perturb_sapiens/PerturbSapiensv1/cytokine/APRIL.h5ad",
            "gs://path-report-extract-arc-stack/raw/benchmarks/perturb_sapiens/PerturbSapiensv1/cytokine/BAFF.h5ad",
            "gs://path-report-extract-arc-stack/raw/benchmarks/perturb_sapiens/PerturbSapiensv1/cytokine/PBS.h5ad",
            "gs://path-report-extract-arc-stack/raw/benchmarks/perturb_sapiens/PerturbSapiensv1/drug/Belinostat.h5ad",
            "gs://path-report-extract-arc-stack/raw/benchmarks/perturb_sapiens/PerturbSapiensv1/drug/Crizotinib.h5ad",
            "gs://path-report-extract-arc-stack/raw/benchmarks/perturb_sapiens/PerturbSapiensv1/drug/Dabrafenib.h5ad",
            "gs://path-report-extract-arc-stack/raw/benchmarks/perturb_sapiens/PerturbSapiensv1/drug/Dimethyl Sulfoxide.h5ad",
        ),
    ),
}


@dataclass(frozen=True)
class BenchmarkSplitSpec:
    """Zero-shot counterfactual perturbation benchmark split specification."""

    suite: str
    name: str
    short_label: str
    dataset_key: str
    modality: str
    perturbation_col: str
    control_value: str
    context_col: str
    context_values: Optional[Tuple[str, ...]] = None
    holdout_values: Optional[Tuple[str, ...]] = None
    min_ctx_pert_cells: int = 10
    min_hold_pert_cells: int = 5
    max_perturbations: Optional[int] = None
    max_test_cells_per_type: Optional[int] = 512
    max_ctx_cells_per_cond_ct: Optional[int] = None
    perturb_from_filename_filter: Optional[str] = None  # "cytokine" | "drug" for Perturb-Sapiens
    random_seed: int = 0
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


SUITE_CANONICAL = "canonical_4suite"
SUITE_MAXPERTURB = "maxperturb_7suite"

CANONICAL_4SUITE_SPECS: Tuple[BenchmarkSplitSpec, ...] = (
    BenchmarkSplitSpec(
        suite=SUITE_CANONICAL,
        name="openproblems_drug_pbmc",
        short_label="OpenProblems PBMC Drug",
        dataset_key="openproblems_pbmc",
        modality="small_molecule_drug",
        perturbation_col="sm_name",
        control_value="Dimethyl Sulfoxide",
        context_col="broad_cell_class",
        context_values=("t cell",),
        holdout_values=("myeloid leukocyte", "lymphocyte of b lineage"),
        min_ctx_pert_cells=10,
        min_hold_pert_cells=5,
        max_perturbations=None,
        max_test_cells_per_type=None,
        random_seed=0,
        description="14 small-molecule drugs: primary human T cells (prompt) -> held-out Myeloid & B cells (28 splits).",
    ),
    BenchmarkSplitSpec(
        suite=SUITE_CANONICAL,
        name="replogle_perturbseq",
        short_label="Replogle CRISPRi",
        dataset_key="replogle_perturbseq",
        modality="crispri_knockdown",
        perturbation_col="gene",
        control_value="non-targeting",
        context_col="cell_line",
        context_values=("jurkat", "k562", "rpe1"),
        holdout_values=("hepg2",),
        min_ctx_pert_cells=10,
        min_hold_pert_cells=5,
        max_perturbations=8,
        max_test_cells_per_type=512,
        random_seed=0,
        description="8 essential-gene CRISPRi knockdowns: Jurkat + K562 + RPE1 (prompt) -> unseen HepG2 (8 splits).",
    ),
    BenchmarkSplitSpec(
        suite=SUITE_CANONICAL,
        name="tahoe_drug_benchmark",
        short_label="Tahoe Cancer Drug",
        dataset_key="tahoe_drug",
        modality="small_molecule_drug",
        perturbation_col="drug",
        control_value="DMSO_TF",
        context_col="cell_line",
        context_values=("CVCL_1531",),
        holdout_values=("CVCL_1571",),
        min_ctx_pert_cells=10,
        min_hold_pert_cells=5,
        max_perturbations=8,
        max_test_cells_per_type=512,
        random_seed=0,
        description="8 oncology small-molecule drugs: cancer line CVCL_1531 (prompt) -> unseen CVCL_1571 (8 splits).",
    ),
    BenchmarkSplitSpec(
        suite=SUITE_CANONICAL,
        name="liver_donor_icl",
        short_label="Human Liver Donors",
        dataset_key="liver_atlas",
        modality="donor_variation",
        perturbation_col="donor_id",
        control_value="C97",
        context_col="cell_type",
        context_values=("T cell",),
        holdout_values=None,
        min_ctx_pert_cells=10,
        min_hold_pert_cells=5,
        max_perturbations=4,
        max_test_cells_per_type=512,
        random_seed=0,
        description="4 held-out human liver donors vs. reference donor C97: T cells (prompt) -> 18 held-out lineages (68 splits).",
    ),
)

MAXPERTURB_7SUITE_SPECS: Tuple[BenchmarkSplitSpec, ...] = (
    BenchmarkSplitSpec(
        suite=SUITE_MAXPERTURB,
        name="openproblems_full",
        short_label="OpenProblems PBMC",
        dataset_key="openproblems_pbmc",
        modality="small_molecule_drug",
        perturbation_col="sm_name",
        control_value="Dimethyl Sulfoxide",
        context_col="broad_cell_class",
        context_values=("t cell",),
        holdout_values=("myeloid leukocyte", "lymphocyte of b lineage"),
        min_ctx_pert_cells=10,
        min_hold_pert_cells=5,
        max_perturbations=None,
        max_test_cells_per_type=1024,
        max_ctx_cells_per_cond_ct=1024,
        random_seed=0,
        description="Full Donor-1 PBMC screen: T cells -> held-out Myeloid & B lineages across all 14 compounds (28 splits).",
    ),
    BenchmarkSplitSpec(
        suite=SUITE_MAXPERTURB,
        name="replogle_hepg2_full",
        short_label="Replogle HepG2",
        dataset_key="replogle_perturbseq",
        modality="crispri_knockdown",
        perturbation_col="gene",
        control_value="non-targeting",
        context_col="cell_line",
        context_values=("jurkat", "k562", "rpe1"),
        holdout_values=("hepg2",),
        min_ctx_pert_cells=25,
        min_hold_pert_cells=25,
        max_perturbations=250,
        max_test_cells_per_type=512,
        max_ctx_cells_per_cond_ct=160,
        random_seed=0,
        description="Genome-scale CRISPRi: Jurkat + K562 + RPE1 -> unseen HepG2 across 250 knockdowns (250 splits).",
    ),
    BenchmarkSplitSpec(
        suite=SUITE_MAXPERTURB,
        name="replogle_rpe1_full",
        short_label="Replogle RPE1",
        dataset_key="replogle_perturbseq",
        modality="crispri_knockdown",
        perturbation_col="gene",
        control_value="non-targeting",
        context_col="cell_line",
        context_values=("jurkat", "k562"),
        holdout_values=("rpe1",),
        min_ctx_pert_cells=25,
        min_hold_pert_cells=25,
        max_perturbations=180,
        max_test_cells_per_type=512,
        max_ctx_cells_per_cond_ct=160,
        random_seed=0,
        description="Genome-scale CRISPRi: Jurkat + K562 -> non-cancer RPE1 across 180 knockdowns (180 splits, 0% HepG2).",
    ),
    BenchmarkSplitSpec(
        suite=SUITE_MAXPERTURB,
        name="tahoe_full",
        short_label="Tahoe Oncology",
        dataset_key="tahoe_drug",
        modality="small_molecule_drug",
        perturbation_col="drug",
        control_value="DMSO_TF",
        context_col="cell_line",
        context_values=("CVCL_1531",),
        holdout_values=("CVCL_1571",),
        min_ctx_pert_cells=25,
        min_hold_pert_cells=25,
        max_perturbations=250,
        max_test_cells_per_type=512,
        max_ctx_cells_per_cond_ct=256,
        random_seed=0,
        description="Tahoe-100M oncology screen: CVCL_1531 -> unseen CVCL_1571 across 250 drugs (250 splits).",
    ),
    BenchmarkSplitSpec(
        suite=SUITE_MAXPERTURB,
        name="perturb_sapiens_cytokine_full",
        short_label="Perturb-Sapiens Cytokine",
        dataset_key="perturb_sapiens",
        modality="cytokine",
        perturbation_col="perturbation",
        control_value="PBS",
        context_col="cell_type",
        context_values=None,
        holdout_values=None,
        min_ctx_pert_cells=25,
        min_hold_pert_cells=25,
        max_perturbations=None,
        max_test_cells_per_type=512,
        max_ctx_cells_per_cond_ct=512,
        perturb_from_filename_filter="cytokine",
        random_seed=0,
        description="Ex vivo human tissue cytokines (ADSF, APRIL, BAFF vs. PBS): CD4/CD8 T cells -> 14 primary lineages (42 splits).",
    ),
    BenchmarkSplitSpec(
        suite=SUITE_MAXPERTURB,
        name="perturb_sapiens_drug_full",
        short_label="Perturb-Sapiens Drug",
        dataset_key="perturb_sapiens",
        modality="small_molecule_drug",
        perturbation_col="perturbation",
        control_value="Dimethyl Sulfoxide",
        context_col="cell_type",
        context_values=None,
        holdout_values=None,
        min_ctx_pert_cells=25,
        min_hold_pert_cells=25,
        max_perturbations=None,
        max_test_cells_per_type=512,
        max_ctx_cells_per_cond_ct=512,
        perturb_from_filename_filter="drug",
        random_seed=0,
        description="Ex vivo human tissue drugs (Belinostat, Crizotinib, Dabrafenib vs. DMSO): CD4/CD8 T cells -> 14 lineages (42 splits).",
    ),
    BenchmarkSplitSpec(
        suite=SUITE_MAXPERTURB,
        name="liver_full",
        short_label="Human Liver Donors",
        dataset_key="liver_atlas",
        modality="donor_variation",
        perturbation_col="donor_id",
        control_value="C97",
        context_col="cell_type",
        context_values=("T cell",),
        holdout_values=None,
        min_ctx_pert_cells=15,
        min_hold_pert_cells=10,
        max_perturbations=None,
        max_test_cells_per_type=512,
        max_ctx_cells_per_cond_ct=512,
        random_seed=0,
        description="Full Healthy Human Liver cross-donor shift: T cells -> 17 lineages across 13 donors (194 splits).",
    ),
)

SUITE_SPECS: Dict[str, Tuple[BenchmarkSplitSpec, ...]] = {
    SUITE_CANONICAL: CANONICAL_4SUITE_SPECS,
    SUITE_MAXPERTURB: MAXPERTURB_7SUITE_SPECS,
}

# ==============================================================================
# COMPLETE MODEL REGISTRY (LINEAR / SUBSPACE + DEEP GENERATIVE + FOUNDATION)
# ==============================================================================
PRIMARY_MODEL_IDS: Tuple[str, ...] = (
    "zero_ctrl",
    "perturb_mean",
    "nearest_celltype",
    "pca_ridge",
    "linear_ridge_transfer",
    "subspace",
)

DL_AUTOENCODER_MODEL_IDS: Tuple[str, ...] = (
    "scvi",
    "cpa_scgen",
)

FOUNDATION_MODEL_IDS: Tuple[str, ...] = (
    "stack",
    "stack_retrained",
    "state",
    "geneformer",
    "scgpt",
    "transcriptformer",
    "uce",
)

DL_AND_SCFM_MODEL_IDS: Tuple[str, ...] = DL_AUTOENCODER_MODEL_IDS + FOUNDATION_MODEL_IDS
ALL_CANONICAL_MODEL_IDS: Tuple[str, ...] = PRIMARY_MODEL_IDS + DL_AND_SCFM_MODEL_IDS


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    short_label: str
    family: str  # "floor" | "linear_subspace" | "deep_generative" | "foundation_model"
    params_m: float
    weights_source: str
    training_regime: str
    citation: str
    verified_gcs_eval_summary_uri: Optional[str] = None


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "zero_ctrl": ModelSpec(
        model_id="zero_ctrl",
        display_name="Unperturbed Control (Zero Shift)",
        short_label="Zero Shift (Ctrl)",
        family="floor",
        params_m=0.0,
        weights_source="None (identity query control)",
        training_regime="zero_shot_closed_form",
        citation="Identity baseline",
        verified_gcs_eval_summary_uri="gs://path-report-extract-arc-stack/outputs/eval/full/baseline_paper_unperturbed_ctrl/eval_summary.json",
    ),
    "perturb_mean": ModelSpec(
        model_id="perturb_mean",
        display_name="Linear Shift (PerturbMean)",
        short_label="Linear Shift (PerturbMean)",
        family="linear_subspace",
        params_m=0.0,
        weights_source="None (pooled context shift)",
        training_regime="zero_shot_closed_form",
        citation="Adduri et al. (STATE, 2025); Dong et al. (Stack, 2026)",
        verified_gcs_eval_summary_uri="gs://path-report-extract-arc-stack/outputs/eval/full/baseline_paper_perturb_mean/eval_summary.json",
    ),
    "nearest_celltype": ModelSpec(
        model_id="nearest_celltype",
        display_name="Nearest Cell Type Shift",
        short_label="Nearest Cell Type",
        family="linear_subspace",
        params_m=0.0,
        weights_source="None (HVG-2000 control cosine match)",
        training_regime="zero_shot_closed_form",
        citation="Nearest prompt lineage additive shift",
        verified_gcs_eval_summary_uri="gs://path-report-extract-arc-stack/outputs/eval/full/baseline_paper_nearest_celltype/eval_summary.json",
    ),
    "pca_ridge": ModelSpec(
        model_id="pca_ridge",
        display_name="PCA + Ridge (Ahlmann-Eltze et al., 2025)",
        short_label="PCA + Ridge (2025)",
        family="linear_subspace",
        params_m=0.03,
        weights_source="None (fit on prompt context pseudobulks, K=10, ridge=0.1)",
        training_regime="context_only_linear_ridge",
        citation="Ahlmann-Eltze, Huber & Anders, Nature Methods 2025",
        verified_gcs_eval_summary_uri="gs://path-report-extract-arc-stack/outputs/eval/full/baseline_paper_ahlmann_pca_ridge/eval_summary.json",
    ),
    "linear_ridge_transfer": ModelSpec(
        model_id="linear_ridge_transfer",
        display_name="Linear Ridge Transfer (64d SVD Modules)",
        short_label="Linear Ridge Transfer",
        family="linear_subspace",
        params_m=0.97,
        weights_source="None (leave-one-context-out RidgeCV on prompt context + query ctrl)",
        training_regime="context_only_ridge_cv",
        citation="Cross-context linear module transfer baseline",
        verified_gcs_eval_summary_uri="gs://path-report-extract-arc-stack/outputs/eval/full/baseline_paper_linear_transfer/eval_summary.json",
    ),
    "perturbprism": ModelSpec(
        model_id="perturbprism",
        display_name="PerturbPrism (Closed-Form Shrinkage)",
        short_label="PerturbPrism (Ours)",
        family="linear_subspace",
        params_m=0.0,
        weights_source="None (21 hyperparameters, no data-dependent parameters)",
        training_regime="zero_shot_closed_form",
        citation="Probert, Perturbation prediction via closed-form shrinkage (2026)",
        verified_gcs_eval_summary_uri=None,
    ),
    "subspace": ModelSpec(
        model_id="subspace",
        display_name="Subspace (Closed-Form Context-Adaptive Subspace)",
        short_label="Subspace (Ours)",
        family="linear_subspace",
        params_m=0.0,
        weights_source="None (closed-form shrinkage)",
        training_regime="zero_shot_closed_form",
        citation="This work",
        verified_gcs_eval_summary_uri=None,
    ),
    "scvi": ModelSpec(
        model_id="scvi",
        display_name="scVI (Conditional NB-VAE, scvi-tools)",
        short_label="scVI (Cond. NB-VAE)",
        family="deep_generative",
        params_m=19.44,
        weights_source="scvi-tools (scvi.model.SCVI trained per split on context + query_ctrl)",
        training_regime="split_trained_conditional_vae",
        citation="Lopez et al., Nature Methods 2018; Gayoso et al., Nature Biotechnology 2022",
        verified_gcs_eval_summary_uri="gs://path-report-extract-arc-stack/outputs/eval/full/baseline_paper_scvi/eval_summary.json",
    ),
    "cpa_scgen": ModelSpec(
        model_id="cpa_scgen",
        display_name="CPA / scGen (Counterfactual Autoencoder)",
        short_label="CPA / scGen",
        family="deep_generative",
        params_m=15.79,
        weights_source="Adversarial basal autoencoder + latent vector shift trained per split on context + query_ctrl",
        training_regime="split_trained_counterfactual_ae",
        citation="Lotfollahi et al., Nature Methods 2019 (scGen) & Molecular Systems Biology 2023 (CPA)",
        verified_gcs_eval_summary_uri="gs://path-report-extract-arc-stack/outputs/eval/full/baseline_paper_cpa_scgen/eval_summary.json",
    ),
    "stack": ModelSpec(
        model_id="stack",
        display_name="Stack (Published Weights, Stack-Large-Aligned 218M)",
        short_label="Stack (Published, 218M)",
        family="foundation_model",
        params_m=217.81,
        weights_source="HuggingFace: arcinstitute/Stack-Large-Aligned (official published weights)",
        training_regime="published_weights_zero_shot_icl",
        citation="Dong et al., Stack: In-context learning of single-cell biology, bioRxiv 2026",
        verified_gcs_eval_summary_uri="gs://path-report-extract-arc-stack/outputs/eval/reference/official_ref_stack_large_aligned/eval_summary.json",
    ),
    "stack_retrained": ModelSpec(
        model_id="stack_retrained",
        display_name="Stack (Retrained/Aligned on Split-Disjoint Corpus, 959M)",
        short_label="Stack (Retrained, 959M)",
        family="foundation_model",
        params_m=959.0,
        weights_source="Split-disjoint Stage-1 + Stage-2 aligned Stack tabular transformer",
        training_regime="retrained_split_disjoint_zero_shot_icl",
        citation="Dong et al., bioRxiv 2026 (scaled split-disjoint reproduction)",
        verified_gcs_eval_summary_uri="gs://path-report-extract-arc-stack/outputs/eval/full/reproduced_lp_p2_ng959m_lean_specialist_soup_v2/eval_summary.json",
    ),
    "state": ModelSpec(
        model_id="state",
        display_name="STATE (Published SE-600M + Context ST)",
        short_label="STATE (SE-600M + ST)",
        family="foundation_model",
        params_m=600.0,
        weights_source="HuggingFace: arcinstitute/SE-600M (published) + arc-state ST trained on context.h5ad",
        training_regime="published_fm_embeddings_plus_context_st",
        citation="Adduri et al., Predicting cellular responses to perturbation across diverse contexts with STATE, 2025",
        verified_gcs_eval_summary_uri="gs://path-report-extract-arc-stack/outputs/eval/full/baseline_paper_state_se600m/eval_summary.json",
    ),
    "geneformer": ModelSpec(
        model_id="geneformer",
        display_name="Geneformer V2 (Published Genecorpus-104M, 316M)",
        short_label="Geneformer V2 (316M)",
        family="foundation_model",
        params_m=316.35,
        weights_source="HuggingFace: ctheodoris/Geneformer (Geneformer-V2-316M/model.safetensors)",
        training_regime="published_fm_embeddings_plus_context_transfer",
        citation="Theodoris et al., Nature 2023; Chen et al., Geneformer V2 (Genecorpus-104M), 2024",
        verified_gcs_eval_summary_uri="gs://path-report-extract-arc-stack/outputs/eval/full/baseline_paper_geneformer_v2/eval_summary.json",
    ),
    "scgpt": ModelSpec(
        model_id="scgpt",
        display_name="scGPT (Published Whole-Human, 51M)",
        short_label="scGPT (51M)",
        family="foundation_model",
        params_m=51.86,
        weights_source="HuggingFace: perturblab/scgpt-human (best_model.pt, bowang-lab/scGPT)",
        training_regime="published_fm_weights_plus_context_mvc_finetune",
        citation="Cui et al., scGPT: toward building a foundation model for single-cell multi-omics, Nature Methods 2024",
        verified_gcs_eval_summary_uri="gs://path-report-extract-arc-stack/outputs/eval/full/baseline_paper_scgpt/eval_summary.json",
    ),
    "transcriptformer": ModelSpec(
        model_id="transcriptformer",
        display_name="TranscriptFormer (Published TF-Sapiens, 429M)",
        short_label="TranscriptFormer (429M)",
        family="foundation_model",
        params_m=429.87,
        weights_source="CZI S3 / CLI: czi-ai/transcriptformer (tf-sapiens, 57M human cells)",
        training_regime="published_fm_embeddings_plus_context_transfer",
        citation="Pearce et al., TranscriptFormer: Generative Cross-Species Single-Cell Foundation Model, CZI 2025",
        verified_gcs_eval_summary_uri="gs://path-report-extract-arc-stack/outputs/eval/full/baseline_paper_transcriptformer/eval_summary.json",
    ),
    "uce": ModelSpec(
        model_id="uce",
        display_name="UCE (Published 33-Layer, 650M)",
        short_label="UCE (650M)",
        family="foundation_model",
        params_m=674.75,
        weights_source="HuggingFace: minwoosun/uce-650m & minwoosun/uce-misc (snap-stanford/UCE)",
        training_regime="published_fm_embeddings_plus_context_transfer",
        citation="Rosen, Roohani et al., Universal Cell Embeddings, Nature 2025/2026",
        verified_gcs_eval_summary_uri="gs://path-report-extract-arc-stack/outputs/eval/full/baseline_paper_uce/eval_summary.json",
    ),
}

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    **{k: v.display_name for k, v in MODEL_REGISTRY.items()},
    # Stepwise Subspace ablation ladder (for Fig. 2B)
    "ablate_step0_perturb_mean": "1. Linear Shift (PerturbMean)",
    "ablate_step1_ctx_weighted": "2. + Context Similarity Weighting",
    "ablate_step2_splithalf_wiener": "3. + Split-Half Wiener (64d SVD + t⁴)",
    "ablate_step3_basal_vq_kd": "4. + Basal Gate g(μ_B), V_B & Target KD",
    "ablate_step4_subspace_full": "5. + Closed-Form Realization (Subspace)",
}

# Backwards-compatible alias
EXTERNAL_SCFM_REFERENCES_4SUITE: Dict[str, Dict[str, Any]] = {
    v.short_label: {"params_m": v.params_m, "category": v.family}
    for k, v in MODEL_REGISTRY.items()
    if v.family in ("foundation_model", "deep_generative")
}
