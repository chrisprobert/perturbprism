"""Standalone unit and end-to-end synthetic tests for `benchmarks/`."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.baselines import (  # noqa: E402
    SUBSPACE_ABLATION_CONFIGS,
    run_model_on_public_bundle,
    save_prediction_npz,
)
from benchmarks.config import (  # noqa: E402
    ALL_CANONICAL_MODEL_IDS,
    BUNDLED_GENE_LIST_PATH,
    BenchmarkSplitSpec,
    DL_AND_SCFM_MODEL_IDS,
    MODEL_REGISTRY,
    N_STACK_GENES,
    PRIMARY_MODEL_IDS,
    SUITE_CANONICAL,
    SUITE_MAXPERTURB,
    SUITE_SPECS,
)
from benchmarks.dl_baselines import save_cell_level_prediction_npz  # noqa: E402
from benchmarks.evaluate import (  # noqa: E402
    bootstrap_single_model_error_bars,
    load_cached_gt_bundle,
    score_prediction_npz_on_cached_gt,
)
from benchmarks.metrics import compute_calibrated_perturbation_metrics  # noqa: E402
from benchmarks.plotting import generate_all_figures_from_checkpoints  # noqa: E402
from benchmarks.preprocess import (  # noqa: E402
    align_adata_to_target_genes_csr,
    load_target_genes,
    normalize_log1p_10k,
    recover_raw_umi_counts_if_needed,
)
from benchmarks.splits import (  # noqa: E402
    assert_zero_split_leakage,
    prepare_benchmark_split_from_h5ads,
)


def test_standalone_no_parent_repo_imports() -> None:
    """Verify `perturbprism.py` and `benchmarks/` never import parent repo modules."""
    forbidden = {"campaigns", "evaluation", "training", "upstream", "data_pipeline"}
    py_files = [REPO_ROOT / "perturbprism.py"] + [
        p
        for p in (REPO_ROOT / "benchmarks").rglob("*.py")
        if p.name != "verify_on_cloud_batch.py"
    ]
    assert len(py_files) >= 12
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"Forbidden import '{alias.name}' in {pf}"
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"Forbidden from-import '{node.module}' in {pf}"


def test_bundled_15012_gene_vocabulary_and_registry() -> None:
    assert BUNDLED_GENE_LIST_PATH.exists(), f"Missing bundled gene list at {BUNDLED_GENE_LIST_PATH}"
    genes = load_target_genes(BUNDLED_GENE_LIST_PATH)
    assert len(genes) == N_STACK_GENES == 15012
    assert len(set(genes)) == 15012
    assert "perturbprism" in MODEL_REGISTRY
    required = {
        "zero_ctrl",
        "perturb_mean",
        "nearest_celltype",
        "pca_ridge",
        "linear_ridge_transfer",
        "subspace",
        "scvi",
        "cpa_scgen",
        "stack",
        "stack_retrained",
        "state",
        "uce",
        "scgpt",
        "transcriptformer",
        "geneformer",
    }
    assert required.issubset(set(ALL_CANONICAL_MODEL_IDS))
    assert set(DL_AND_SCFM_MODEL_IDS).issubset(set(MODEL_REGISTRY.keys()))


def test_raw_count_recovery_and_csr_alignment() -> None:
    rng = np.random.default_rng(7)
    raw_counts = sparse.csr_matrix(rng.poisson(1.5, size=(12, 20)).astype(np.float32))
    lib = np.asarray(raw_counts.sum(axis=1)).ravel()
    lib = np.where(lib > 0, lib, 1.0)
    log_mat = raw_counts.copy().astype(np.float64)
    for i in range(log_mat.shape[0]):
        s, e = log_mat.indptr[i], log_mat.indptr[i + 1]
        log_mat.data[s:e] = np.log1p(1e4 * log_mat.data[s:e] / lib[i])

    rec_log = recover_raw_umi_counts_if_needed(log_mat.tocsr(), "log1p_min_quantum")
    for i in range(raw_counts.shape[0]):
        orig_row = raw_counts.getrow(i).toarray().ravel()
        rec_row = rec_log.getrow(i).toarray().ravel()
        if orig_row.sum() > 0 and np.min(orig_row[orig_row > 0]) == 1.0:
            np.testing.assert_allclose(rec_row, orig_row, atol=1e-4)

    lin_mat = sparse.diags(1e4 / lib) @ raw_counts
    rec_lin = recover_raw_umi_counts_if_needed(lin_mat.tocsr(), "linear_min_quantum")
    for i in range(raw_counts.shape[0]):
        orig_row = raw_counts.getrow(i).toarray().ravel()
        rec_row = rec_lin.getrow(i).toarray().ravel()
        if orig_row.sum() > 0 and np.min(orig_row[orig_row > 0]) == 1.0:
            np.testing.assert_allclose(rec_row, orig_row, atol=1e-4)

    adata = ad.AnnData(
        X=raw_counts[:, :6].copy(),
        var=pd.DataFrame({"symbol": ["G0", "G1", "G1", "G3", "UNMAPPED", "G5"]}),
    )
    target = ["G0", "G1", "G2_MISSING", "G3", "G5"]
    aligned = align_adata_to_target_genes_csr(adata, target, "symbol", None)
    assert aligned.shape == (12, 5)
    dense = aligned.toarray()
    np.testing.assert_allclose(dense[:, 1], raw_counts[:, 1].toarray().ravel())
    np.testing.assert_allclose(dense[:, 2], 0.0)

    normed = normalize_log1p_10k(aligned)
    assert normed.shape == (12, 5)
    assert np.all(normed >= 0.0)


def test_leakage_guard_catches_context_and_perturbation_leakage() -> None:
    audit = assert_zero_split_leakage(
        ctx_ct_arr=np.array(["T_CD4", "T_CD8"]),
        test_ct_arr=np.array(["NK", "B_cell"]),
        test_pert_arr=np.array(["DMSO", "DMSO"]),
        gt_ct_arr=np.array(["NK", "B_cell"]),
        ctrl_val="DMSO",
    )
    assert audit["zero_context_holdout_overlap"] is True

    with pytest.raises(AssertionError, match="SPLIT LEAKAGE"):
        assert_zero_split_leakage(
            ctx_ct_arr=np.array(["T_CD4", "NK"]),
            test_ct_arr=np.array(["NK"]),
            test_pert_arr=np.array(["DMSO"]),
            gt_ct_arr=np.array(["NK"]),
            ctrl_val="DMSO",
        )

    with pytest.raises(AssertionError, match="SPLIT LEAKAGE"):
        assert_zero_split_leakage(
            ctx_ct_arr=np.array(["T_CD4"]),
            test_ct_arr=np.array(["NK", "NK"]),
            test_pert_arr=np.array(["DMSO", "DrugA"]),
            gt_ct_arr=np.array(["NK"]),
            ctrl_val="DMSO",
        )


def test_calibrated_perturbation_metrics_bounds() -> None:
    rng = np.random.default_rng(11)
    n_perts, n_genes = 6, 120
    mu0 = rng.uniform(0.2, 2.0, size=n_genes)
    shifts = rng.normal(0.0, 0.8, size=(n_perts, n_genes))
    y_true = np.clip(mu0[None, :] + shifts, 0.0, None)
    t_vr = rng.normal(0.0, 3.0, size=(n_perts, n_genes))

    # Exact prediction achieves perfect 1.0 on every calibrated score
    perfect = compute_calibrated_perturbation_metrics(y_true, y_true, mu0, t_vr)
    assert perfect["summary"]["wmse"] == pytest.approx(0.0, abs=1e-12)
    assert perfect["summary"]["wmse_skill"] == pytest.approx(1.0, abs=1e-12)
    assert perfect["summary"]["deg_weighted_r2"] == pytest.approx(1.0, abs=1e-12)
    assert perfect["summary"]["r_delta_pert_degs"] == pytest.approx(1.0, abs=1e-12)
    assert perfect["summary"]["nir"] == pytest.approx(1.0, abs=1e-12)
    assert perfect["summary"]["mean_calibrated_score"] == pytest.approx(1.0, abs=1e-12)

    # Constant mean perturbed state (mu_all) has WMSE Skill == 0.0 and NIR == 0.5
    mu_all = np.broadcast_to(np.mean(y_true, axis=0, keepdims=True), y_true.shape)
    null_res = compute_calibrated_perturbation_metrics(y_true, mu_all, mu0, t_vr)
    assert null_res["summary"]["wmse_skill"] == pytest.approx(0.0, abs=1e-12)
    assert null_res["summary"]["nir"] == pytest.approx(0.5, abs=1e-12)


def test_end_to_end_synthetic_h5ad_fit_eval_checkpoint_and_figures(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    n_genes = 80
    genes = [f"GENE_{i:04d}" for i in range(n_genes)]

    lineages = ["Ctx_A", "Ctx_B", "Query_C", "Query_D"]
    perts = ["CTRL", "PERT_1", "PERT_2", "PERT_3", "PERT_4"]
    rows_x, obs_lineage, obs_pert = [], [], []

    basal_by_lin = {lin: rng.uniform(0.2, 2.5, size=n_genes) for lin in lineages}
    true_shift_by_pert = {
        p: (np.zeros(n_genes) if p == "CTRL" else rng.normal(0.0, 0.8, size=n_genes)) for p in perts
    }

    for lin in lineages:
        for p in perts:
            n_cells = 30
            rate = np.clip(basal_by_lin[lin] + true_shift_by_pert[p], 0.05, None)
            counts = rng.poisson(rate[None, :] * 3.0, size=(n_cells, n_genes)).astype(np.float32)
            rows_x.append(counts)
            obs_lineage.extend([lin] * n_cells)
            obs_pert.extend([p] * n_cells)

    adata = ad.AnnData(
        X=sparse.csr_matrix(np.vstack(rows_x)),
        obs=pd.DataFrame({"cell_type": obs_lineage, "perturbation": obs_pert}),
        var=pd.DataFrame(index=genes),
    )
    h5_path = tmp_path / "toy.h5ad"
    adata.write_h5ad(h5_path)

    spec = BenchmarkSplitSpec(
        suite="toy_suite",
        name="toy_bench",
        short_label="ToyBench",
        dataset_key="openproblems_pbmc",
        modality="drug",
        perturbation_col="perturbation",
        control_value="CTRL",
        context_col="cell_type",
        context_values=("Ctx_A", "Ctx_B"),
        holdout_values=("Query_C", "Query_D"),
        min_ctx_pert_cells=10,
        min_hold_pert_cells=10,
    )
    splits_suite_dir = tmp_path / "splits" / "toy_suite"
    man = prepare_benchmark_split_from_h5ads(
        spec=spec,
        shard_paths=[h5_path],
        target_genes=genes,
        out_suite_dir=splits_suite_dir,
        export_h5ad_splits=True,
    )
    assert man["n_perturbations"] == 4
    assert man["n_evaluated_splits"] == 8
    assert man["leakage_audit"]["zero_context_holdout_overlap"] is True

    pub_npz = Path(man["public_npz"])
    gt_npz = Path(man["private_gt_npz"])
    with np.load(str(pub_npz), allow_pickle=True) as z:
        pub_dict = {k: z[k] for k in z.files}

    cached_gt = load_cached_gt_bundle(gt_npz)

    cell_dl_npz = tmp_path / "preds" / "mock_dl" / "toy_bench.npz"
    save_cell_level_prediction_npz(
        out_path=cell_dl_npz,
        target_genes=genes,
        non_ctrl_perts=cached_gt["non_ctrl_perts"],
        pred_log_by_pert={
            p: np.clip(cached_gt["test_ctrl_norm"] + true_shift_by_pert[p][None, :] * 0.5, 0.0, 14.0)
            for p in cached_gt["non_ctrl_perts"]
        },
        pred_syn_ctrl_log=cached_gt["test_ctrl_norm"],
    )
    dl_score = score_prediction_npz_on_cached_gt("uce", cell_dl_npz, cached_gt)
    assert dl_score["summary"]["d_hvg"] > 0.30

    scores = {}
    for m_id in ["perturbprism"] + list(PRIMARY_MODEL_IDS) + list(SUBSPACE_ABLATION_CONFIGS.keys()):
        pred = run_model_on_public_bundle(m_id, pub_dict)
        p_npz = tmp_path / "preds" / m_id / "toy_bench.npz"
        save_prediction_npz(pred, p_npz)
        res = score_prediction_npz_on_cached_gt(m_id, p_npz, cached_gt)
        scores[m_id] = res
        assert np.isfinite(res["summary"]["d_hvg"])
        assert 0.0 <= res["summary"]["pds"] <= 1.0

    assert scores["perturbprism"]["summary"]["d_hvg"] > scores["zero_ctrl"]["summary"]["d_hvg"] + 0.35
    assert scores["pca_ridge"]["summary"]["d_hvg"] > scores["zero_ctrl"]["summary"]["d_hvg"] + 0.35

    boot = bootstrap_single_model_error_bars(
        {"toy_bench": scores["perturbprism"]},
        ["toy_bench"],
        n_bootstrap=500,
    )
    bm_hvg = boot["benchmark_macro"]["d_hvg"]
    assert bm_hvg["ci95_low"] <= bm_hvg["mean"] <= bm_hvg["ci95_high"]

    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    def _mock_suite_doc(suite_name: str) -> dict:
        b_specs = SUITE_SPECS[suite_name]
        models_out = {}
        for m_id in list(PRIMARY_MODEL_IDS):
            per_b = {
                sp.name: {
                    mk: {
                        "mean": max(0.05, min(0.95, float(scores[m_id]["summary"][mk]))),
                        "sem": 0.02,
                        "ci95_low": max(0.01, float(scores[m_id]["summary"][mk]) - 0.04),
                        "ci95_high": min(0.99, float(scores[m_id]["summary"][mk]) + 0.04),
                        "n_perturbations": 8,
                        "n_splits": 24,
                    }
                    for mk in ("d_hvg", "d_deg50", "pds", "dir_match", "de_overlap_at_50", "unscaled_r2_deg50")
                }
                for sp in b_specs
            }
            macro = {
                mk: {
                    "mean": max(0.05, min(0.95, float(scores[m_id]["summary"][mk]))),
                    "sem": 0.015,
                    "ci95_low": max(0.01, float(scores[m_id]["summary"][mk]) - 0.03),
                    "ci95_high": min(0.99, float(scores[m_id]["summary"][mk]) + 0.03),
                    "n_perturbations": 34,
                }
                for mk in ("d_hvg", "d_deg50", "pds", "dir_match", "de_overlap_at_50", "unscaled_r2_deg50")
            }
            models_out[m_id] = {
                "display_name": m_id,
                "benchmark_macro": macro,
                "perturbation_macro": macro,
                "per_benchmark": per_b,
                "paired_comparisons": {
                    "vs_pca_ridge": {
                        mk: {
                            "delta_bench_macro": 0.05,
                            "ci95_bench_macro": [0.02, 0.08],
                            "delta_pert_macro": 0.05,
                            "ci95_pert_macro": [0.02, 0.08],
                            "wins": 25,
                            "losses": 9,
                            "ties": 0,
                            "wilcoxon_p": 1e-4,
                        }
                        for mk in ("d_hvg", "d_deg50", "pds", "dir_match")
                    },
                    "vs_perturb_mean": {
                        mk: {
                            "delta_bench_macro": 0.09,
                            "ci95_bench_macro": [0.05, 0.13],
                            "delta_pert_macro": 0.09,
                            "ci95_pert_macro": [0.05, 0.13],
                            "wins": 28,
                            "losses": 6,
                            "ties": 0,
                            "wilcoxon_p": 1e-5,
                        }
                        for mk in ("d_hvg", "d_deg50", "pds", "dir_match")
                    },
                },
            }
        return {"suite": suite_name, "models": models_out}

    (results_dir / "canonical_4suite_summary.json").write_text(json.dumps(_mock_suite_doc(SUITE_CANONICAL)))
    (results_dir / "maxperturb_7suite_summary.json").write_text(json.dumps(_mock_suite_doc(SUITE_MAXPERTURB)))

    ab_doc = {"suite": SUITE_CANONICAL, "models": {}}
    for ab_id in SUBSPACE_ABLATION_CONFIGS:
        ab_doc["models"][ab_id] = _mock_suite_doc(SUITE_CANONICAL)["models"]["subspace"]
    (results_dir / "ablation_4suite_summary.json").write_text(json.dumps(ab_doc))

    figs_dir = tmp_path / "figures"
    written = generate_all_figures_from_checkpoints(results_dir=results_dir, figures_dir=figs_dir, formats=("png",), dpi=150)
    assert len(written) == 4
    for p in written:
        assert p.exists() and p.stat().st_size > 10_000
