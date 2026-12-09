"""Zero-shot counterfactual split builder, air-gapped GT bundler, and blind subspace featurizer."""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from .config import (
    BUNDLED_GENE_LIST_PATH,
    BenchmarkSplitSpec,
    DEFAULT_DATA_DIR,
    PREBUILT_SPLITS_GCS_PREFIX,
    PREBUILT_SUITE_DIR_MAP,
    PUBLIC_DATASETS,
    SUITE_CANONICAL,
    SUITE_SPECS,
    VOCAB_FILENAME,
)
from .download import _download_gcs, sha256_file
from .metrics import compute_differential_expression, safe_pearsonr
from .preprocess import (
    align_adata_to_target_genes_csr,
    detect_best_gene_col,
    load_target_genes,
    normalize_log1p_10k,
)

LOGGER = logging.getLogger("benchmarks.splits")


def _parse_perturb_from_filename(path: Path) -> str:
    """Extract condition label from Perturb-Sapiens filenames (`ADSF.h5ad` or `drug__Belinostat_part0000.h5ad`)."""
    stem = path.stem
    if "__" in stem:
        stem = stem.split("__", 1)[1]
    stem = re.sub(r"_part\d+$", "", stem)
    if stem.lower() == "dimethyl_sulfoxide":
        return "Dimethyl Sulfoxide"
    return stem


def compute_split_half_context_deltas(
    ctx_norm: np.ndarray,
    ctx_pert_arr: np.ndarray,
    ctx_ct_arr: np.ndarray,
    ctrl_val: str,
    ctx_cell_types: Sequence[str],
    non_ctrl_perts: Sequence[str],
    random_seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Compute disjoint 50/50 split-half empirical shifts on prompt context cells (`seed = 42`)."""
    rng = np.random.default_rng(random_seed)
    n_perts = len(non_ctrl_perts)
    n_ct = len(ctx_cell_types)
    n_genes = int(ctx_norm.shape[1])

    delta_half1 = np.zeros((n_perts, n_ct, n_genes), dtype=np.float32)
    delta_half2 = np.zeros((n_perts, n_ct, n_genes), dtype=np.float32)
    split_half_r = np.zeros((n_perts, n_ct), dtype=np.float32)

    mu_c1 = np.zeros((n_ct, n_genes), dtype=np.float64)
    mu_c2 = np.zeros((n_ct, n_genes), dtype=np.float64)
    for c_idx, ct_name in enumerate(ctx_cell_types):
        c_rows = np.where((ctx_ct_arr == ct_name) & (ctx_pert_arr == ctrl_val))[0]
        if c_rows.size >= 2:
            perm = rng.permutation(c_rows)
            h1, h2 = perm[: perm.size // 2], perm[perm.size // 2 :]
            mu_c1[c_idx] = np.mean(ctx_norm[h1], axis=0, dtype=np.float64)
            mu_c2[c_idx] = np.mean(ctx_norm[h2], axis=0, dtype=np.float64)
        elif c_rows.size == 1:
            mu_c1[c_idx] = ctx_norm[c_rows[0]].astype(np.float64)
            mu_c2[c_idx] = mu_c1[c_idx].copy()

    for p_idx, pname in enumerate(non_ctrl_perts):
        for c_idx, ct_name in enumerate(ctx_cell_types):
            p_rows = np.where((ctx_ct_arr == ct_name) & (ctx_pert_arr == pname))[0]
            if p_rows.size >= 2:
                perm = rng.permutation(p_rows)
                p1, p2 = perm[: perm.size // 2], perm[perm.size // 2 :]
                d1 = np.mean(ctx_norm[p1], axis=0, dtype=np.float64) - mu_c1[c_idx]
                d2 = np.mean(ctx_norm[p2], axis=0, dtype=np.float64) - mu_c2[c_idx]
                delta_half1[p_idx, c_idx] = d1.astype(np.float32)
                delta_half2[p_idx, c_idx] = d2.astype(np.float32)
                rv = safe_pearsonr(d1, d2)
                split_half_r[p_idx, c_idx] = float(rv) if np.isfinite(rv) else 0.0
            elif p_rows.size == 1:
                d_single = (ctx_norm[p_rows[0]].astype(np.float64) - mu_c1[c_idx]).astype(np.float32)
                delta_half1[p_idx, c_idx] = d_single
                delta_half2[p_idx, c_idx] = d_single

    # Pooled context split-halves (used by single-context LinearRidgeTransfer)
    rng_pool = np.random.default_rng(random_seed)
    ctrl_all = np.where(ctx_pert_arr == ctrl_val)[0]
    if ctrl_all.size >= 2:
        perm_ca = rng_pool.permutation(ctrl_all)
        mu_ca1 = np.mean(ctx_norm[perm_ca[: perm_ca.size // 2]], axis=0, dtype=np.float64)
        mu_ca2 = np.mean(ctx_norm[perm_ca[perm_ca.size // 2 :]], axis=0, dtype=np.float64)
    elif ctrl_all.size == 1:
        mu_ca1 = ctx_norm[ctrl_all[0]].astype(np.float64)
        mu_ca2 = mu_ca1.copy()
    else:
        mu_ca1 = np.zeros(n_genes, dtype=np.float64)
        mu_ca2 = np.zeros(n_genes, dtype=np.float64)

    delta_pooled_h1 = np.zeros((n_perts, n_genes), dtype=np.float32)
    delta_pooled_h2 = np.zeros((n_perts, n_genes), dtype=np.float32)
    for p_idx, pname in enumerate(non_ctrl_perts):
        p_all = np.where(ctx_pert_arr == pname)[0]
        if p_all.size >= 4:
            perm_pa = rng_pool.permutation(p_all)
            delta_pooled_h1[p_idx] = (
                np.mean(ctx_norm[perm_pa[: perm_pa.size // 2]], axis=0, dtype=np.float64) - mu_ca1
            ).astype(np.float32)
            delta_pooled_h2[p_idx] = (
                np.mean(ctx_norm[perm_pa[perm_pa.size // 2 :]], axis=0, dtype=np.float64) - mu_ca2
            ).astype(np.float32)

    return {
        "delta_half1": delta_half1,
        "delta_half2": delta_half2,
        "delta_pooled_half1": delta_pooled_h1,
        "delta_pooled_half2": delta_pooled_h2,
        "split_half_pearson_by_pert_ct": split_half_r,
    }


def build_blind_public_bundle(
    *,
    benchmark_name: str,
    suite_name: str,
    modality: str,
    target_genes: Sequence[str],
    ctx_norm: np.ndarray,
    ctx_pert_arr: np.ndarray,
    ctx_ct_arr: np.ndarray,
    test_norm: np.ndarray,
    test_ct_arr: np.ndarray,
    ctrl_val: str,
    valid_query_strata: Sequence[str],
) -> Dict[str, Any]:
    """Build air-gapped blind `public.npz` bundle strictly from `(ctx_norm, test_norm)`.

    Contains sufficient summary statistics, SVD bases (`V_joint_128`, `V_query_64_q`),
    50/50 split-half empirical shifts, and lossless CSR query control cells (`test_ctrl_csr_*`),
    with **zero** access to held-out perturbed target cells.
    """
    n_genes = len(target_genes)
    ctx_cell_types = sorted(np.unique(ctx_ct_arr).tolist())
    non_ctrl_perts = sorted([p for p in np.unique(ctx_pert_arr).tolist() if p != ctrl_val])
    query_strata = [str(q) for q in valid_query_strata]

    n_ct = len(ctx_cell_types)
    n_perts = len(non_ctrl_perts)
    n_q = len(query_strata)

    ctx_ctrl_pooled = ctx_norm[ctx_pert_arr == ctrl_val]
    mu_ctx_ctrl_pooled = np.mean(ctx_ctrl_pooled, axis=0, dtype=np.float64).astype(np.float32)
    n_ctx_ctrl_total = int(ctx_ctrl_pooled.shape[0])

    delta_ctx_pooled = np.zeros((n_perts, n_genes), dtype=np.float32)
    n_ctx_pert_total = np.zeros(n_perts, dtype=np.int32)
    for p_idx, pname in enumerate(non_ctrl_perts):
        p_mat = ctx_norm[ctx_pert_arr == pname]
        n_ctx_pert_total[p_idx] = int(p_mat.shape[0])
        delta_ctx_pooled[p_idx] = (np.mean(p_mat, axis=0, dtype=np.float64) - mu_ctx_ctrl_pooled).astype(np.float32)

    n_ctx_ctrl_by_ct = np.zeros(n_ct, dtype=np.int32)
    mu_ctx_ctrl_by_ct = np.zeros((n_ct, n_genes), dtype=np.float32)
    std_ctx_ctrl_by_ct = np.zeros((n_ct, n_genes), dtype=np.float32)
    frac_nz_ctx_ctrl_by_ct = np.zeros((n_ct, n_genes), dtype=np.float32)
    for c_idx, ct_name in enumerate(ctx_cell_types):
        c_ctrl = ctx_norm[(ctx_ct_arr == ct_name) & (ctx_pert_arr == ctrl_val)]
        n_ctx_ctrl_by_ct[c_idx] = int(c_ctrl.shape[0])
        if c_ctrl.shape[0] > 0:
            mu_ctx_ctrl_by_ct[c_idx] = np.mean(c_ctrl, axis=0, dtype=np.float64).astype(np.float32)
            if c_ctrl.shape[0] >= 2:
                std_ctx_ctrl_by_ct[c_idx] = np.std(c_ctrl, axis=0, ddof=1, dtype=np.float64).astype(np.float32)
            frac_nz_ctx_ctrl_by_ct[c_idx] = np.mean(c_ctrl > 0.0, axis=0).astype(np.float32)

    n_ctx_pert_by_ct = np.zeros((n_perts, n_ct), dtype=np.int32)
    delta_ctx_by_ct = np.zeros((n_perts, n_ct, n_genes), dtype=np.float32)
    se_ctx_by_ct = np.ones((n_perts, n_ct, n_genes), dtype=np.float32)
    t_ctx_by_ct = np.zeros((n_perts, n_ct, n_genes), dtype=np.float32)

    for p_idx, pname in enumerate(non_ctrl_perts):
        for c_idx, ct_name in enumerate(ctx_cell_types):
            p_sub = ctx_norm[(ctx_ct_arr == ct_name) & (ctx_pert_arr == pname)]
            c_sub = ctx_norm[(ctx_ct_arr == ct_name) & (ctx_pert_arr == ctrl_val)]
            n_p = int(p_sub.shape[0])
            n_c = int(c_sub.shape[0])
            n_ctx_pert_by_ct[p_idx, c_idx] = n_p
            if n_p >= 1 and n_c >= 1:
                de = compute_differential_expression(p_sub, c_sub, fdr_alpha=0.05)
                delta_ctx_by_ct[p_idx, c_idx] = de["delta"].astype(np.float32)
                t_ctx_by_ct[p_idx, c_idx] = de["t_stat"].astype(np.float32)
                if n_p >= 2 and n_c >= 2:
                    v1 = np.var(p_sub, axis=0, ddof=1, dtype=np.float64)
                    v2 = np.var(c_sub, axis=0, ddof=1, dtype=np.float64)
                    se = np.sqrt(np.maximum((v1 / n_p) + (v2 / n_c), 1e-12))
                else:
                    se = np.full(n_genes, 0.25, dtype=np.float64)
                se_ctx_by_ct[p_idx, c_idx] = se.astype(np.float32)

    n_query_ctrl = np.zeros(n_q, dtype=np.int32)
    mu_query_ctrl = np.zeros((n_q, n_genes), dtype=np.float32)
    var_query_ctrl = np.zeros((n_q, n_genes), dtype=np.float32)
    frac_nz_query_ctrl = np.zeros((n_q, n_genes), dtype=np.float32)

    for q_idx, q_name in enumerate(query_strata):
        q_mat = test_norm[test_ct_arr == q_name]
        n_query_ctrl[q_idx] = int(q_mat.shape[0])
        mu_query_ctrl[q_idx] = np.mean(q_mat, axis=0, dtype=np.float64).astype(np.float32)
        if q_mat.shape[0] >= 2:
            var_query_ctrl[q_idx] = np.var(q_mat, axis=0, ddof=1, dtype=np.float64).astype(np.float32)
        frac_nz_query_ctrl[q_idx] = np.mean(q_mat > 0.0, axis=0).astype(np.float32)

    # Joint blind SVD basis V_joint_128 over combined (context + query_ctrl) cells
    tot_blind = int(ctx_norm.shape[0] + test_norm.shape[0])
    if tot_blind > 16384:
        rng_svd = np.random.default_rng(42)
        n_ctx_sub = min(int(ctx_norm.shape[0]), max(4096, 16384 - int(test_norm.shape[0])))
        c_sub_idx = np.sort(rng_svd.choice(ctx_norm.shape[0], size=n_ctx_sub, replace=False))
        n_tst_sub = min(int(test_norm.shape[0]), 8192)
        t_sub_idx = (
            np.sort(rng_svd.choice(test_norm.shape[0], size=n_tst_sub, replace=False))
            if test_norm.shape[0] > n_tst_sub
            else np.arange(test_norm.shape[0])
        )
        combined_blind = np.vstack([ctx_norm[c_sub_idx], test_norm[t_sub_idx]])
    else:
        combined_blind = np.vstack([ctx_norm, test_norm])

    blind_combined_var = np.var(combined_blind, axis=0, dtype=np.float64)
    blind_top2000_hvg_idx = np.argsort(-blind_combined_var)[: min(2000, n_genes)].astype(np.int32)
    global_mean_joint = np.mean(combined_blind, axis=0, dtype=np.float64).astype(np.float32)
    centered_joint = combined_blind - global_mean_joint[None, :]
    k_joint = max(1, min(128, centered_joint.shape[0] - 2, n_genes - 1))
    svd_joint = TruncatedSVD(n_components=k_joint, random_state=42)
    svd_joint.fit(centered_joint)
    v_joint_128 = np.asarray(svd_joint.components_.T, dtype=np.float32)
    v_joint_128[blind_combined_var <= 1e-12, :] = 0.0
    del combined_blind, centered_joint

    # Per-stratum query control SVD basis V_query_64_q
    v_query_dedicated = np.zeros(n_q, dtype=bool)
    v_query_dict: Dict[str, np.ndarray] = {}
    for q_idx, q_name in enumerate(query_strata):
        q_cells = test_norm[test_ct_arr == q_name]
        nq_cells = int(q_cells.shape[0])
        kq = max(1, min(64, max(1, nq_cells - 2), n_genes - 1))
        if nq_cells >= 4 and kq >= 1:
            svd_q = TruncatedSVD(n_components=kq, random_state=42)
            svd_q.fit(q_cells - np.mean(q_cells, axis=0, keepdims=True))
            vq_f32 = np.asarray(svd_q.components_.T, dtype=np.float32)
            vq_f32[var_query_ctrl[q_idx] <= 1e-12, :] = 0.0
            v_query_dedicated[q_idx] = bool(nq_cells >= 16)
        else:
            vq_f32 = v_joint_128[:, : min(kq, v_joint_128.shape[1])].copy()
            v_query_dedicated[q_idx] = False
        v_query_dict[f"V_query_64_{q_idx}"] = vq_f32

    sh_info = compute_split_half_context_deltas(
        ctx_norm=ctx_norm,
        ctx_pert_arr=ctx_pert_arr,
        ctx_ct_arr=ctx_ct_arr,
        ctrl_val=ctrl_val,
        ctx_cell_types=ctx_cell_types,
        non_ctrl_perts=non_ctrl_perts,
        random_seed=42,
    )

    stratum_map = {q_name: qi for qi, q_name in enumerate(query_strata)}
    test_stratum_idx = np.array([stratum_map.get(str(s), -1) for s in test_ct_arr.tolist()], dtype=np.int32)
    csr_test = sparse.csr_matrix(test_norm)
    hi_p_dtype = np.float16 if n_perts > 32 else np.float32

    return {
        "suite_name": np.array([suite_name], dtype=object),
        "benchmark_name": np.array([benchmark_name], dtype=object),
        "modality": np.array([modality], dtype=object),
        "ctrl_val": np.array([ctrl_val], dtype=object),
        "target_genes": np.array(target_genes, dtype=object),
        "ctx_cell_types": np.array(ctx_cell_types, dtype=object),
        "non_ctrl_perts": np.array(non_ctrl_perts, dtype=object),
        "query_strata": np.array(query_strata, dtype=object),
        "n_ctx_ctrl_total": np.array([n_ctx_ctrl_total], dtype=np.int32),
        "n_ctx_pert_total": n_ctx_pert_total,
        "n_ctx_ctrl_by_ct": n_ctx_ctrl_by_ct,
        "mu_ctx_ctrl_by_ct": mu_ctx_ctrl_by_ct,
        "std_ctx_ctrl_by_ct": std_ctx_ctrl_by_ct,
        "frac_nz_ctx_ctrl_by_ct": frac_nz_ctx_ctrl_by_ct,
        "n_ctx_pert_by_ct": n_ctx_pert_by_ct,
        "delta_ctx_by_ct": delta_ctx_by_ct,
        "se_ctx_by_ct": se_ctx_by_ct.astype(hi_p_dtype),
        "t_ctx_by_ct": t_ctx_by_ct.astype(hi_p_dtype),
        "mu_ctx_ctrl_pooled": mu_ctx_ctrl_pooled,
        "delta_ctx_pooled": delta_ctx_pooled,
        "n_query_ctrl": n_query_ctrl,
        "mu_query_ctrl": mu_query_ctrl,
        "var_query_ctrl": var_query_ctrl,
        "frac_nz_query_ctrl": frac_nz_query_ctrl,
        "blind_top2000_hvg_idx": blind_top2000_hvg_idx,
        "global_mean_joint": global_mean_joint,
        "V_joint_128": v_joint_128,
        "V_query_has_dedicated_basis": v_query_dedicated,
        **v_query_dict,
        "delta_half1": sh_info["delta_half1"].astype(hi_p_dtype),
        "delta_half2": sh_info["delta_half2"].astype(hi_p_dtype),
        "delta_pooled_half1": sh_info["delta_pooled_half1"].astype(hi_p_dtype),
        "delta_pooled_half2": sh_info["delta_pooled_half2"].astype(hi_p_dtype),
        "split_half_pearson_by_pert_ct": sh_info["split_half_pearson_by_pert_ct"],
        "test_ctrl_csr_data": csr_test.data.astype(np.float32),
        "test_ctrl_csr_indices": csr_test.indices.astype(np.int32),
        "test_ctrl_csr_indptr": csr_test.indptr.astype(np.int32),
        "test_ctrl_csr_shape": np.array(csr_test.shape, dtype=np.int32),
        "test_ctrl_stratum_idx": test_stratum_idx,
    }


def build_private_gt_bundle(
    *,
    benchmark_name: str,
    suite_name: str,
    target_genes: Sequence[str],
    gt_norm: np.ndarray,
    gt_pert_arr: np.ndarray,
    gt_ct_arr: np.ndarray,
    test_norm: np.ndarray,
    test_ct_arr: np.ndarray,
    non_ctrl_perts: Sequence[str],
    ctrl_val: str,
    holdout_strata: Sequence[str],
) -> Dict[str, Any]:
    """Build air-gapped `private_gt/<bench>_gt.npz` containing held-out ground-truth single cells."""
    strata = [str(s) for s in holdout_strata]
    perts = [str(p) for p in non_ctrl_perts]

    split_perts: List[str] = []
    split_strata: List[str] = []
    for pname in perts:
        for st in strata:
            n_p = int(np.sum((gt_pert_arr == pname) & (gt_ct_arr == st)))
            n_c = int(np.sum((gt_pert_arr == ctrl_val) & (gt_ct_arr == st)))
            if n_p >= 2 and n_c >= 2:
                split_perts.append(pname)
                split_strata.append(st)

    # Pooled ground-truth shift per perturbation across held-out strata (for PDS)
    ctrl_all = gt_norm[gt_pert_arr == ctrl_val]
    mu_ctrl_all = np.mean(ctrl_all, axis=0, dtype=np.float64)
    pooled_names: List[str] = []
    pooled_deltas: List[np.ndarray] = []
    for pname in perts:
        p_cells = gt_norm[gt_pert_arr == pname]
        if p_cells.shape[0] >= 2:
            pooled_names.append(pname)
            pooled_deltas.append((np.mean(p_cells, axis=0, dtype=np.float64) - mu_ctrl_all).astype(np.float32))

    csr_gt = sparse.csr_matrix(gt_norm)
    csr_test = sparse.csr_matrix(test_norm)

    return {
        "suite_name": np.array([suite_name], dtype=object),
        "benchmark_name": np.array([benchmark_name], dtype=object),
        "target_genes": np.array(target_genes, dtype=object),
        "ctrl_val": np.array([ctrl_val], dtype=object),
        "non_ctrl_perts": np.array(perts, dtype=object),
        "valid_query_strata": np.array(strata, dtype=object),
        "split_perturbations": np.array(split_perts, dtype=object),
        "split_query_strata": np.array(split_strata, dtype=object),
        "pooled_pert_names": np.array(pooled_names, dtype=object),
        "delta_true_pooled": np.vstack(pooled_deltas) if pooled_deltas else np.zeros((0, len(target_genes)), dtype=np.float32),
        "gt_csr_data": csr_gt.data.astype(np.float32),
        "gt_csr_indices": csr_gt.indices.astype(np.int32),
        "gt_csr_indptr": csr_gt.indptr.astype(np.int32),
        "gt_csr_shape": np.array(csr_gt.shape, dtype=np.int32),
        "gt_pert_labels": np.asarray(gt_pert_arr, dtype=object),
        "gt_ctx_labels": np.asarray(gt_ct_arr, dtype=object),
        "test_ctrl_csr_data": csr_test.data.astype(np.float32),
        "test_ctrl_csr_indices": csr_test.indices.astype(np.int32),
        "test_ctrl_csr_indptr": csr_test.indptr.astype(np.int32),
        "test_ctrl_csr_shape": np.array(csr_test.shape, dtype=np.int32),
        "test_ctrl_ctx_labels": np.asarray(test_ct_arr, dtype=object),
    }


def assert_zero_split_leakage(
    ctx_ct_arr: np.ndarray,
    test_ct_arr: np.ndarray,
    test_pert_arr: np.ndarray,
    gt_ct_arr: np.ndarray,
    ctrl_val: str,
) -> Dict[str, Any]:
    """Verify 0% lineage overlap between prompt context and held-out query, and 100% control purity of query inputs."""
    ctx_strata = set(np.unique(ctx_ct_arr).tolist())
    query_strata = set(np.unique(test_ct_arr).tolist())
    gt_strata = set(np.unique(gt_ct_arr).tolist())
    overlap = ctx_strata & query_strata
    if overlap:
        raise AssertionError(f"SPLIT LEAKAGE: Context and query lineages overlap: {overlap}")
    if not np.all(test_pert_arr == ctrl_val):
        raise AssertionError("SPLIT LEAKAGE: Query input cells contain perturbed labels!")
    return {
        "context_lineages": sorted(ctx_strata),
        "query_lineages": sorted(query_strata),
        "gt_lineages": sorted(gt_strata),
        "context_query_lineage_overlap_count": 0,
        "query_input_control_purity": 1.0,
        "zero_context_holdout_overlap": True,
        "test_ctrl_pure_control": True,
    }


def prepare_benchmark_split_from_h5ads(
    spec: BenchmarkSplitSpec,
    shard_paths: Sequence[Path],
    target_genes: Sequence[str],
    out_suite_dir: Path,
    *,
    export_h5ad_splits: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Construct air-gapped `public_blind/<bench>.npz` and `private_gt/<bench>_gt.npz` from `.h5ad` files."""
    import anndata as ad
    import pandas as pd

    pub_out = out_suite_dir / "public_blind" / f"{spec.name}.npz"
    gt_out = out_suite_dir / "private_gt" / f"{spec.name}_gt.npz"
    man_out = out_suite_dir / "manifests" / f"{spec.name}_manifest.json"
    if pub_out.exists() and gt_out.exists() and man_out.exists() and not force:
        LOGGER.info("[checkpoint] Split %s/%s already prepared.", spec.suite, spec.name)
        return json.loads(man_out.read_text(encoding="utf-8"))

    ds_cfg = PUBLIC_DATASETS[spec.dataset_key]
    filtered_paths = list(shard_paths)
    if spec.perturb_from_filename_filter:
        filt = spec.perturb_from_filename_filter.lower()
        filtered_paths = [p for p in filtered_paths if filt in str(p).lower()]
    if not filtered_paths:
        raise FileNotFoundError(f"No .h5ad shards found for {spec.name} in {shard_paths}")

    rng = np.random.default_rng(spec.random_seed)

    # Pass 1: Scan `.obs` metadata in backed mode
    obs_frames: List[pd.DataFrame] = []
    for s_idx, lp in enumerate(filtered_paths):
        b_ad = ad.read_h5ad(str(lp), backed="r")
        df = b_ad.obs.copy()
        if getattr(b_ad, "file", None) is not None:
            b_ad.file.close()
        if spec.perturb_from_filename_filter:
            df[spec.perturbation_col] = _parse_perturb_from_filename(lp)
        df["__shard_idx__"] = s_idx
        df["__row_idx__"] = np.arange(len(df), dtype=np.int64)
        obs_frames.append(df)
    combined_obs = pd.concat(obs_frames, axis=0, ignore_index=True)

    pert_col = spec.perturbation_col
    ctrl_val = spec.control_value
    ctx_col = spec.context_col if spec.context_col in combined_obs.columns else "broad_cell_class"
    c_pert = combined_obs[pert_col].astype(str)
    c_ctx = combined_obs[ctx_col].astype(str)

    if spec.perturb_from_filename_filter:
        all_perts = sorted([p for p in c_pert.unique().tolist() if p != ctrl_val])
        ct_counts = c_ctx.value_counts()
        cand_cts = [str(ct) for ct, cnt in ct_counts.items() if int(cnt) >= 200 and str(ct).lower() != "unknown"]
        shared_cts = [
            ct
            for ct in cand_cts
            if int(np.sum((c_ctx == ct) & (c_pert == ctrl_val))) >= 40
            and all(int(np.sum((c_ctx == ct) & (c_pert == p))) >= spec.min_hold_pert_cells for p in all_perts)
        ][:16]
        t_like = [ct for ct in shared_cts if any(tok in ct.lower() for tok in ("t cell", "cd4", "cd8", "regulatory t"))]
        ctx_vals = t_like[:3] if (t_like and len(t_like) < len(shared_cts)) else shared_cts[: max(1, min(3, len(shared_cts) // 3))]
        hold_vals = [ct for ct in shared_cts if ct not in set(ctx_vals)]
    else:
        counts_by_ctx = c_ctx.value_counts()
        abundant_ctx = [str(k) for k, cnt in counts_by_ctx.items() if int(cnt) >= 30]
        all_ctx_vals = abundant_ctx if len(abundant_ctx) >= 2 else [str(k) for k in counts_by_ctx.index.tolist()]
        lower_map = {v.lower(): v for v in all_ctx_vals}
        ctx_vals = [lower_map.get(v.lower(), v) for v in spec.context_values] if spec.context_values else [all_ctx_vals[0]]
        hold_vals = (
            [lower_map.get(v.lower(), v) for v in spec.holdout_values]
            if spec.holdout_values
            else [v for v in all_ctx_vals if v not in set(ctx_vals)]
        )

    # Filter perturbations with sufficient cells in BOTH context and holdout lineages
    ctx_mask_all = c_ctx.isin(ctx_vals).to_numpy()
    hold_mask_all = c_ctx.isin(hold_vals).to_numpy()
    pert_counts = c_pert[ctx_mask_all & (c_pert != ctrl_val)].value_counts()
    cand_perts = [str(p) for p in pert_counts.index.tolist()]
    valid_perts: List[str] = []
    for p in cand_perts:
        n_c = int(np.sum(ctx_mask_all & (c_pert == p)))
        n_h = int(np.sum(hold_mask_all & (c_pert == p)))
        if n_c >= spec.min_ctx_pert_cells and n_h >= spec.min_hold_pert_cells:
            valid_perts.append(p)
        if spec.max_perturbations is not None and len(valid_perts) >= spec.max_perturbations:
            break
    valid_perts = sorted(valid_perts)
    keep_conds = {ctrl_val, *valid_perts}

    # Select row indices for context, test_ctrl, and gt_holdout
    ctx_sel: List[int] = []
    test_sel: List[int] = []
    gt_sel: List[int] = []

    for ct in ctx_vals:
        for cond in sorted(keep_conds):
            rows = np.where((c_ctx == ct) & (c_pert == cond))[0]
            if spec.max_ctx_cells_per_cond_ct and rows.size > spec.max_ctx_cells_per_cond_ct:
                rows = np.sort(rng.choice(rows, size=spec.max_ctx_cells_per_cond_ct, replace=False))
            ctx_sel.extend(rows.tolist())

    valid_query_strata: List[str] = []
    for h_ct in hold_vals:
        c_rows = np.where((c_ctx == h_ct) & (c_pert == ctrl_val))[0]
        if c_rows.size < 2:
            continue
        has_pert = any(int(np.sum((c_ctx == h_ct) & (c_pert == p))) >= 2 for p in valid_perts)
        if not has_pert:
            continue
        valid_query_strata.append(h_ct)
        c_take = (
            np.sort(rng.choice(c_rows, size=spec.max_test_cells_per_type, replace=False))
            if (spec.max_test_cells_per_type and c_rows.size > spec.max_test_cells_per_type)
            else c_rows
        )
        test_sel.extend(c_take.tolist())
        gt_sel.extend(c_take.tolist())
        for p in valid_perts:
            p_rows = np.where((c_ctx == h_ct) & (c_pert == p))[0]
            if spec.max_test_cells_per_type and p_rows.size > spec.max_test_cells_per_type:
                p_rows = np.sort(rng.choice(p_rows, size=spec.max_test_cells_per_type, replace=False))
            gt_sel.extend(p_rows.tolist())

    # Pass 2: Materialize only the selected cells shard-by-shard and normalize to log1p(10k)
    needed_global = np.unique(np.array(ctx_sel + test_sel + gt_sel, dtype=np.int64))
    global_to_local = {int(g): i for i, g in enumerate(needed_global.tolist())}
    norm_pool = np.zeros((needed_global.size, len(target_genes)), dtype=np.float32)
    raw_csr_rows: Dict[int, sparse.csr_matrix] = {}

    for s_idx, lp in enumerate(filtered_paths):
        mask_s = combined_obs.iloc[needed_global]["__shard_idx__"].to_numpy() == s_idx
        if not np.any(mask_s):
            continue
        global_rows_s = needed_global[mask_s]
        shard_rows_s = combined_obs.iloc[global_rows_s]["__row_idx__"].to_numpy()
        s_ad = ad.read_h5ad(str(lp))
        sub_ad = s_ad[shard_rows_s].copy()
        del s_ad
        gcol = detect_best_gene_col(sub_ad, target_genes, ds_cfg.gene_name_col)
        csr = align_adata_to_target_genes_csr(sub_ad, target_genes, gcol, ds_cfg.raw_count_recovery)
        norm_sub = normalize_log1p_10k(csr, target_sum=1e4)
        for loc_i, g_row in enumerate(global_rows_s.tolist()):
            norm_pool[global_to_local[int(g_row)]] = norm_sub[loc_i]
            if export_h5ad_splits:
                raw_csr_rows[int(g_row)] = csr.getrow(loc_i)
        del sub_ad, csr, norm_sub
        gc.collect()

    if export_h5ad_splits:
        h5_dir = out_suite_dir / "h5ad_splits" / spec.name
        h5_dir.mkdir(parents=True, exist_ok=True)
        var_df = pd.DataFrame({"gene_symbols": list(target_genes)}, index=list(target_genes))
        for tag, sel_rows in (("context", ctx_sel), ("test_ctrl", test_sel)):
            x_sp = sparse.vstack([raw_csr_rows[int(r)] for r in sel_rows], format="csr")
            obs_sub = combined_obs.iloc[list(sel_rows)][[pert_col, ctx_col]].copy().reset_index(drop=True)
            obs_sub.index = [f"{tag}_{i}" for i in range(len(sel_rows))]
            ad.AnnData(X=x_sp, obs=obs_sub, var=var_df.copy()).write_h5ad(h5_dir / f"{tag}.h5ad")
        raw_csr_rows.clear()

    def _gather(sel: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx = [global_to_local[int(r)] for r in sel]
        mat = norm_pool[idx]
        p_arr = c_pert.iloc[list(sel)].to_numpy(dtype=str)
        ct_arr = c_ctx.iloc[list(sel)].to_numpy(dtype=str)
        return mat, p_arr, ct_arr

    ctx_norm, ctx_pert_arr, ctx_ct_arr = _gather(ctx_sel)
    test_norm, test_pert_arr, test_ct_arr = _gather(test_sel)
    gt_norm, gt_pert_arr, gt_ct_arr = _gather(gt_sel)
    del norm_pool
    gc.collect()

    leakage_audit = assert_zero_split_leakage(ctx_ct_arr, test_ct_arr, test_pert_arr, gt_ct_arr, ctrl_val)

    # Air-gap Step 1: Write ground-truth bundle FIRST and immediately delete `gt_norm`
    gt_out.parent.mkdir(parents=True, exist_ok=True)
    gt_payload = build_private_gt_bundle(
        benchmark_name=spec.name,
        suite_name=spec.suite,
        target_genes=target_genes,
        gt_norm=gt_norm,
        gt_pert_arr=gt_pert_arr,
        gt_ct_arr=gt_ct_arr,
        test_norm=test_norm,
        test_ct_arr=test_ct_arr,
        non_ctrl_perts=valid_perts,
        ctrl_val=ctrl_val,
        holdout_strata=valid_query_strata,
    )
    n_eval_splits = int(len(gt_payload["split_perturbations"]))
    n_gt_cells = int(gt_norm.shape[0])
    np.savez(str(gt_out), **gt_payload)
    del gt_norm, gt_payload
    gc.collect()

    # Air-gap Step 2: Build blind public bundle strictly from `(ctx_norm, test_norm)`
    pub_out.parent.mkdir(parents=True, exist_ok=True)
    pub_payload = build_blind_public_bundle(
        benchmark_name=spec.name,
        suite_name=spec.suite,
        modality=spec.modality,
        target_genes=target_genes,
        ctx_norm=ctx_norm,
        ctx_pert_arr=ctx_pert_arr,
        ctx_ct_arr=ctx_ct_arr,
        test_norm=test_norm,
        test_ct_arr=test_ct_arr,
        ctrl_val=ctrl_val,
        valid_query_strata=valid_query_strata,
    )
    np.savez(str(pub_out), **pub_payload)

    manifest = {
        "suite": spec.suite,
        "benchmark_name": spec.name,
        "short_label": spec.short_label,
        "modality": spec.modality,
        "control_value": ctrl_val,
        "context_lineages": sorted(np.unique(ctx_ct_arr).tolist()),
        "query_lineages": list(valid_query_strata),
        "n_perturbations": len(valid_perts),
        "n_evaluated_splits": n_eval_splits,
        "n_context_cells": int(ctx_norm.shape[0]),
        "n_query_ctrl_cells": int(test_norm.shape[0]),
        "n_gt_holdout_cells": n_gt_cells,
        "public_npz": str(pub_out),
        "public_npz_sha256": sha256_file(pub_out),
        "private_gt_npz": str(gt_out),
        "private_gt_npz_sha256": sha256_file(gt_out),
        "leakage_audit": leakage_audit,
    }
    man_out.parent.mkdir(parents=True, exist_ok=True)
    man_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def prepare_suite_splits(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    suites: Sequence[str] = (SUITE_CANONICAL,),
    use_gcs_mirror_raw: bool = False,
    export_h5ad_splits: bool = False,
    force: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """Prepare air-gapped `(public_blind, private_gt)` split bundles for requested suites."""
    raw_root = data_dir / ("gcs_mirror" if use_gcs_mirror_raw else "raw")
    vocab_path = raw_root / "vocab" / VOCAB_FILENAME
    if not vocab_path.exists():
        if BUNDLED_GENE_LIST_PATH.exists():
            vocab_path = BUNDLED_GENE_LIST_PATH
        else:
            raise FileNotFoundError(f"Vocabulary file missing at {vocab_path}. Run 01_download_data.py first.")
    target_genes = load_target_genes(vocab_path)

    results: Dict[str, List[Dict[str, Any]]] = {}
    for suite in suites:
        out_suite_dir = data_dir / "splits" / suite
        suite_manifests: List[Dict[str, Any]] = []
        for spec in SUITE_SPECS[suite]:
            ds_dir = raw_root / spec.dataset_key
            shard_paths = sorted(ds_dir.rglob("*.h5ad"))
            man = prepare_benchmark_split_from_h5ads(
                spec=spec,
                shard_paths=shard_paths,
                target_genes=target_genes,
                out_suite_dir=out_suite_dir,
                export_h5ad_splits=export_h5ad_splits,
                force=force,
            )
            suite_manifests.append(man)
        results[suite] = suite_manifests
    return results


def stage_prebuilt_splits_from_gcs(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    suites: Sequence[str] = (SUITE_CANONICAL,),
    gcs_prefix: str = PREBUILT_SPLITS_GCS_PREFIX,
    force: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """Stage pre-compiled air-gapped `public_blind` & `private_gt` split `.npz` bundles from GCS."""
    results: Dict[str, List[Dict[str, Any]]] = {}
    for suite in suites:
        gcs_suite = PREBUILT_SUITE_DIR_MAP[suite]
        out_suite_dir = data_dir / "splits" / suite
        suite_manifests: List[Dict[str, Any]] = []
        for spec in SUITE_SPECS[suite]:
            pub_out = out_suite_dir / "public_blind" / f"{spec.name}.npz"
            gt_out = out_suite_dir / "private_gt" / f"{spec.name}_gt.npz"
            man_out = out_suite_dir / "manifests" / f"{spec.name}_manifest.json"
            if not (pub_out.exists() and gt_out.exists() and man_out.exists()) or force:
                _download_gcs(f"{gcs_prefix}/public_blind/{gcs_suite}/{spec.name}.npz", pub_out)
                _download_gcs(f"{gcs_prefix}/private_gt/{gcs_suite}/{spec.name}_gt.npz", gt_out)
                try:
                    _download_gcs(f"{gcs_prefix}/public_blind/{gcs_suite}/{spec.name}_manifest.json", man_out)
                except Exception:  # noqa: BLE001
                    man_out.parent.mkdir(parents=True, exist_ok=True)
                    man_out.write_text(json.dumps({"suite": suite, "benchmark_name": spec.name}), encoding="utf-8")
                LOGGER.info("[stage-gcs] Staged %s/%s", suite, spec.name)
            man_doc = json.loads(man_out.read_text(encoding="utf-8"))
            suite_manifests.append(man_doc)
        results[suite] = suite_manifests
    return results

