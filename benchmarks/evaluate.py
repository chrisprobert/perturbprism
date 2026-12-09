"""Checkpointed single-cell evaluator with 10,000-draw perturbation-clustered bootstrap error bars."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import gc
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse, stats

from .config import (
    DEFAULT_RESULTS_DIR,
    MODEL_DISPLAY_NAMES,
    MODEL_REGISTRY,
    PRIMARY_MODEL_IDS,
    SUITE_CANONICAL,
    SUITE_SPECS,
)
from .metrics import (
    compute_differential_expression,
    compute_per_perturbation_pds,
    evaluate_split_metrics_with_cached_gt,
)

LOGGER = logging.getLogger("benchmarks.evaluate")

PRIMARY_METRIC_KEYS: Tuple[Tuple[str, str], ...] = (
    ("d_hvg", "pearson_delta_top2000_hvg"),
    ("d_deg50", "pearson_delta_top50_deg"),
    ("pds", "pds"),
    ("dir_match", "de_direction_match"),
    ("de_overlap_at_50", "de_overlap_at_50"),
    ("unscaled_r2_deg50", "r2_delta_top50_deg"),
)


def _apply_cell_shift_and_slope(
    x_ctrl: np.ndarray,
    d_vec: np.ndarray,
    basal_slope: Optional[np.ndarray] = None,
) -> np.ndarray:
    shift = d_vec[None, :]
    if basal_slope is not None:
        centered = x_ctrl - np.mean(x_ctrl, axis=0, keepdims=True)
        shift = shift + centered * basal_slope[None, :]
    return np.clip(x_ctrl + shift, 0.0, None)


def load_cached_gt_bundle(gt_npz_path: Path) -> Dict[str, Any]:
    """Load `private_gt/<bench>_gt.npz` and precompute true DE / HVG indices once across all models."""
    with np.load(str(gt_npz_path), allow_pickle=True) as z:
        suite_name = str(z["suite_name"][0])
        b_name = str(z["benchmark_name"][0])
        target_genes = [str(g) for g in z["target_genes"].tolist()]
        ctrl_val = str(z["ctrl_val"][0])
        non_ctrl_perts = [str(p) for p in z["non_ctrl_perts"].tolist()]
        valid_strata = [str(s) for s in z["valid_query_strata"].tolist()]
        split_perts = [str(p) for p in z["split_perturbations"].tolist()]
        split_strata = [str(s) for s in z["split_query_strata"].tolist()]
        pooled_pert_names = [str(p) for p in z["pooled_pert_names"].tolist()]
        delta_true_pooled = [row.copy() for row in z["delta_true_pooled"].astype(np.float32)]

        gt_mat = sparse.csr_matrix(
            (z["gt_csr_data"].astype(np.float32), z["gt_csr_indices"].astype(np.int32), z["gt_csr_indptr"].astype(np.int32)),
            shape=tuple(int(x) for x in z["gt_csr_shape"].tolist()),
        ).toarray().astype(np.float32)
        gt_pert_labels = np.array([str(x) for x in z["gt_pert_labels"].tolist()])
        gt_ctx_labels = np.array([str(x) for x in z["gt_ctx_labels"].tolist()])

        test_ctrl_norm = sparse.csr_matrix(
            (z["test_ctrl_csr_data"].astype(np.float32), z["test_ctrl_csr_indices"].astype(np.int32), z["test_ctrl_csr_indptr"].astype(np.int32)),
            shape=tuple(int(x) for x in z["test_ctrl_csr_shape"].tolist()),
        ).toarray().astype(np.float32)
        test_ctx_series = np.array([str(x) for x in z["test_ctrl_ctx_labels"].tolist()])

    obs_c_by_stratum = {st: gt_mat[(gt_pert_labels == ctrl_val) & (gt_ctx_labels == st)] for st in valid_strata}
    split_items: List[Dict[str, Any]] = []
    n_genes = len(target_genes)
    for pname, st in zip(split_perts, split_strata):
        obs_p_log = gt_mat[(gt_pert_labels == pname) & (gt_ctx_labels == st)]
        obs_c_log = obs_c_by_stratum[st]
        true_de = compute_differential_expression(obs_p_log, obs_c_log, fdr_alpha=0.05)
        true_rank_idx = np.argsort(-true_de["de_score"])
        combined_obs = np.vstack([obs_p_log, obs_c_log])
        top2000_hvg = np.argsort(-np.var(combined_obs, axis=0))[: min(2000, n_genes)]
        split_items.append(
            {
                "pert_name": pname,
                "stratum": st,
                "n_obs_pert": int(obs_p_log.shape[0]),
                "true_de": true_de,
                "true_rank_idx": true_rank_idx,
                "top2000_hvg": top2000_hvg,
            }
        )
    del gt_mat
    gc.collect()

    return {
        "suite_name": suite_name,
        "benchmark_name": b_name,
        "target_genes": target_genes,
        "ctrl_val": ctrl_val,
        "non_ctrl_perts": non_ctrl_perts,
        "valid_strata": valid_strata,
        "pooled_pert_names": pooled_pert_names,
        "delta_true_pooled": delta_true_pooled,
        "test_ctrl_norm": test_ctrl_norm,
        "mean_test_ctrl_all": np.mean(test_ctrl_norm, axis=0),
        "test_ctx_series": test_ctx_series,
        "obs_c_by_stratum": obs_c_by_stratum,
        "split_items": split_items,
    }


def score_prediction_npz_on_cached_gt(
    model_id: str,
    pred_npz_path: Path,
    cached_gt: Mapping[str, Any],
) -> Dict[str, Any]:
    """Score one model's `.npz` prediction bundle (either shift/slope or cell-level DL/FM) on a pre-cached GT."""
    target_genes = cached_gt["target_genes"]
    test_ctrl_norm = cached_gt["test_ctrl_norm"]
    test_ctx_series = cached_gt["test_ctx_series"]

    with np.load(str(pred_npz_path), allow_pickle=True) as z:
        files = set(z.files)
        if "target_genes" in files:
            assert [str(g) for g in z["target_genes"].tolist()] == target_genes, f"Gene mismatch in {pred_npz_path}"
        npz_perts = [str(p) for p in z["non_ctrl_perts"].tolist()]
        is_cell_level = ("pred_cells_log1p" in files) and ("pred_syn_ctrl_log1p" in files)
        if is_cell_level:
            pred_cells_all = np.asarray(z["pred_cells_log1p"], dtype=np.float32)
            pred_syn_ctrl = np.asarray(z["pred_syn_ctrl_log1p"], dtype=np.float32)
            npz_strata = list(cached_gt["valid_strata"])
            d_cell = None
            b_slope = None
        else:
            npz_strata = [str(q) for q in z["query_strata"].tolist()]
            d_cell = np.asarray(z["delta_cell_shift"], dtype=np.float32)
            if d_cell.ndim == 2:
                d_cell = np.broadcast_to(d_cell[:, None, :], (d_cell.shape[0], len(npz_strata), d_cell.shape[1])).copy()
            b_slope = np.asarray(z["cell_basal_slope"], dtype=np.float32) if "cell_basal_slope" in files else None
            pred_cells_all = None
            pred_syn_ctrl = None

    pert_to_idx = {p: i for i, p in enumerate(npz_perts)}
    stratum_to_idx = {s: i for i, s in enumerate(npz_strata)}

    # Pooled predicted shift per perturbation (for PDS)
    delta_pred_pooled: List[np.ndarray] = []
    for pname in cached_gt["pooled_pert_names"]:
        p_idx = pert_to_idx[pname]
        if is_cell_level:
            assert pred_cells_all is not None and pred_syn_ctrl is not None
            delta_pred_pooled.append(np.mean(pred_cells_all[p_idx], axis=0) - np.mean(pred_syn_ctrl, axis=0))
        else:
            assert d_cell is not None
            pred_p_all = test_ctrl_norm.copy()
            for q_name, q_idx in stratum_to_idx.items():
                q_mask = test_ctx_series == q_name
                if np.any(q_mask):
                    pred_p_all[q_mask] = _apply_cell_shift_and_slope(
                        pred_p_all[q_mask],
                        d_cell[p_idx, q_idx],
                        b_slope[p_idx, q_idx] if b_slope is not None else None,
                    )
            delta_pred_pooled.append(np.mean(pred_p_all, axis=0) - cached_gt["mean_test_ctrl_all"])

    per_split_records: List[Dict[str, Any]] = []
    for item in cached_gt["split_items"]:
        pname = item["pert_name"]
        st = item["stratum"]
        obs_c_log = cached_gt["obs_c_by_stratum"][st]
        p_idx = pert_to_idx[pname]
        if is_cell_level:
            assert pred_cells_all is not None and pred_syn_ctrl is not None
            pr_mask = test_ctx_series == st
            pred_p_log = pred_cells_all[p_idx][pr_mask]
            pred_c_log = pred_syn_ctrl[pr_mask]
        else:
            assert d_cell is not None
            q_idx = stratum_to_idx[st]
            pred_p_log = _apply_cell_shift_and_slope(
                obs_c_log,
                d_cell[p_idx, q_idx],
                b_slope[p_idx, q_idx] if b_slope is not None else None,
            )
            pred_c_log = obs_c_log
        m_s = evaluate_split_metrics_with_cached_gt(
            true_de=item["true_de"],
            true_rank_idx=item["true_rank_idx"],
            top2000_hvg=item["top2000_hvg"],
            n_obs_pert=item["n_obs_pert"],
            obs_c_log=obs_c_log,
            pred_p_log=pred_p_log,
            pred_c_log=pred_c_log,
        )
        per_split_records.append({"perturbation": pname, "cell_context": st, **m_s})

    pds_scores = compute_per_perturbation_pds(cached_gt["delta_true_pooled"], delta_pred_pooled)
    pds_by_pert = {p: float(v) for p, v in zip(cached_gt["pooled_pert_names"], pds_scores)}

    def _mean_col(col: str) -> float:
        vals = [float(r[col]) for r in per_split_records if math.isfinite(float(r[col]))]
        return float(np.mean(vals)) if vals else float("nan")

    summary = {
        "d_hvg": _mean_col("pearson_delta_top2000_hvg"),
        "d_deg50": _mean_col("pearson_delta_top50_deg"),
        "pds": float(np.mean([v for v in pds_by_pert.values() if math.isfinite(v)])) if pds_by_pert else float("nan"),
        "dir_match": _mean_col("de_direction_match"),
        "de_overlap_at_50": _mean_col("de_overlap_at_50"),
        "unscaled_r2_deg50": _mean_col("r2_delta_top50_deg"),
        "num_evaluated_splits": len(per_split_records),
        "num_perturbations": len(pds_by_pert),
    }

    return {
        "model_id": model_id,
        "benchmark_name": cached_gt["benchmark_name"],
        "summary": summary,
        "per_perturbation_pds": pds_by_pert,
        "per_split_records": per_split_records,
    }


def _extract_perturbation_cluster_vectors(
    bench_result: Mapping[str, Any],
) -> Tuple[List[str], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Build per-perturbation cluster sums & counts so stratified cluster-bootstrap matches split-level means."""
    recs = bench_result["per_split_records"]
    pds_map = bench_result.get("per_perturbation_pds") or {}
    perts = sorted({str(r["perturbation"]) for r in recs} | set(pds_map.keys()))
    p_to_i = {p: i for i, p in enumerate(perts)}
    n_p = len(perts)

    sums: Dict[str, np.ndarray] = {mk: np.zeros(n_p, dtype=np.float64) for mk, _ in PRIMARY_METRIC_KEYS}
    cnts: Dict[str, np.ndarray] = {mk: np.zeros(n_p, dtype=np.float64) for mk, _ in PRIMARY_METRIC_KEYS}

    for r in recs:
        pi = p_to_i[str(r["perturbation"])]
        for short_k, raw_k in PRIMARY_METRIC_KEYS:
            if short_k == "pds":
                continue
            val = float(r.get(raw_k, float("nan")))
            if math.isfinite(val):
                sums[short_k][pi] += val
                cnts[short_k][pi] += 1.0

    for p, pv in pds_map.items():
        if math.isfinite(float(pv)):
            pi = p_to_i[str(p)]
            sums["pds"][pi] = float(pv)
            cnts["pds"][pi] = 1.0

    return perts, sums, cnts


def bootstrap_single_model_error_bars(
    bench_results_by_name: Mapping[str, Mapping[str, Any]],
    benchmark_order: Sequence[str],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute point estimates + SEM + 95% perturbation-clustered bootstrap CIs at all aggregation levels.

    Resamples perturbation clusters `(0 .. P_b - 1)` with replacement inside each benchmark `b`:
      - Per-benchmark metric on draw `d`: `sum_i w_i sum_{s in p_i} m_s / sum_i w_i n_{p_i}` (ratio-of-sums
        matching `mean(per_split_records)` identically when `w_i = 1`).
      - Benchmark-Macro on draw `d`: unweighted mean across benchmarks in `benchmark_order`.
      - Perturbation-Macro on draw `d`: unweighted mean of per-perturbation means across all `sum_b P_b` perturbations.
    """
    rng = np.random.default_rng(seed)

    per_bench_stats: Dict[str, Dict[str, Dict[str, float]]] = {}
    bench_boot_draws: Dict[str, Dict[str, np.ndarray]] = {mk: {} for mk, _ in PRIMARY_METRIC_KEYS}
    pert_means_all: Dict[str, List[np.ndarray]] = {mk: [] for mk, _ in PRIMARY_METRIC_KEYS}
    pert_boot_parts: Dict[str, List[np.ndarray]] = {mk: [] for mk, _ in PRIMARY_METRIC_KEYS}

    total_splits = 0
    total_perts = 0

    for b_name in benchmark_order:
        res = bench_results_by_name[b_name]
        total_splits += int(res["summary"]["num_evaluated_splits"])
        perts, sums, cnts = _extract_perturbation_cluster_vectors(res)
        n_p = len(perts)
        total_perts += n_p

        # Sample (n_bootstrap, n_p) cluster indices once per benchmark across all metrics
        idx_mat = rng.integers(0, n_p, size=(n_bootstrap, n_p))
        per_bench_stats[b_name] = {}

        for mk, _ in PRIMARY_METRIC_KEYS:
            pt = float(res["summary"][mk])
            s_vec = sums[mk]
            c_vec = cnts[mk]
            p_means = np.where(c_vec > 0, s_vec / np.maximum(c_vec, 1.0), np.nan)
            valid_p = p_means[np.isfinite(p_means)]
            pert_means_all[mk].append(valid_p)

            boot_num = np.sum(s_vec[idx_mat], axis=1)
            boot_den = np.sum(c_vec[idx_mat], axis=1)
            draws_b = np.where(boot_den > 0, boot_num / np.maximum(boot_den, 1.0), pt)
            bench_boot_draws[mk][b_name] = draws_b

            if valid_p.size > 0:
                idx_pm = rng.integers(0, valid_p.size, size=(n_bootstrap, valid_p.size))
                pert_boot_parts[mk].append(np.sum(valid_p[idx_pm], axis=1))

            per_bench_stats[b_name][mk] = {
                "mean": pt,
                "sem": float(np.std(draws_b, ddof=1)),
                "ci95_low": float(np.percentile(draws_b, 2.5)),
                "ci95_high": float(np.percentile(draws_b, 97.5)),
                "n_perturbations": int(valid_p.size),
                "n_splits": int(np.sum(c_vec)),
            }

    bench_macro: Dict[str, Dict[str, float]] = {}
    pert_macro: Dict[str, Dict[str, float]] = {}

    for mk, _ in PRIMARY_METRIC_KEYS:
        # Benchmark-Macro
        b_pts = np.array([per_bench_stats[b][mk]["mean"] for b in benchmark_order], dtype=np.float64)
        pt_bm = float(np.mean(b_pts))
        bm_draws = np.mean(np.column_stack([bench_boot_draws[mk][b] for b in benchmark_order]), axis=1)
        if mk == "pds" and len(benchmark_order) >= 2 and float(np.std(bm_draws)) < 1e-12 and float(np.std(b_pts)) > 1e-12:
            # Imported DL/scFM summary checkpoints store benchmark-level PDS; resample benchmarks for macro PDS CI
            b_idx = rng.integers(0, len(benchmark_order), size=(n_bootstrap, len(benchmark_order)))
            bm_draws = np.mean(b_pts[b_idx], axis=1)
        bench_macro[mk] = {
            "mean": pt_bm,
            "sem": float(np.std(bm_draws, ddof=1)),
            "ci95_low": float(np.percentile(bm_draws, 2.5)),
            "ci95_high": float(np.percentile(bm_draws, 97.5)),
        }

        # Perturbation-Macro
        all_p = np.concatenate(pert_means_all[mk]) if pert_means_all[mk] else np.array([], dtype=np.float64)
        if all_p.size > 0:
            pt_pm = float(np.mean(all_p))
            pm_draws = np.sum(np.column_stack(pert_boot_parts[mk]), axis=1) / float(all_p.size)
            pert_macro[mk] = {
                "mean": pt_pm,
                "sem": float(np.std(pm_draws, ddof=1)),
                "ci95_low": float(np.percentile(pm_draws, 2.5)),
                "ci95_high": float(np.percentile(pm_draws, 97.5)),
                "n_perturbations": int(all_p.size),
            }
        else:
            pert_macro[mk] = {"mean": float("nan"), "sem": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan"), "n_perturbations": 0}

    return {
        "num_benchmarks": len(benchmark_order),
        "num_unique_perturbations": total_perts,
        "num_evaluated_splits": total_splits,
        "benchmark_macro": bench_macro,
        "perturbation_macro": pert_macro,
        "per_benchmark": per_bench_stats,
    }


def compute_paired_bootstrap_comparison(
    cand_by_bench: Mapping[str, Mapping[str, Any]],
    ref_by_bench: Mapping[str, Mapping[str, Any]],
    benchmark_order: Sequence[str],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Paired perturbation-clustered bootstrap CIs, p-values, Wilcoxon signed-rank p, and win/tie/loss counts."""
    rng = np.random.default_rng(seed)
    idx_by_bench: Dict[str, np.ndarray] = {}
    extracted: Dict[str, Tuple[List[str], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]] = {}

    for b in benchmark_order:
        perts_c, sums_c, cnts_c = _extract_perturbation_cluster_vectors(cand_by_bench[b])
        perts_r, sums_r, cnts_r = _extract_perturbation_cluster_vectors(ref_by_bench[b])
        assert perts_c == perts_r, f"Perturbation alignment mismatch on {b}"
        idx_by_bench[b] = rng.integers(0, len(perts_c), size=(n_bootstrap, len(perts_c)))
        extracted[b] = (perts_c, sums_c, cnts_c, sums_r, cnts_r)

    out: Dict[str, Dict[str, Any]] = {}
    for mk, _ in PRIMARY_METRIC_KEYS:
        bm_diff_draws = np.zeros(n_bootstrap, dtype=np.float64)
        pm_diff_parts: List[np.ndarray] = []
        paired_pert_diffs: List[float] = []
        pt_bm_c: List[float] = []
        pt_bm_r: List[float] = []

        for b in benchmark_order:
            perts, sc, cc, sr, cr = extracted[b]
            idx = idx_by_bench[b]
            pt_c = float(cand_by_bench[b]["summary"][mk])
            pt_r = float(ref_by_bench[b]["summary"][mk])
            pt_bm_c.append(pt_c)
            pt_bm_r.append(pt_r)

            dc = np.where(np.sum(cc[mk][idx], axis=1) > 0, np.sum(sc[mk][idx], axis=1) / np.maximum(np.sum(cc[mk][idx], axis=1), 1.0), pt_c)
            dr = np.where(np.sum(cr[mk][idx], axis=1) > 0, np.sum(sr[mk][idx], axis=1) / np.maximum(np.sum(cr[mk][idx], axis=1), 1.0), pt_r)
            bm_diff_draws += (dc - dr) / float(len(benchmark_order))

            pmc = np.where(cc[mk] > 0, sc[mk] / np.maximum(cc[mk], 1.0), np.nan)
            pmr = np.where(cr[mk] > 0, sr[mk] / np.maximum(cr[mk], 1.0), np.nan)
            valid = np.isfinite(pmc) & np.isfinite(pmr)
            diffs_b = (pmc - pmr)[valid]
            paired_pert_diffs.extend(diffs_b.tolist())
            if diffs_b.size > 0:
                idx_v = rng.integers(0, diffs_b.size, size=(n_bootstrap, diffs_b.size))
                pm_diff_parts.append(np.sum(diffs_b[idx_v], axis=1))

        p_diffs = np.asarray(paired_pert_diffs, dtype=np.float64)
        wins = int(np.sum(p_diffs > 1e-9))
        losses = int(np.sum(p_diffs < -1e-9))
        ties = int(p_diffs.size - wins - losses)

        nz_diffs = p_diffs[np.abs(p_diffs) > 1e-12]
        if nz_diffs.size >= 3:
            try:
                _, wilcoxon_p = stats.wilcoxon(nz_diffs)
                wilcoxon_p = float(wilcoxon_p)
            except Exception:  # noqa: BLE001
                wilcoxon_p = 1.0
        else:
            wilcoxon_p = 1.0

        p_neg_bm = float(np.mean(bm_diff_draws <= 0.0))
        p_pos_bm = float(np.mean(bm_diff_draws >= 0.0))
        boot_p_bm = float(min(1.0, 2.0 * min(p_neg_bm, p_pos_bm)))

        pm_draws = np.sum(np.column_stack(pm_diff_parts), axis=1) / max(1, p_diffs.size) if pm_diff_parts else np.zeros(n_bootstrap)

        out[mk] = {
            "delta_bench_macro": float(np.mean(pt_bm_c) - np.mean(pt_bm_r)),
            "sem_bench_macro": float(np.std(bm_diff_draws, ddof=1)),
            "ci95_bench_macro": [float(np.percentile(bm_diff_draws, 2.5)), float(np.percentile(bm_diff_draws, 97.5))],
            "bootstrap_p_bench_macro": boot_p_bm,
            "delta_pert_macro": float(np.mean(p_diffs)) if p_diffs.size else float("nan"),
            "sem_pert_macro": float(np.std(pm_draws, ddof=1)),
            "ci95_pert_macro": [float(np.percentile(pm_draws, 2.5)), float(np.percentile(pm_draws, 97.5))],
            "wilcoxon_p": wilcoxon_p,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "n_perturbations": int(p_diffs.size),
        }
    return out


def evaluate_suite_with_checkpoints(
    *,
    suite: str = SUITE_CANONICAL,
    splits_dir: Path,
    preds_dir: Path,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    model_ids: Sequence[str] = PRIMARY_MODEL_IDS,
    reference_model_ids: Sequence[str] = ("pca_ridge", "perturb_mean"),
    n_bootstrap: int = 10000,
    output_stem: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Evaluate models on `suite` using per-`(suite, model, benchmark)` checkpoints + 10,000-draw bootstrap CIs."""
    bench_order = [spec.name for spec in SUITE_SPECS[suite]]
    ckpt_dir = results_dir / "checkpoints" / suite
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    per_model_bench: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in model_ids}

    for b_name in bench_order:
        needed_models = [
            m for m in model_ids if force or not (ckpt_dir / f"{m}__{b_name}.json").exists()
        ]
        if needed_models:
            gt_path = splits_dir / suite / "private_gt" / f"{b_name}_gt.npz"
            if not gt_path.exists():
                raise FileNotFoundError(f"Missing private GT bundle: {gt_path}")
            LOGGER.info("Loading GT %s/%s to score %s ...", suite, b_name, needed_models)
            cached_gt = load_cached_gt_bundle(gt_path)
            for m in needed_models:
                pred_npz = preds_dir / suite / m / f"{b_name}.npz"
                if not pred_npz.exists():
                    raise FileNotFoundError(f"Missing prediction bundle: {pred_npz}")
                res_mb = score_prediction_npz_on_cached_gt(m, pred_npz, cached_gt)
                (ckpt_dir / f"{m}__{b_name}.json").write_text(json.dumps(res_mb, indent=2), encoding="utf-8")
            del cached_gt
            gc.collect()

        for m in model_ids:
            ckpt_file = ckpt_dir / f"{m}__{b_name}.json"
            per_model_bench[m][b_name] = json.loads(ckpt_file.read_text(encoding="utf-8"))

    models_out: Dict[str, Any] = {}
    for m in model_ids:
        eb = bootstrap_single_model_error_bars(per_model_bench[m], bench_order, n_bootstrap=n_bootstrap, seed=42)
        comparisons: Dict[str, Any] = {}
        ref_set = list(reference_model_ids)
        if m == "subspace":
            # Compare Subspace head-to-head against EVERY other evaluated model in the suite
            for other_m in model_ids:
                if other_m != "subspace" and other_m not in ref_set:
                    ref_set.append(other_m)
        for ref_m in ref_set:
            if ref_m in per_model_bench and ref_m != m:
                comparisons[f"vs_{ref_m}"] = compute_paired_bootstrap_comparison(
                    per_model_bench[m], per_model_bench[ref_m], bench_order, n_bootstrap=n_bootstrap, seed=42
                )
        mspec = MODEL_REGISTRY.get(m)
        models_out[m] = {
            "display_name": MODEL_DISPLAY_NAMES.get(m, m),
            "short_label": mspec.short_label if mspec else MODEL_DISPLAY_NAMES.get(m, m),
            "family": mspec.family if mspec else "ablation",
            "params_m": mspec.params_m if mspec else 0.0,
            "training_regime": mspec.training_regime if mspec else "zero_shot_closed_form",
            **eb,
            "paired_comparisons": comparisons,
        }

    stem = output_stem or f"{suite}_summary"
    summary_payload = {
        "suite": suite,
        "scored_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_order": bench_order,
        "n_bootstrap": n_bootstrap,
        "models": models_out,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = results_dir / f"{stem}.json"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    export_summary_tables(summary_payload, results_dir / "tables", stem=stem)
    return summary_payload


def export_summary_tables(summary_payload: Mapping[str, Any], tables_dir: Path, *, stem: str) -> None:
    """Export publication-ready CSV and Markdown summary tables with 95% CIs and SEMs."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    models = summary_payload["models"]
    bench_order = summary_payload["benchmark_order"]

    # 1. Macro CSV table (Benchmark-Macro + Perturbation-Macro + 95% CIs)
    csv_path = tables_dir / f"{stem}_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "model_id",
                "display_name",
                "aggregation",
                "d_hvg_mean",
                "d_hvg_sem",
                "d_hvg_ci95_low",
                "d_hvg_ci95_high",
                "d_deg50_mean",
                "d_deg50_sem",
                "d_deg50_ci95_low",
                "d_deg50_ci95_high",
                "pds_mean",
                "pds_sem",
                "pds_ci95_low",
                "pds_ci95_high",
                "dir_match_mean",
                "dir_match_sem",
                "dir_match_ci95_low",
                "dir_match_ci95_high",
            ]
        )
        for m_id, m_doc in models.items():
            for agg_key in ("benchmark_macro", "perturbation_macro"):
                blk = m_doc[agg_key]
                row = [m_id, m_doc["display_name"], agg_key]
                for mk in ("d_hvg", "d_deg50", "pds", "dir_match"):
                    row.extend(
                        [
                            f"{blk[mk]['mean']:.6f}",
                            f"{blk[mk]['sem']:.6f}",
                            f"{blk[mk]['ci95_low']:.6f}",
                            f"{blk[mk]['ci95_high']:.6f}",
                        ]
                    )
                writer.writerow(row)

    # 2. Per-benchmark CSV table
    per_b_csv = tables_dir / f"{stem}_per_benchmark.csv"
    with per_b_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "benchmark",
                "model_id",
                "display_name",
                "n_perturbations",
                "n_splits",
                "d_hvg_mean",
                "d_hvg_sem",
                "d_hvg_ci95_low",
                "d_hvg_ci95_high",
                "d_deg50_mean",
                "d_deg50_sem",
                "d_deg50_ci95_low",
                "d_deg50_ci95_high",
                "pds_mean",
                "pds_sem",
                "dir_match_mean",
                "dir_match_sem",
            ]
        )
        for b_name in bench_order:
            for m_id, m_doc in models.items():
                pb = m_doc["per_benchmark"][b_name]
                writer.writerow(
                    [
                        b_name,
                        m_id,
                        m_doc["display_name"],
                        pb["d_hvg"]["n_perturbations"],
                        pb["d_hvg"]["n_splits"],
                        f"{pb['d_hvg']['mean']:.6f}",
                        f"{pb['d_hvg']['sem']:.6f}",
                        f"{pb['d_hvg']['ci95_low']:.6f}",
                        f"{pb['d_hvg']['ci95_high']:.6f}",
                        f"{pb['d_deg50']['mean']:.6f}",
                        f"{pb['d_deg50']['sem']:.6f}",
                        f"{pb['d_deg50']['ci95_low']:.6f}",
                        f"{pb['d_deg50']['ci95_high']:.6f}",
                        f"{pb['pds']['mean']:.6f}",
                        f"{pb['pds']['sem']:.6f}",
                        f"{pb['dir_match']['mean']:.6f}",
                        f"{pb['dir_match']['sem']:.6f}",
                    ]
                )

    # 3. Markdown human-readable report table
    md_lines = [
        f"# Summary Table: `{summary_payload['suite']}` (`B = {summary_payload['n_bootstrap']:,}` Bootstrap Draws)",
        "",
        "## Benchmark-Macro Mean (`[95% Bootstrap CI]`)",
        "",
        "| Model | `ΔHVG` | `ΔDEG50` | `PDS` | `DirMatch` |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for _, m_doc in models.items():
        bm = m_doc["benchmark_macro"]
        md_lines.append(
            f"| **{m_doc['display_name']}** | "
            f"`{bm['d_hvg']['mean']:.3f}` `[{bm['d_hvg']['ci95_low']:.3f}, {bm['d_hvg']['ci95_high']:.3f}]` | "
            f"`{bm['d_deg50']['mean']:.3f}` `[{bm['d_deg50']['ci95_low']:.3f}, {bm['d_deg50']['ci95_high']:.3f}]` | "
            f"`{bm['pds']['mean']:.3f}` `[{bm['pds']['ci95_low']:.3f}, {bm['pds']['ci95_high']:.3f}]` | "
            f"`{bm['dir_match']['mean']:.3f}` `[{bm['dir_match']['ci95_low']:.3f}, {bm['dir_match']['ci95_high']:.3f}]` |"
        )
    md_lines.extend(
        [
            "",
            "## Perturbation-Macro Mean (`[95% Bootstrap CI]`)",
            "",
            "| Model | `ΔHVG` | `ΔDEG50` | `PDS` | `DirMatch` |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, m_doc in models.items():
        pm = m_doc["perturbation_macro"]
        md_lines.append(
            f"| **{m_doc['display_name']}** | "
            f"`{pm['d_hvg']['mean']:.3f}` `[{pm['d_hvg']['ci95_low']:.3f}, {pm['d_hvg']['ci95_high']:.3f}]` | "
            f"`{pm['d_deg50']['mean']:.3f}` `[{pm['d_deg50']['ci95_low']:.3f}, {pm['d_deg50']['ci95_high']:.3f}]` | "
            f"`{pm['pds']['mean']:.3f}` `[{pm['pds']['ci95_low']:.3f}, {pm['pds']['ci95_high']:.3f}]` | "
            f"`{pm['dir_match']['mean']:.3f}` `[{pm['dir_match']['ci95_low']:.3f}, {pm['dir_match']['ci95_high']:.3f}]` |"
        )
    (tables_dir / f"{stem}_metrics.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 4. Head-to-head paired bootstrap table of Subspace vs. every other evaluated model
    if "subspace" in models and models["subspace"].get("paired_comparisons"):
        sub_cmps = models["subspace"]["paired_comparisons"]
        pair_csv = tables_dir / f"{stem}_paired_vs_subspace.csv"
        with pair_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "comparator_id",
                    "comparator_name",
                    "family",
                    "metric",
                    "delta_bench_macro",
                    "ci95_bench_low",
                    "ci95_bench_high",
                    "bootstrap_p_bench_macro",
                    "delta_pert_macro",
                    "ci95_pert_low",
                    "ci95_pert_high",
                    "wilcoxon_p",
                    "wins",
                    "ties",
                    "losses",
                ]
            )
            for cmp_key, cmp_metrics in sub_cmps.items():
                other_id = cmp_key.removeprefix("vs_")
                other_doc = models.get(other_id, {})
                for mk in ("d_hvg", "d_deg50", "pds", "dir_match"):
                    c = cmp_metrics[mk]
                    writer.writerow(
                        [
                            other_id,
                            other_doc.get("display_name", other_id),
                            other_doc.get("family", ""),
                            mk,
                            f"{c['delta_bench_macro']:.6f}",
                            f"{c['ci95_bench_macro'][0]:.6f}",
                            f"{c['ci95_bench_macro'][1]:.6f}",
                            f"{c['bootstrap_p_bench_macro']:.6e}",
                            f"{c['delta_pert_macro']:.6f}",
                            f"{c['ci95_pert_macro'][0]:.6f}",
                            f"{c['ci95_pert_macro'][1]:.6f}",
                            f"{c['wilcoxon_p']:.6e}",
                            c["wins"],
                            c["ties"],
                            c["losses"],
                        ]
                    )
