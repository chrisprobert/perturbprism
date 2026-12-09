"""Differential expression and single-cell perturbation prediction metrics."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, r2_score


def safe_pearsonr(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Numerically safe Pearson correlation returning float (`0.0` if constant)."""
    xv = np.asarray(x, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    valid = np.isfinite(xv) & np.isfinite(yv)
    if int(np.sum(valid)) < 2:
        return float("nan")
    xv = xv[valid]
    yv = yv[valid]
    vx = xv - xv.mean()
    vy = yv - yv.mean()
    denom = math.sqrt(float(np.dot(vx, vx)) * float(np.dot(vy, vy)))
    if denom <= eps:
        return 0.0
    return float(np.clip(np.dot(vx, vy) / denom, -1.0, 1.0))


def safe_spearmanr(x: np.ndarray, y: np.ndarray) -> float:
    """Numerically safe Spearman rank correlation."""
    xv = np.asarray(x, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    valid = np.isfinite(xv) & np.isfinite(yv)
    if int(np.sum(valid)) < 3:
        return float("nan")
    xv = xv[valid]
    yv = yv[valid]
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return 0.0
    corr, _ = stats.spearmanr(xv, yv)
    return float(corr) if np.isfinite(corr) else 0.0


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Unrescaled coefficient of determination `1 - MSE / Var(y_true)`."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = np.isfinite(yt) & np.isfinite(yp)
    if int(np.sum(valid)) < 2:
        return float("nan")
    yt = yt[valid]
    yp = yp[valid]
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(r2_score(yt, yp))


def benjamini_hochberg_fdr(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg adjusted q-values for a 1D array of p-values."""
    pvals = np.asarray(pvalues, dtype=np.float64)
    pvals = np.where(np.isfinite(pvals), np.clip(pvals, 0.0, 1.0), 1.0)
    n = pvals.size
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    q_ranked = ranked * (n / ranks)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    qvals = np.empty_like(q_ranked)
    qvals[order] = q_ranked
    return qvals


def compute_differential_expression(
    pert_log: np.ndarray,
    ctrl_log: np.ndarray,
    fdr_alpha: float = 0.05,
    min_abs_lfc: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Vectorized Welch two-sample t-test + Benjamini–Hochberg FDR across all 15,012 genes."""
    pert = np.asarray(pert_log, dtype=np.float64)
    ctrl = np.asarray(ctrl_log, dtype=np.float64)
    n1, n_genes = pert.shape[0], pert.shape[1]
    n2 = ctrl.shape[0]

    mean_pert = np.mean(pert, axis=0) if n1 > 0 else np.zeros(n_genes, dtype=np.float64)
    mean_ctrl = np.mean(ctrl, axis=0) if n2 > 0 else np.zeros(n_genes, dtype=np.float64)
    delta = mean_pert - mean_ctrl

    if n1 < 2 or n2 < 2:
        pvals = np.ones(n_genes, dtype=np.float64)
        return {
            "mean_pert": mean_pert,
            "mean_ctrl": mean_ctrl,
            "delta": delta,
            "t_stat": delta.copy(),
            "pvals": pvals,
            "qvals": pvals.copy(),
            "de_score": np.abs(delta),
            "is_sig": np.zeros(n_genes, dtype=bool),
        }

    var1 = np.var(pert, axis=0, ddof=1)
    var2 = np.var(ctrl, axis=0, ddof=1)
    se2 = (var1 / n1) + (var2 / n2)
    nonzero_var = se2 > 1e-16

    t_stat = np.zeros(n_genes, dtype=np.float64)
    df = np.full(n_genes, max(1.0, float(n1 + n2 - 2)), dtype=np.float64)
    if np.any(nonzero_var):
        se_valid = np.sqrt(se2[nonzero_var])
        t_stat[nonzero_var] = delta[nonzero_var] / se_valid
        num = se2[nonzero_var] ** 2
        den = ((var1[nonzero_var] / n1) ** 2) / max(1, n1 - 1) + (((var2[nonzero_var] / n2) ** 2) / max(1, n2 - 1))
        df[nonzero_var] = np.where(den > 1e-24, num / den, float(n1 + n2 - 2))

    pvals = np.ones(n_genes, dtype=np.float64)
    if np.any(nonzero_var):
        pvals[nonzero_var] = 2.0 * stats.t.sf(np.abs(t_stat[nonzero_var]), df[nonzero_var])
    pvals = np.clip(pvals, 1e-300, 1.0)
    qvals = benjamini_hochberg_fdr(pvals)
    de_score = -np.log10(pvals) + 1e-4 * np.abs(t_stat)
    is_sig = (qvals < fdr_alpha) & (np.abs(delta) >= min_abs_lfc)

    return {
        "mean_pert": mean_pert,
        "mean_ctrl": mean_ctrl,
        "delta": delta,
        "t_stat": t_stat,
        "pvals": pvals,
        "qvals": qvals,
        "de_score": de_score,
        "is_sig": is_sig,
    }


def compute_per_perturbation_pds(
    delta_true_list: Sequence[np.ndarray],
    delta_pred_list: Sequence[np.ndarray],
) -> List[float]:
    """Perturbation Discrimination Score `PDS_i = 1 - rank_i / (P - 1)` on cosine distance."""
    p = len(delta_true_list)
    if p < 2 or len(delta_pred_list) != p:
        return [float("nan")] * p
    dt = np.vstack([np.asarray(v, dtype=np.float64).ravel() for v in delta_true_list])
    dp = np.vstack([np.asarray(v, dtype=np.float64).ravel() for v in delta_pred_list])
    dt_norm = np.linalg.norm(dt, axis=1, keepdims=True)
    dp_norm = np.linalg.norm(dp, axis=1, keepdims=True)
    dt_u = np.where(dt_norm > 1e-12, dt / np.maximum(dt_norm, 1e-12), 0.0)
    dp_u = np.where(dp_norm > 1e-12, dp / np.maximum(dp_norm, 1e-12), 0.0)
    cos_dist = 1.0 - (dp_u @ dt_u.T)
    scores: List[float] = []
    for i in range(p):
        td = cos_dist[i, i]
        strictly_closer = int(np.sum(cos_dist[i] < td - 1e-12))
        ties = int(np.sum(np.abs(cos_dist[i] - td) <= 1e-12)) - 1
        rank = float(strictly_closer) + 0.5 * float(max(0, ties))
        scores.append(1.0 - rank / float(p - 1))
    return scores


def evaluate_split_metrics_with_cached_gt(
    true_de: Dict[str, np.ndarray],
    true_rank_idx: np.ndarray,
    top2000_hvg: np.ndarray,
    n_obs_pert: int,
    obs_c_log: np.ndarray,
    pred_p_log: np.ndarray,
    pred_c_log: np.ndarray,
) -> Dict[str, float]:
    """Compute all pseudobulk correlation, R², and DE metrics for a single `(perturbation, lineage)` split."""
    pred_de = compute_differential_expression(pred_p_log, pred_c_log, fdr_alpha=0.05)

    mu_true = true_de["mean_pert"]
    delta_true = true_de["delta"]
    delta_pred = pred_de["delta"]
    mu_pred_anchored = true_de["mean_ctrl"] + delta_pred
    n_genes = mu_true.size

    pred_rank_idx = np.argsort(-pred_de["de_score"])
    top20 = true_rank_idx[: min(20, n_genes)]
    top50 = true_rank_idx[: min(50, n_genes)]
    top100 = true_rank_idx[: min(100, n_genes)]

    def _overlap_at_n(n: int) -> float:
        k = min(n, n_genes)
        if k == 0:
            return float("nan")
        return float(len(set(true_rank_idx[:k].tolist()) & set(pred_rank_idx[:k].tolist()))) / float(k)

    sig_true = true_de["is_sig"]
    sig_pred = pred_de["is_sig"]
    n_sig_true = int(np.sum(sig_true))

    deg_eval_mask = sig_true if n_sig_true >= 5 else np.isin(np.arange(n_genes), top50)
    shared_sig = sig_true & sig_pred
    dir_mask = shared_sig if int(np.sum(shared_sig)) >= 3 else deg_eval_mask
    nonzero_dir = dir_mask & (np.abs(delta_true) > 1e-8)
    de_direction_match = (
        float(np.mean(np.sign(delta_true[nonzero_dir]) == np.sign(delta_pred[nonzero_dir])))
        if np.any(nonzero_dir)
        else float("nan")
    )

    if 0 < n_sig_true < n_genes:
        de_pr_auc = float(average_precision_score(sig_true.astype(int), pred_de["de_score"]))
    else:
        pseudo_labels = np.zeros(n_genes, dtype=int)
        pseudo_labels[top50] = 1
        de_pr_auc = float(average_precision_score(pseudo_labels, pred_de["de_score"]))

    return {
        "n_obs_pert_cells": int(n_obs_pert),
        "n_obs_ctrl_cells": int(obs_c_log.shape[0]),
        "pearson_r_top2000_hvg": safe_pearsonr(mu_true[top2000_hvg], mu_pred_anchored[top2000_hvg]),
        "pearson_delta_all": safe_pearsonr(delta_true, delta_pred),
        "pearson_delta_top2000_hvg": safe_pearsonr(delta_true[top2000_hvg], delta_pred[top2000_hvg]),
        "pearson_delta_top20_deg": safe_pearsonr(delta_true[top20], delta_pred[top20]),
        "pearson_delta_top50_deg": safe_pearsonr(delta_true[top50], delta_pred[top50]),
        "pearson_delta_top100_deg": safe_pearsonr(delta_true[top100], delta_pred[top100]),
        "r2_delta_top50_deg": safe_r2(delta_true[top50], delta_pred[top50]),
        "de_spearman_lfc": safe_spearmanr(delta_true[deg_eval_mask], delta_pred[deg_eval_mask]),
        "de_pr_auc": de_pr_auc,
        "de_overlap_at_50": _overlap_at_n(50),
        "de_direction_match": de_direction_match,
    }


# ==============================================================================
# CALIBRATED PERTURBATION METRICS (MILLER ET AL., NAT. BIOTECHNOL. 2026)
# ==============================================================================


def compute_calibrated_perturbation_metrics(
    y_true_by_pert: np.ndarray,
    y_pred_by_pert: np.ndarray,
    mu_ctrl: np.ndarray,
    vs_rest_t_by_pert: np.ndarray,
    top_k_deg: int = 100,
) -> Dict[str, Any]:
    """Compute calibrated perturbation metrics across `P` perturbations in one target cell type.

    Implements the three complementary metric families from the paper (following Miller et al., 2026):
      1. DEG-weighted error and variance explained (`wmse`, `wmse_skill`, `deg_weighted_r2`)
      2. Perturbation-centered DEG Pearson correlation (`r_delta_pert_degs`, after subtracting `mu_all`)
      3. Euclidean Nearest-Instance Retrieval (`nir`, 0.5 = chance, 1.0 = exact)
      4. `mean_calibrated_score = (0.5 * (deg_weighted_r2 + wmse_skill) + r_delta_pert_degs + nir) / 3`

    Parameters
    ----------
    y_true_by_pert : ndarray `(P, G)`
        Ground-truth perturbed pseudobulk means in target cell type `q`.
    y_pred_by_pert : ndarray `(P, G)`
        Predicted perturbed pseudobulk means in target cell type `q`.
    mu_ctrl : ndarray `(G,)`
        Unperturbed target control pseudobulk mean `mu_{q,0}`.
    vs_rest_t_by_pert : ndarray `(P, G)`
        Ground-truth leave-one-perturbation-out (vs-rest) Welch t-statistics.
    top_k_deg : int, default=100
        Number of top perturbation-specific DEGs (`D_100^vr`) for `r_delta_pert_degs`.
    """
    yt = np.asarray(y_true_by_pert, dtype=np.float64)
    yp = np.asarray(y_pred_by_pert, dtype=np.float64)
    mu0 = np.asarray(mu_ctrl, dtype=np.float64).ravel()
    t_vr = np.asarray(vs_rest_t_by_pert, dtype=np.float64)

    n_perts, n_genes = yt.shape
    mu_all = np.mean(yt, axis=0)
    k = min(int(top_k_deg), n_genes)

    # Pairwise Euclidean distances for NIR: dist[i, j] = ||y_pred[i] - y_true[j]||_2
    diff_ij = yp[:, None, :] - yt[None, :, :]
    l2_dist = np.linalg.norm(diff_ij, axis=2)

    per_pert: List[Dict[str, float]] = []
    for i in range(n_perts):
        w_raw = np.square(np.nan_to_num(t_vr[i], nan=0.0))
        w_sum = float(np.sum(w_raw))
        w = w_raw / w_sum if w_sum > 1e-12 else np.full(n_genes, 1.0 / max(1, n_genes), dtype=np.float64)

        wmse = float(np.sum(w * np.square(yp[i] - yt[i])))
        wmse_null = float(np.sum(w * np.square(mu_all - yt[i])))
        wmse_skill = 1.0 - (wmse / wmse_null) if wmse_null > 1e-12 else 0.0

        dt = yt[i] - mu0
        dp = yp[i] - mu0
        dt_wmean = float(np.sum(w * dt))
        ss_res = float(np.sum(w * np.square(dp - dt)))
        ss_tot = float(np.sum(w * np.square(dt - dt_wmean)))
        deg_weighted_r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

        top_idx = np.argsort(-np.abs(np.nan_to_num(t_vr[i], nan=0.0)))[:k]
        r_pert_degs = safe_pearsonr(yp[i, top_idx] - mu_all[top_idx], yt[i, top_idx] - mu_all[top_idx])

        if n_perts >= 2:
            d_self = l2_dist[i, i]
            strictly_further = int(np.sum(l2_dist[i] > d_self + 1e-12))
            ties = int(np.sum(np.abs(l2_dist[i] - d_self) <= 1e-12)) - 1
            nir = (float(strictly_further) + 0.5 * float(max(0, ties))) / float(n_perts - 1)
        else:
            nir = float("nan")

        deg_acc = 0.5 * (deg_weighted_r2 + wmse_skill)
        mcs = (deg_acc + r_pert_degs + nir) / 3.0 if np.isfinite(nir) else float("nan")
        per_pert.append(
            {
                "wmse": wmse,
                "wmse_skill": wmse_skill,
                "deg_weighted_r2": deg_weighted_r2,
                "r_delta_pert_degs": r_pert_degs,
                "nir": nir,
                "mean_calibrated_score": mcs,
            }
        )

    summary = {
        key: float(np.nanmean([row[key] for row in per_pert]))
        for key in ("wmse", "wmse_skill", "deg_weighted_r2", "r_delta_pert_degs", "nir", "mean_calibrated_score")
    }
    return {"per_perturbation": per_pert, "summary": summary}
