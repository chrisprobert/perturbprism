"""Standalone linear & subspace perturbation baselines (including Ahlmann-Eltze PCA+Ridge & Subspace).

Every model operates strictly on blind `(context, test_ctrl)` statistics inside `public.npz`
with **zero** access to ground-truth perturbed query cells (`private_gt`) and no external
training corpora.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
from sklearn.linear_model import RidgeCV

from perturbprism import (
    DEFAULT_CONFIG as DEFAULT_CALIBRATED_SUBSPACE_CONFIG,
    PerturbPrismConfig as CalibratedSubspaceConfig,
    compute_lopo_vs_rest_t as compute_blind_lopo_vs_rest_t,
    predict_from_bundle as predict_perturbprism,
)

predict_calibrated_subspace = predict_perturbprism


# ==============================================================================
# 1. SUBSPACE (`U*`): FROZEN CLOSED-FORM CROSS-CELL-TYPE SUBSPACE BASELINE
# ==============================================================================
@dataclass(frozen=True)
class SubspaceConfig:
    """Configuration for the `Subspace` baseline."""

    name: str = "subspace"
    # Step 1: Context weighting
    use_ctx_weights: bool = True
    min_ctx_pert_cells: float = 2.0
    ctx_sim_power: float = 2.0
    # Step 2: Split-half Spearman-Brown + t^4 Butterworth-Wiener residual gate
    use_splithalf_wiener: bool = True
    r_joint: int = 64
    t4_tau: float = 2.8
    # Step 3: Smooth rational basal expression gate
    use_basal_gate: bool = True
    downreg_cap: float = 1.2
    downreg_pseudo: float = 0.05
    upreg_pseudo: float = 0.02
    upreg_alpha: float = 0.10
    upreg_ratio: float = 5.0
    # Step 4: Query control manifold V_B projection
    use_query_manifold: bool = True
    r_query: int = 16
    lam_q_a: float = 0.35
    lam_q_b: float = 0.20
    # Step 5: Direct physical CRISPRi target knockdown
    use_crispri_kd: bool = True
    kd_mu_q_min: float = 0.04
    kd_t_neg_max: float = -1.5
    kd_t_abs_unmeasured: float = 0.5
    kd_factor: float = 0.88
    # Step 6: Scale-safe mean-offdiag shared-drift filter (P >= 3)
    use_shared_drift_filter: bool = True
    u2_c0: float = 0.25
    u2_eta_sh: float = 0.30
    # Step 7: Closed-form multiplicative repression (zero clipping bias, zero bisection)
    use_closed_form_realization: bool = True
    floor_frac_of_mu: float = 0.92


DEFAULT_SUBSPACE_CONFIG = SubspaceConfig()

# Stepwise cumulative ablation configurations (for Fig. 3A)
SUBSPACE_ABLATION_CONFIGS: Dict[str, SubspaceConfig] = {
    "ablate_step0_perturb_mean": SubspaceConfig(
        name="ablate_step0_perturb_mean",
        use_ctx_weights=False,
        use_splithalf_wiener=False,
        use_basal_gate=False,
        use_query_manifold=False,
        use_crispri_kd=False,
        use_shared_drift_filter=False,
        use_closed_form_realization=False,
    ),
    "ablate_step1_ctx_weighted": SubspaceConfig(
        name="ablate_step1_ctx_weighted",
        use_ctx_weights=True,
        use_splithalf_wiener=False,
        use_basal_gate=False,
        use_query_manifold=False,
        use_crispri_kd=False,
        use_shared_drift_filter=False,
        use_closed_form_realization=False,
    ),
    "ablate_step2_splithalf_wiener": SubspaceConfig(
        name="ablate_step2_splithalf_wiener",
        use_ctx_weights=True,
        use_splithalf_wiener=True,
        use_basal_gate=False,
        use_query_manifold=False,
        use_crispri_kd=False,
        use_shared_drift_filter=False,
        use_closed_form_realization=False,
    ),
    "ablate_step3_basal_vq_kd": SubspaceConfig(
        name="ablate_step3_basal_vq_kd",
        use_ctx_weights=True,
        use_splithalf_wiener=True,
        use_basal_gate=True,
        use_query_manifold=True,
        use_crispri_kd=True,
        use_shared_drift_filter=True,
        use_closed_form_realization=False,
    ),
    "ablate_step4_subspace_full": DEFAULT_SUBSPACE_CONFIG,
}


def orthonormalize_sign_preserving(mat: np.ndarray, max_cols: int) -> np.ndarray:
    """Return float64 column-orthonormal basis `(G, K)` preserving column signs."""
    raw = np.asarray(mat, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] == 0 or max_cols <= 0:
        return np.zeros((raw.shape[0], 0), dtype=np.float64)
    k = min(int(max_cols), raw.shape[1], raw.shape[0])
    q, r = np.linalg.qr(raw[:, :k], mode="reduced")
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    return q * signs[None, :]


def compute_context_weights(
    n_ctx_pert_by_ct: np.ndarray,
    mu_ctx_ctrl_by_ct: np.ndarray,
    mu_query_ctrl_q: np.ndarray,
    hvg_idx: np.ndarray,
    cfg: SubspaceConfig = DEFAULT_SUBSPACE_CONFIG,
) -> np.ndarray:
    """Blind similarity + `sqrt(n_pert)` context weights `(P, C)` over valid strata (`n_p >= 2`)."""
    n_p = np.asarray(n_ctx_pert_by_ct, dtype=np.float64)
    n_perts, n_ct = n_p.shape
    if n_ct == 1:
        return np.ones((n_perts, 1), dtype=np.float64)

    valid = n_p >= cfg.min_ctx_pert_cells
    base_w = np.where(valid, np.sqrt(np.maximum(n_p, 0.0)), 0.0)

    q_sub = np.asarray(mu_query_ctrl_q, dtype=np.float64)[hvg_idx]
    c_sub = np.asarray(mu_ctx_ctrl_by_ct, dtype=np.float64)[:, hvg_idx]
    q_norm = max(float(np.linalg.norm(q_sub)), 1e-12)
    c_norms = np.maximum(np.linalg.norm(c_sub, axis=1), 1e-12)
    cos = (c_sub @ q_sub) / (c_norms * q_norm)
    sims = np.maximum(0.0, cos) ** cfg.ctx_sim_power

    n_valid = np.sum(valid, axis=1, keepdims=True)
    weights = np.where(n_valid >= 2, base_w * sims[None, :], base_w)

    row_sums = np.sum(weights, axis=1, keepdims=True)
    zero_rows = row_sums[:, 0] <= 1e-8
    if np.any(zero_rows):
        fb = np.where(n_p[zero_rows] >= 1.0, 1.0, 0.0)
        fb = np.where(np.sum(fb, axis=1, keepdims=True) <= 1e-8, 1.0, fb)
        weights[zero_rows] = fb
        row_sums = np.sum(weights, axis=1, keepdims=True)
    return weights / np.maximum(row_sums, 1e-12)


def denoise_splithalf_wiener(
    delta_full: np.ndarray,
    delta_h1: np.ndarray,
    delta_h2: np.ndarray,
    t_full: np.ndarray,
    v_joint_r: np.ndarray,
    cfg: SubspaceConfig = DEFAULT_SUBSPACE_CONFIG,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthogonal split-half Spearman–Brown (`beta = 2r_+/(1+r_+)`) + `t^4` Butterworth–Wiener denoiser."""
    eps = 1e-12
    if v_joint_r.shape[1] > 0:
        u_full = delta_full @ v_joint_r
        u_h1 = delta_h1 @ v_joint_r
        u_h2 = delta_h2 @ v_joint_r
        sub_full = u_full @ v_joint_r.T
        res_full = delta_full - sub_full
        res_h1 = delta_h1 - (u_h1 @ v_joint_r.T)
        res_h2 = delta_h2 - (u_h2 @ v_joint_r.T)

        denom_sub = 0.5 * (np.sum(u_h1 * u_h1, axis=1) + np.sum(u_h2 * u_h2, axis=1)) + eps
        r_sub = np.clip(np.sum(u_h1 * u_h2, axis=1) / denom_sub, 0.0, 1.0)
        beta_sub = (2.0 * r_sub) / (1.0 + r_sub)
    else:
        sub_full = np.zeros_like(delta_full)
        res_full = delta_full
        res_h1 = delta_h1
        res_h2 = delta_h2
        beta_sub = np.zeros(delta_full.shape[0], dtype=np.float64)

    denom_res = 0.5 * (np.sum(res_h1 * res_h1, axis=1) + np.sum(res_h2 * res_h2, axis=1)) + eps
    r_res = np.clip(np.sum(res_h1 * res_h2, axis=1) / denom_res, 0.0, 1.0)
    beta_res = (2.0 * r_res) / (1.0 + r_res)

    b2 = (beta_res * beta_res)[:, None]
    t4 = (t_full * t_full) ** 2
    w_res = b2 + (1.0 - b2) * (t4 / (t4 + (cfg.t4_tau ** 4)))
    denoised = beta_sub[:, None] * sub_full + w_res * res_full
    return denoised, beta_sub, beta_res


def realize_closed_form_multiplicative(
    desired_tensor: np.ndarray,
    mu_query_ctrl: np.ndarray,
    *,
    floor_frac_of_mu: float = 0.92,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form multiplicative repression: `x_i * (1 + d_g / mu_{q,g}) >= 0.08 x_i >= 0` (0 clip bias)."""
    eta = float(floor_frac_of_mu)
    mu_q_b = np.broadcast_to(mu_query_ctrl, desired_tensor.shape)
    target = np.maximum(desired_tensor, -eta * mu_q_b)
    neg_mask = (desired_tensor < -1e-6) & (mu_q_b > 1e-5)

    d_cell = np.where(neg_mask, target, desired_tensor)
    d_cell = np.where((desired_tensor < 0.0) & (mu_q_b <= 1e-5), 0.0, d_cell).astype(np.float32)
    b_slope = np.where(
        neg_mask,
        np.clip(target / np.maximum(mu_q_b, 1e-6), -eta, 0.0),
        0.0,
    ).astype(np.float32)
    return d_cell, b_slope


def predict_subspace(
    pub_dict: Mapping[str, Any],
    config: SubspaceConfig = DEFAULT_SUBSPACE_CONFIG,
) -> Dict[str, Any]:
    """Fit and predict closed-form `Subspace` (or ablation config) strictly from blind `public.npz`."""
    target_genes = [str(g) for g in pub_dict["target_genes"].tolist()]
    non_ctrl_perts = [str(p) for p in pub_dict["non_ctrl_perts"].tolist()]
    query_strata = [str(q) for q in pub_dict["query_strata"].tolist()]

    n_genes = len(target_genes)
    n_perts = len(non_ctrl_perts)
    n_q = len(query_strata)

    if not config.use_ctx_weights:
        return predict_perturb_mean(pub_dict)

    gene_to_idx = {g.upper(): i for i, g in enumerate(target_genes)}
    pert_direct_idx = [gene_to_idx.get(str(p).strip().upper()) for p in non_ctrl_perts]

    n_ctx_pert_by_ct = np.asarray(pub_dict["n_ctx_pert_by_ct"], dtype=np.float64)
    mu_ctx_ctrl_by_ct = np.asarray(pub_dict["mu_ctx_ctrl_by_ct"], dtype=np.float64)
    delta_ctx_by_ct = np.asarray(pub_dict["delta_ctx_by_ct"], dtype=np.float64)
    se_ctx_by_ct = np.asarray(pub_dict["se_ctx_by_ct"], dtype=np.float64)
    mu_query_ctrl = np.asarray(pub_dict["mu_query_ctrl"], dtype=np.float64)
    delta_half1 = np.asarray(pub_dict["delta_half1"], dtype=np.float64)
    delta_half2 = np.asarray(pub_dict["delta_half2"], dtype=np.float64)
    blind_hvg_idx = np.asarray(pub_dict["blind_top2000_hvg_idx"], dtype=np.int32)
    hvg = blind_hvg_idx if blind_hvg_idx.size >= 10 else np.arange(n_genes, dtype=np.int32)
    n_ct = mu_ctx_ctrl_by_ct.shape[0]

    v_joint_r = orthonormalize_sign_preserving(pub_dict["V_joint_128"], config.r_joint)
    vq_dedicated = np.asarray(pub_dict["V_query_has_dedicated_basis"], dtype=bool)
    v_query_bases: List[np.ndarray] = []
    for q_idx in range(n_q):
        if not config.use_query_manifold or config.r_query <= 0:
            v_query_bases.append(np.zeros((n_genes, 0), dtype=np.float64))
        elif vq_dedicated[q_idx] and f"V_query_64_{q_idx}" in pub_dict:
            v_query_bases.append(orthonormalize_sign_preserving(pub_dict[f"V_query_64_{q_idx}"], config.r_query))
        else:
            v_query_bases.append(v_joint_r[:, : min(config.r_query, v_joint_r.shape[1])])

    desired_tensor = np.zeros((n_perts, n_q, n_genes), dtype=np.float64)
    beta_sub_vals: List[float] = []
    beta_res_vals: List[float] = []
    n_kd_applied = 0

    for q_idx in range(n_q):
        mu_q = mu_query_ctrl[q_idx]
        mu_q_row = mu_q[None, :]

        if n_ct == 1:
            mu_c = np.broadcast_to(mu_ctx_ctrl_by_ct[0:1, :], (n_perts, n_genes))
            delta_c = delta_ctx_by_ct[:, 0, :]
            var_c = se_ctx_by_ct[:, 0, :] ** 2
            d_h1 = delta_half1[:, 0, :]
            d_h2 = delta_half2[:, 0, :]
        else:
            w_norm = compute_context_weights(n_ctx_pert_by_ct, mu_ctx_ctrl_by_ct, mu_q, hvg, config)
            mu_c = w_norm @ mu_ctx_ctrl_by_ct
            delta_c = np.einsum("pc,pcg->pg", w_norm, delta_ctx_by_ct)
            var_c = np.einsum("pc,pcg->pg", w_norm ** 2, se_ctx_by_ct ** 2)
            d_h1 = np.einsum("pc,pcg->pg", w_norm, delta_half1)
            d_h2 = np.einsum("pc,pcg->pg", w_norm, delta_half2)
        t_c = np.where(var_c > 1e-14, delta_c / np.sqrt(np.maximum(var_c, 1e-14)), 0.0)

        if config.use_splithalf_wiener:
            denoised_c, b_sub, b_res = denoise_splithalf_wiener(delta_c, d_h1, d_h2, t_c, v_joint_r, config)
            beta_sub_vals.extend(b_sub.tolist())
            beta_res_vals.extend(b_res.tolist())
        else:
            denoised_c = delta_c.copy()

        if config.use_basal_gate:
            ratio_down = np.minimum(config.downreg_cap, (mu_q_row + config.downreg_pseudo) / (mu_c + config.downreg_pseudo))
            scale_up = (mu_q_row + config.upreg_pseudo) / (
                mu_q_row + config.upreg_pseudo + config.upreg_alpha * np.maximum(mu_c - config.upreg_ratio * mu_q_row, 0.0)
            )
            basal_gated = np.where(denoised_c < 0.0, denoised_c * ratio_down, denoised_c * scale_up)
        else:
            basal_gated = denoised_c.copy()

        v_q = v_query_bases[q_idx]
        if config.use_query_manifold and vq_dedicated[q_idx] and v_q.shape[1] > 0:
            mq_h = mu_q[hvg] - np.mean(mu_q[hvg])
            mq_norm = max(float(np.linalg.norm(mq_h)), 1e-12)
            mc_h = mu_c[:, hvg] - np.mean(mu_c[:, hvg], axis=1, keepdims=True)
            mc_norms = np.maximum(np.linalg.norm(mc_h, axis=1), 1e-12)
            r_ctrl_hvg = np.clip((mc_h @ mq_h) / (mc_norms * mq_norm), 0.0, 1.0)
            lam_q = np.clip(config.lam_q_a - config.lam_q_b * (r_ctrl_hvg ** 2), 0.0, 1.0)[:, None]
            q_proj = (basal_gated @ v_q) @ v_q.T
            d_combined = (1.0 - lam_q) * basal_gated + lam_q * q_proj
        else:
            d_combined = basal_gated.copy()

        if config.use_crispri_kd:
            for p_idx, direct_idx in enumerate(pert_direct_idx):
                if direct_idx is not None and mu_q[direct_idx] > config.kd_mu_q_min:
                    if t_c[p_idx, direct_idx] <= config.kd_t_neg_max or abs(t_c[p_idx, direct_idx]) < config.kd_t_abs_unmeasured:
                        d_combined[p_idx, direct_idx] = -config.kd_factor * float(mu_q[direct_idx])
                        n_kd_applied += 1

        if config.use_closed_form_realization or config.use_basal_gate:
            desired_tensor[:, q_idx, :] = np.maximum(d_combined, -config.floor_frac_of_mu * mu_q_row)
        else:
            desired_tensor[:, q_idx, :] = d_combined

    mean_offdiag = 0.0
    alpha_sh = 0.0
    if config.use_shared_drift_filter and config.u2_eta_sh > 0.0 and n_perts >= 3:
        pooled_pred = np.mean(desired_tensor, axis=1)
        p_norms = np.maximum(np.linalg.norm(pooled_pred, axis=1, keepdims=True), 1e-12)
        u_pred = pooled_pred / p_norms
        cos_mat = u_pred @ u_pred.T
        mean_offdiag = float((np.sum(cos_mat) - n_perts) / (n_perts * (n_perts - 1)))
        if mean_offdiag > config.u2_c0:
            excess = float(np.clip((mean_offdiag - config.u2_c0) / max(1e-6, 1.0 - config.u2_c0), 0.0, 1.0))
            alpha_sh = float(config.u2_eta_sh) * excess
            shared_q = np.mean(desired_tensor, axis=0, keepdims=True)
            desired_tensor = np.maximum(
                desired_tensor - alpha_sh * shared_q,
                -config.floor_frac_of_mu * mu_query_ctrl[None, :, :],
            )

    if config.use_closed_form_realization:
        d_cell, b_slope = realize_closed_form_multiplicative(
            desired_tensor,
            mu_query_ctrl[None, :, :],
            floor_frac_of_mu=config.floor_frac_of_mu,
        )
    else:
        d_cell = desired_tensor.astype(np.float32)
        b_slope = np.zeros_like(d_cell, dtype=np.float32)

    return {
        "target_genes": target_genes,
        "non_ctrl_perts": non_ctrl_perts,
        "query_strata": query_strata,
        "delta_cell_shift": d_cell,
        "desired_pseudobulk_delta": desired_tensor.astype(np.float32),
        "cell_basal_slope": b_slope,
        "diagnostics": {
            "config": asdict(config),
            "mean_beta_sub": round(float(np.mean(beta_sub_vals)), 4) if beta_sub_vals else 0.0,
            "mean_beta_res": round(float(np.mean(beta_res_vals)), 4) if beta_res_vals else 0.0,
            "n_crispri_kd_applied": int(n_kd_applied),
            "mean_offdiag_cos": round(mean_offdiag, 4),
            "u2_alpha_sh": round(alpha_sh, 4),
        },
    }


# ==============================================================================
# 2. PUBLISHED & CLASSICAL LINEAR BASELINES
# ==============================================================================
def predict_zero_ctrl(pub_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Unperturbed Control (`ZeroShift` floor): `X_hat_B = X_B^ctrl` (`delta = 0`)."""
    target_genes = [str(g) for g in pub_dict["target_genes"].tolist()]
    non_ctrl_perts = [str(p) for p in pub_dict["non_ctrl_perts"].tolist()]
    query_strata = [str(q) for q in pub_dict["query_strata"].tolist()]
    zeros = np.zeros((len(non_ctrl_perts), len(query_strata), len(target_genes)), dtype=np.float32)
    return {
        "target_genes": target_genes,
        "non_ctrl_perts": non_ctrl_perts,
        "query_strata": query_strata,
        "delta_cell_shift": zeros,
        "desired_pseudobulk_delta": zeros,
        "diagnostics": {"method": "zero_ctrl"},
    }


def predict_perturb_mean(pub_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """PerturbMean (`STATE 2025` / `Stack 2026`): `max(0, X_B^ctrl + delta_ctx_pooled)`."""
    target_genes = [str(g) for g in pub_dict["target_genes"].tolist()]
    non_ctrl_perts = [str(p) for p in pub_dict["non_ctrl_perts"].tolist()]
    query_strata = [str(q) for q in pub_dict["query_strata"].tolist()]
    d_pool = np.asarray(pub_dict["delta_ctx_pooled"], dtype=np.float32)
    d_3d = np.broadcast_to(d_pool[:, None, :], (len(non_ctrl_perts), len(query_strata), len(target_genes))).copy()
    return {
        "target_genes": target_genes,
        "non_ctrl_perts": non_ctrl_perts,
        "query_strata": query_strata,
        "delta_cell_shift": d_3d,
        "desired_pseudobulk_delta": d_3d,
        "diagnostics": {"method": "perturb_mean"},
    }


def predict_nearest_celltype(pub_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Same / Nearest Prompt Cell-Type Shift by HVG-2,000 control centroid cosine similarity."""
    target_genes = [str(g) for g in pub_dict["target_genes"].tolist()]
    non_ctrl_perts = [str(p) for p in pub_dict["non_ctrl_perts"].tolist()]
    query_strata = [str(q) for q in pub_dict["query_strata"].tolist()]
    ctx_cts = [str(c) for c in pub_dict["ctx_cell_types"].tolist()]

    n_perts, n_q, n_genes = len(non_ctrl_perts), len(query_strata), len(target_genes)
    n_c_ctrl = np.asarray(pub_dict["n_ctx_ctrl_by_ct"], dtype=np.int32)
    n_c_pert = np.asarray(pub_dict["n_ctx_pert_by_ct"], dtype=np.int32)
    mu_c_ctrl = np.asarray(pub_dict["mu_ctx_ctrl_by_ct"], dtype=np.float64)
    delta_c = np.asarray(pub_dict["delta_ctx_by_ct"], dtype=np.float64)
    delta_pool = np.asarray(pub_dict["delta_ctx_pooled"], dtype=np.float64)
    mu_q_ctrl = np.asarray(pub_dict["mu_query_ctrl"], dtype=np.float64)
    hvg = np.asarray(pub_dict["blind_top2000_hvg_idx"], dtype=np.int32)

    valid_ctrl_cts = [ci for ci in range(len(ctx_cts)) if n_c_ctrl[ci] >= 3]
    d_out = np.zeros((n_perts, n_q, n_genes), dtype=np.float32)

    for p_idx in range(n_perts):
        avail_cts = [ci for ci in valid_ctrl_cts if n_c_pert[p_idx, ci] >= 3]
        for q_idx, q_name in enumerate(query_strata):
            if not avail_cts:
                d_out[p_idx, q_idx] = delta_pool[p_idx].astype(np.float32)
                continue
            same_matches = [ci for ci in avail_cts if ctx_cts[ci].lower() == q_name.lower()]
            if same_matches:
                chosen_ci = same_matches[0]
            else:
                qv = mu_q_ctrl[q_idx, hvg]
                qn = max(float(np.linalg.norm(qv)), 1e-12)
                chosen_ci = max(
                    avail_cts,
                    key=lambda ci: float(np.dot(qv, mu_c_ctrl[ci, hvg]) / (qn * max(float(np.linalg.norm(mu_c_ctrl[ci, hvg])), 1e-12))),
                )
            d_out[p_idx, q_idx] = delta_c[p_idx, chosen_ci].astype(np.float32)

    return {
        "target_genes": target_genes,
        "non_ctrl_perts": non_ctrl_perts,
        "query_strata": query_strata,
        "delta_cell_shift": d_out,
        "desired_pseudobulk_delta": d_out,
        "diagnostics": {"method": "nearest_celltype"},
    }


def _r_prcomp_scores(mat: np.ndarray, pca_dim: int = 10) -> np.ndarray:
    """Exact NumPy equivalent of R `prcomp_irlba(mat, n = pca_dim, center = TRUE, scale. = FALSE)$x`."""
    m = np.asarray(mat, dtype=np.float64)
    n_obs, n_vars = m.shape
    k = min(int(pca_dim), n_obs - 1, n_vars - 1)
    if k <= 0:
        return np.zeros((n_obs, 0), dtype=np.float64)
    m_centered = m - np.mean(m, axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(m_centered, full_matrices=False)
    return u[:, :k] * s[None, :k]


def _ahlmann_solve_y_axb(
    y_mat: np.ndarray,
    a_mat: np.ndarray,
    b_mat: Optional[np.ndarray] = None,
    *,
    a_ridge: float = 0.1,
    b_ridge: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Verbatim translation of `solve_y_axb` from Ahlmann-Eltze, Huber & Anders (Nature Methods, 2025)."""
    y = np.asarray(y_mat, dtype=np.float64)
    a = np.asarray(a_mat, dtype=np.float64)
    center = np.mean(y, axis=1)
    y_c = y - center[:, None]

    k_a = a.shape[1]
    if k_a == 0:
        if b_mat is not None:
            return np.zeros((0, b_mat.shape[0]), dtype=np.float64), center
        return np.zeros((0, y.shape[1]), dtype=np.float64), center

    gram_a = (a.T @ a) + float(a_ridge) * np.eye(k_a, dtype=np.float64)
    left = np.linalg.solve(gram_a, a.T @ y_c)

    if b_mat is not None:
        b = np.asarray(b_mat, dtype=np.float64)
        k_b = b.shape[0]
        if k_b == 0:
            return np.zeros((k_a, 0), dtype=np.float64), center
        gram_b = (b @ b.T) + float(b_ridge) * np.eye(k_b, dtype=np.float64)
        k_coef = np.linalg.solve(gram_b.T, b @ left.T).T
        return np.nan_to_num(k_coef, nan=0.0), center

    return np.nan_to_num(left, nan=0.0), center


def predict_pca_ridge(
    pub_dict: Mapping[str, Any],
    *,
    pca_dim: int = 10,
    ridge_penalty: float = 0.1,
) -> Dict[str, Any]:
    """Verbatim PCA + Ridge baseline of Ahlmann-Eltze, Huber & Anders (Nature Methods, 2025).

    Reconstructs the exact `(G, P_conds)` condition pseudobulks and `(G, M_train)` `(condition, prompt_ct)`
    training pseudobulks from `public.npz` sufficient statistics (`pca_dim = 10`, `ridge_penalty = 0.1`),
    solves `Y = G W P + c` via `solve_y_axb`, and applies `max(0, X_B^ctrl + delta_hat_p)`.
    """
    target_genes = [str(g) for g in pub_dict["target_genes"].tolist()]
    non_ctrl_perts = [str(p) for p in pub_dict["non_ctrl_perts"].tolist()]
    query_strata = [str(q) for q in pub_dict["query_strata"].tolist()]
    ctx_cts = [str(c) for c in pub_dict["ctx_cell_types"].tolist()]

    n_perts, n_q, n_genes = len(non_ctrl_perts), len(query_strata), len(target_genes)
    mu_pool_ctrl = np.asarray(pub_dict["mu_ctx_ctrl_pooled"], dtype=np.float64)
    delta_pool = np.asarray(pub_dict["delta_ctx_pooled"], dtype=np.float64)
    n_c_ctrl = np.asarray(pub_dict["n_ctx_ctrl_by_ct"], dtype=np.int32)
    n_c_pert = np.asarray(pub_dict["n_ctx_pert_by_ct"], dtype=np.int32)
    mu_c_ctrl = np.asarray(pub_dict["mu_ctx_ctrl_by_ct"], dtype=np.float64)
    delta_c = np.asarray(pub_dict["delta_ctx_by_ct"], dtype=np.float64)

    # Condition-level pseudobulks (col 0 = ctrl, cols 1..P = perturbations with >=1 cell)
    cond_cols: List[np.ndarray] = [mu_pool_ctrl]
    valid_pert_to_cond_idx: Dict[int, int] = {}
    for p_idx in range(n_perts):
        if int(np.sum(n_c_pert[p_idx])) >= 1:
            valid_pert_to_cond_idx[p_idx] = len(cond_cols)
            cond_cols.append(mu_pool_ctrl + delta_pool[p_idx])
    x_cond_psce = np.column_stack(cond_cols)  # (G, P_conds)

    # (prompt_ct, condition) pseudobulks X_train and shifts Y_train = X_train - baseline_ct
    x_train_cols: List[np.ndarray] = []
    y_train_cols: List[np.ndarray] = []
    train_cond_indices: List[int] = []
    for c_idx in range(len(ctx_cts)):
        base_s = mu_c_ctrl[c_idx] if n_c_ctrl[c_idx] >= 1 else mu_pool_ctrl
        if n_c_ctrl[c_idx] >= 1:
            x_train_cols.append(base_s)
            y_train_cols.append(np.zeros(n_genes, dtype=np.float64))
            train_cond_indices.append(0)
        for p_idx in range(n_perts):
            if p_idx in valid_pert_to_cond_idx and n_c_pert[p_idx, c_idx] >= 1:
                col_x = base_s + delta_c[p_idx, c_idx]
                x_train_cols.append(col_x)
                y_train_cols.append(col_x - base_s)
                train_cond_indices.append(valid_pert_to_cond_idx[p_idx])

    x_train = np.column_stack(x_train_cols)
    y_train = np.column_stack(y_train_cols)

    a_mat = _r_prcomp_scores(x_train, pca_dim=pca_dim)
    b_cond = _r_prcomp_scores(x_cond_psce.T, pca_dim=pca_dim).T
    b_train = b_cond[:, train_cond_indices]

    k_coef, center = _ahlmann_solve_y_axb(y_train, a_mat, b_train, a_ridge=ridge_penalty, b_ridge=ridge_penalty)
    delta_all = (a_mat @ k_coef @ b_cond) + center[:, None]  # (G, P_conds)

    d_out = np.zeros((n_perts, n_q, n_genes), dtype=np.float32)
    for p_idx in range(n_perts):
        if p_idx in valid_pert_to_cond_idx:
            dp = delta_all[:, valid_pert_to_cond_idx[p_idx]].astype(np.float32)
            d_out[p_idx, :, :] = dp[None, :]

    return {
        "target_genes": target_genes,
        "non_ctrl_perts": non_ctrl_perts,
        "query_strata": query_strata,
        "delta_cell_shift": d_out,
        "desired_pseudobulk_delta": d_out,
        "diagnostics": {
            "method": "pca_ridge",
            "pca_dim": int(pca_dim),
            "eff_k_gene": int(a_mat.shape[1]),
            "eff_k_pert": int(b_cond.shape[0]),
            "ridge_penalty": float(ridge_penalty),
        },
    }


def predict_linear_ridge_transfer(
    pub_dict: Mapping[str, Any],
    *,
    n_modules: int = 64,
) -> Dict[str, Any]:
    """Cross-validated `RidgeCV` gene-regulatory module transfer learned on `(context, test_ctrl)`."""
    target_genes = [str(g) for g in pub_dict["target_genes"].tolist()]
    non_ctrl_perts = [str(p) for p in pub_dict["non_ctrl_perts"].tolist()]
    query_strata = [str(q) for q in pub_dict["query_strata"].tolist()]
    ctx_cts = [str(c) for c in pub_dict["ctx_cell_types"].tolist()]

    n_perts, n_q, n_genes = len(non_ctrl_perts), len(query_strata), len(target_genes)
    v_j128 = np.asarray(pub_dict["V_joint_128"], dtype=np.float32)
    eff_k = min(int(n_modules), v_j128.shape[1])
    v_k = v_j128[:, :eff_k]

    global_mean = np.asarray(pub_dict["global_mean_joint"], dtype=np.float32)
    n_c_ctrl = np.asarray(pub_dict["n_ctx_ctrl_by_ct"], dtype=np.int32)
    n_c_pert = np.asarray(pub_dict["n_ctx_pert_by_ct"], dtype=np.int32)
    mu_c_ctrl = np.asarray(pub_dict["mu_ctx_ctrl_by_ct"], dtype=np.float32)
    delta_c = np.asarray(pub_dict["delta_ctx_by_ct"], dtype=np.float32)
    mu_pool_ctrl = np.asarray(pub_dict["mu_ctx_ctrl_pooled"], dtype=np.float32)
    delta_pool = np.asarray(pub_dict["delta_ctx_pooled"], dtype=np.float32)
    mu_q_ctrl = np.asarray(pub_dict["mu_query_ctrl"], dtype=np.float32)

    valid_cts = [ci for ci in range(len(ctx_cts)) if n_c_ctrl[ci] >= 3]
    pair_deltas: Dict[Tuple[int, int], np.ndarray] = {}
    for p_idx in range(n_perts):
        for ci in valid_cts:
            if n_c_pert[p_idx, ci] >= 3:
                pair_deltas[(p_idx, ci)] = delta_c[p_idx, ci]

    d_out = np.zeros((n_perts, n_q, n_genes), dtype=np.float32)
    alphas = np.logspace(-1, 4, 16)

    if len(valid_cts) >= 2 and len(pair_deltas) >= 4:
        x_feats: List[np.ndarray] = []
        y_res_mod: List[np.ndarray] = []
        loo_records: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        for (p_idx, ci), target_delta in pair_deltas.items():
            other = [pair_deltas[(p_idx, oc)] for oc in valid_cts if oc != ci and (p_idx, oc) in pair_deltas]
            if not other:
                continue
            bar_loo = np.mean(other, axis=0)
            u_p = bar_loo @ v_k
            z_s = (mu_c_ctrl[ci] - global_mean) @ v_k
            x_feats.append(np.concatenate([u_p, z_s, z_s * u_p], axis=0))
            y_res_mod.append((target_delta - bar_loo) @ v_k)
            mu_other = np.mean([mu_c_ctrl[oc] for oc in valid_cts if oc != ci], axis=0)
            loo_records.append((bar_loo, mu_c_ctrl[ci], mu_other, target_delta))

        if len(x_feats) >= 4:
            ridge_mod = RidgeCV(alphas=alphas)
            ridge_mod.fit(np.vstack(x_feats), np.vstack(y_res_mod))
            pred_res_in = ridge_mod.predict(np.vstack(x_feats))

            gate_x: List[np.ndarray] = []
            gate_y: List[np.ndarray] = []
            for idx_r, (bar_loo, mu_s, mu_other, target_delta) in enumerate(loo_records):
                ratio_down = np.minimum(1.25, (mu_s + 0.05) / (mu_other + 0.05))
                basal_gated = np.where(bar_loo < 0.0, bar_loo * ratio_down, bar_loo)
                mod_recon = bar_loo + (pred_res_in[idx_r] @ v_k.T)
                gate_x.append(np.stack([bar_loo, basal_gated, mod_recon], axis=1))
                gate_y.append(target_delta)

            # Cap rows if P is huge so RidgeCV finishes in <0.5s
            stride = max(1, len(gate_x) // 64)
            ridge_gate = RidgeCV(alphas=np.logspace(-1, 3, 9), fit_intercept=False)
            ridge_gate.fit(np.vstack(gate_x[::stride]), np.concatenate(gate_y[::stride], axis=0))
            w_gate = np.asarray(ridge_gate.coef_, dtype=np.float32)

            mu_prompt_bal = np.mean([mu_c_ctrl[ci] for ci in valid_cts], axis=0)
            for p_idx in range(n_perts):
                avail = [pair_deltas[(p_idx, ci)] for ci in valid_cts if (p_idx, ci) in pair_deltas]
                bar_delta = np.mean(avail, axis=0) if avail else delta_pool[p_idx]
                u_p = bar_delta @ v_k
                for q_idx in range(n_q):
                    mu_q = mu_q_ctrl[q_idx]
                    z_q = (mu_q - global_mean) @ v_k
                    feat_q = np.concatenate([u_p, z_q, z_q * u_p], axis=0)[None, :]
                    res_q = ridge_mod.predict(feat_q)[0]
                    mod_recon_q = bar_delta + (res_q @ v_k.T)
                    ratio_down_q = np.minimum(1.25, (mu_q + 0.05) / (mu_prompt_bal + 0.05))
                    basal_gated_q = np.where(bar_delta < 0.0, bar_delta * ratio_down_q, bar_delta)
                    d_out[p_idx, q_idx] = (
                        w_gate[0] * bar_delta + w_gate[1] * basal_gated_q + w_gate[2] * mod_recon_q
                    ).astype(np.float32)

            return {
                "target_genes": target_genes,
                "non_ctrl_perts": non_ctrl_perts,
                "query_strata": query_strata,
                "delta_cell_shift": d_out,
                "desired_pseudobulk_delta": d_out,
                "diagnostics": {"method": "linear_ridge_transfer", "mode": "multi_context_loo_ridge"},
            }

    # Single-context fallback: split-half RidgeCV denoising + query module projection
    if "delta_pooled_half1" in pub_dict and "delta_pooled_half2" in pub_dict:
        dh1 = np.asarray(pub_dict["delta_pooled_half1"], dtype=np.float32)
        dh2 = np.asarray(pub_dict["delta_pooled_half2"], dtype=np.float32)
    else:
        dh1 = np.asarray(pub_dict["delta_half1"], dtype=np.float32)[:, 0, :]
        dh2 = np.asarray(pub_dict["delta_half2"], dtype=np.float32)[:, 0, :]

    bx: List[np.ndarray] = []
    by: List[np.ndarray] = []
    stride_s = max(1, n_perts // 64)
    for p_idx in range(0, n_perts, stride_s):
        if np.linalg.norm(dh1[p_idx]) > 1e-8 and np.linalg.norm(dh2[p_idx]) > 1e-8:
            bx.append(np.stack([dh1[p_idx], (dh1[p_idx] @ v_k) @ v_k.T], axis=1))
            by.append(dh2[p_idx])
    if bx:
        ridge_den = RidgeCV(alphas=np.logspace(-1, 3, 9), fit_intercept=False)
        ridge_den.fit(np.vstack(bx), np.concatenate(by, axis=0))
        w_den = np.asarray(ridge_den.coef_, dtype=np.float32)
    else:
        w_den = np.array([0.5, 0.5], dtype=np.float32)

    vq_ded = np.asarray(pub_dict["V_query_has_dedicated_basis"], dtype=bool)
    for p_idx in range(n_perts):
        raw_d = delta_pool[p_idx]
        den_g = w_den[0] * raw_d + w_den[1] * ((raw_d @ v_k) @ v_k.T)
        for q_idx in range(n_q):
            mu_q = mu_q_ctrl[q_idx]
            vq_raw = (
                np.asarray(pub_dict[f"V_query_64_{q_idx}"], dtype=np.float32)
                if (vq_ded[q_idx] and f"V_query_64_{q_idx}" in pub_dict)
                else v_k
            )
            v_q = vq_raw[:, : min(32, vq_raw.shape[1])]
            q_proj = (den_g @ v_q) @ v_q.T
            ratio_down_q = np.minimum(1.15, (mu_q + 0.05) / (mu_pool_ctrl + 0.05))
            gated = np.where(den_g < 0.0, den_g * ratio_down_q, den_g)
            d_out[p_idx, q_idx] = (0.70 * gated + 0.30 * q_proj).astype(np.float32)

    return {
        "target_genes": target_genes,
        "non_ctrl_perts": non_ctrl_perts,
        "query_strata": query_strata,
        "delta_cell_shift": d_out,
        "desired_pseudobulk_delta": d_out,
        "diagnostics": {"method": "linear_ridge_transfer", "mode": "single_context_splithalf_ridge"},
    }


def run_model_on_public_bundle(model_id: str, pub_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Dispatch PerturbPrism, any primary linear baseline, or stepwise ablation by `model_id`."""
    if model_id == "zero_ctrl":
        return predict_zero_ctrl(pub_dict)
    if model_id == "perturb_mean":
        return predict_perturb_mean(pub_dict)
    if model_id == "nearest_celltype":
        return predict_nearest_celltype(pub_dict)
    if model_id == "pca_ridge":
        return predict_pca_ridge(pub_dict)
    if model_id == "linear_ridge_transfer":
        return predict_linear_ridge_transfer(pub_dict)
    if model_id in ("perturbprism", "subspace_calibrated"):
        return predict_perturbprism(pub_dict, DEFAULT_CALIBRATED_SUBSPACE_CONFIG)
    if model_id == "subspace":
        return predict_subspace(pub_dict, DEFAULT_SUBSPACE_CONFIG)
    if model_id in SUBSPACE_ABLATION_CONFIGS:
        return predict_subspace(pub_dict, SUBSPACE_ABLATION_CONFIGS[model_id])
    raise KeyError(f"Unknown model_id '{model_id}'")


def save_prediction_npz(pred: Mapping[str, Any], out_path: Path) -> None:
    """Save prediction bundle in canonical `.npz` contract format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "target_genes": np.array(pred["target_genes"], dtype=object),
        "non_ctrl_perts": np.array(pred["non_ctrl_perts"], dtype=object),
        "query_strata": np.array(pred["query_strata"], dtype=object),
        "delta_cell_shift": np.asarray(pred["delta_cell_shift"], dtype=np.float32),
        "desired_pseudobulk_delta": np.asarray(pred["desired_pseudobulk_delta"], dtype=np.float32),
    }
    if "cell_basal_slope" in pred and pred["cell_basal_slope"] is not None:
        payload["cell_basal_slope"] = np.asarray(pred["cell_basal_slope"], dtype=np.float32)
    np.savez(str(out_path), **payload)
