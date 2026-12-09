"""PerturbPrism: Closed-form cross-cell-type single-cell perturbation prediction.

PerturbPrism predicts single-cell transcriptional responses to chemical, genetic
(CRISPRi), cytokine, or donor perturbations in an unmeasured target cell type
given only:
  1. Perturbed and unperturbed control cells from one or more reference cell types, and
  2. Unperturbed control cells from the target cell type(s).

The method uses 21 hyperparameters with no data-dependent parameters, runs on CPU
in under one second, and consists of four interpretable closed-form components plus
non-negative single-cell realization:

  1. **Weight similar reference cell types** (`compute_context_weights`):
     Pool reference shifts with weights proportional to sqrt(n_pert) * max(cos(mu_q, mu_c), 0)^2
     over top-2,000 control-only highly variable genes (HVGs).
  2. **Denoise background genes** (`denoise_splithalf_james_stein`):
     Project pooled shifts onto a 64-dimensional joint SVD basis V_J and shrink
     low-rank coordinates by split-half Spearman-Brown reliability beta_sub, while
     gating orthogonal gene residuals with a positive-part empirical-Bayes
     James-Stein filter driven by leave-one-perturbation-out (vs-rest) Welch t-stats.
  3. **Smooth shifts by basal expression & direct CRISPRi knockdown**
     (`apply_basal_gate_and_knockdown`):
     Attenuate downregulation of genes silent in target controls and unsupported
     cell-type-specific induction, and apply direct physical knockdown (-0.88 * mu_q)
     when the perturbation targets an expressed gene.
  4. **Map to target manifold & restore zero-bias contrast**
     (`project_to_target_manifold`, `restore_contrast`):
     Blend gated shifts toward the 32-dimensional target control SVD manifold V_q
     and restore perturbation-specific contrast around the cohort mean when
     off-diagonal cosine collinearity exceeds 0.72.
  5. **Closed-form multiplicative single-cell realization** (`realize_single_cells`):
     Apply additive shifts for induced genes and proportional scaling
     x * (1 + delta / mu_q) >= 0.08 * x >= 0 for repressed genes, guaranteeing
     non-negativity and exact pseudobulk mean preservation with zero clipping bias.

Quickstart (AnnData)
--------------------
>>> import perturbprism as pp
>>> model = pp.PerturbPrism()
>>> model.fit(
...     reference_adata,
...     perturbation_key="drug",
...     control_label="DMSO",
...     cell_type_key="cell_type",
... )
>>> pred_adata = model.predict(target_ctrl_adata, cell_type_key="cell_type")

Or as a one-liner:
>>> pred_adata = pp.predict(
...     reference_adata,
...     target_ctrl_adata,
...     perturbation_key="drug",
...     control_label="DMSO",
...     cell_type_key="cell_type",
... )

Reference
---------
Probert, C. "Perturbation prediction via closed-form shrinkage." (2026).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "PerturbPrismConfig",
    "DEFAULT_CONFIG",
    "PerturbPrismPrediction",
    "PerturbPrism",
    "predict",
    "predict_from_bundle",
    # Interpretable mathematical building blocks
    "orthonormalize_sign_preserving",
    "compute_context_weights",
    "compute_lopo_vs_rest_t",
    "denoise_splithalf_james_stein",
    "apply_basal_gate_and_knockdown",
    "project_to_target_manifold",
    "restore_contrast",
    "realize_multiplicative_params",
    "realize_single_cells",
]


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================


@dataclass(frozen=True)
class PerturbPrismConfig:
    """Hyperparameter configuration for PerturbPrism (21 hyperparameters, no data-dependent parameters).

    All 21 hyperparameters match Table M1 of the paper and are shared identically across
    all perturbation modalities, tissues, and benchmarks.
    """

    # Component 1: Weight similar reference cell types (2 constants)
    min_ctx_pert_cells: float = 2.0
    ctx_sim_power: float = 2.0

    # Component 2: Denoise background genes & shrink noisy shifts (3 constants)
    r_joint: int = 64
    js_t_null_sq: float = 1.0
    js_tau0_sq: float = 2.0

    # Component 3a: Smooth rational basal expression gate (5 constants)
    downreg_cap: float = 1.2
    downreg_pseudo: float = 0.05
    upreg_pseudo: float = 0.02
    upreg_alpha: float = 0.10
    upreg_ratio: float = 5.0

    # Component 3b: Direct physical CRISPRi target knockdown (4 constants)
    kd_mu_q_min: float = 0.04
    kd_t_neg_max: float = -1.5
    kd_t_abs_unmeasured: float = 0.5
    kd_factor: float = 0.88

    # Component 4a: Target control manifold V_q projection (3 constants)
    r_query: int = 32
    lam_q_a: float = 0.35
    lam_q_b: float = 0.20

    # Component 4b: Reliability-gated zero-bias contrast restoration (3 constants)
    decol_c0: float = 0.72
    decol_span: float = 0.24
    decol_gamma_u: float = 0.50

    # Component 5: Non-negative multiplicative single-cell realization (1 constant)
    floor_frac_of_mu: float = 0.92


DEFAULT_CONFIG = PerturbPrismConfig()


# ==============================================================================
# 2. MATHEMATICAL BUILDING BLOCKS (PURE NUMPY, 1-TO-1 WITH PAPER EQUATIONS)
# ==============================================================================


def orthonormalize_sign_preserving(mat: np.ndarray, max_cols: int) -> np.ndarray:
    """Return a float64 column-orthonormal basis `(G, K)` preserving column signs."""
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
    config: PerturbPrismConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Component 1: Similarity + sample-precision context weights `(P, C)`.

    For each perturbation `p` and reference cell type `c` with `n_{p,c} >= 2`:
        w_tilde(p, q, c) = sqrt(n_{p,c}) * max(cos(mu_{q,H}, mu_{c,H}), 0)^2
        w(p, q, c)       = w_tilde(p, q, c) / sum_{c'} w_tilde(p, q, c')
    """
    n_p = np.asarray(n_ctx_pert_by_ct, dtype=np.float64)
    n_perts, n_ct = n_p.shape
    if n_ct == 1:
        return np.ones((n_perts, 1), dtype=np.float64)

    valid = n_p >= config.min_ctx_pert_cells
    base_w = np.where(valid, np.sqrt(np.maximum(n_p, 0.0)), 0.0)

    q_sub = np.asarray(mu_query_ctrl_q, dtype=np.float64)[hvg_idx]
    c_sub = np.asarray(mu_ctx_ctrl_by_ct, dtype=np.float64)[:, hvg_idx]
    q_norm = max(float(np.linalg.norm(q_sub)), 1e-12)
    c_norms = np.maximum(np.linalg.norm(c_sub, axis=1), 1e-12)
    cos = (c_sub @ q_sub) / (c_norms * q_norm)
    sims = np.maximum(0.0, cos) ** config.ctx_sim_power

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


def compute_lopo_vs_rest_t(delta_c: np.ndarray, var_c: np.ndarray) -> np.ndarray:
    """Leave-one-perturbation-out (vs-rest) Welch t-statistic `(P, G)`.

    Separates perturbation-specific effects from shared assay drift using only
    observed reference perturbations. Reduces to standard `delta / sqrt(var)`
    when `P == 1`.
    """
    n_perts = delta_c.shape[0]
    if n_perts < 2:
        return np.where(var_c > 1e-14, delta_c / np.sqrt(np.maximum(var_c, 1e-14)), 0.0)
    sum_d = np.sum(delta_c, axis=0, keepdims=True)
    sum_v = np.sum(var_c, axis=0, keepdims=True)
    rest_mean = (sum_d - delta_c) / float(n_perts - 1)
    rest_var = (sum_v - var_c) / float((n_perts - 1) ** 2)
    d_lopo = delta_c - rest_mean
    var_lopo = var_c + rest_var
    return np.where(var_lopo > 1e-14, d_lopo / np.sqrt(np.maximum(var_lopo, 1e-14)), 0.0)


def denoise_splithalf_james_stein(
    delta_c: np.ndarray,
    delta_h1: np.ndarray,
    delta_h2: np.ndarray,
    t_vr: np.ndarray,
    v_joint_r: np.ndarray,
    config: PerturbPrismConfig = DEFAULT_CONFIG,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Component 2: Split-half Spearman-Brown SVD shrinkage + positive-part James-Stein gate.

    Decomposes `delta_c = sub_full + res_full` onto `v_joint_r` (64d) and its
    orthogonal complement, then computes:
        beta_sub = 2 r_sub / (1 + r_sub)
        w_res    = beta_res^2 + (1 - beta_res^2) * max(t_vr^2 - 1, 0) / (t_vr^2 + 2)
        denoised = beta_sub * sub_full + w_res * res_full
    """
    eps = 1e-12
    n_perts = delta_c.shape[0]
    if v_joint_r.shape[1] > 0:
        u_full = delta_c @ v_joint_r
        u_h1 = delta_h1 @ v_joint_r
        u_h2 = delta_h2 @ v_joint_r
        sub_full = u_full @ v_joint_r.T
        res_full = delta_c - sub_full
        res_h1 = delta_h1 - (u_h1 @ v_joint_r.T)
        res_h2 = delta_h2 - (u_h2 @ v_joint_r.T)
        denom_sub = 0.5 * (np.sum(u_h1 ** 2, axis=1) + np.sum(u_h2 ** 2, axis=1)) + eps
        r_sub = np.clip(np.sum(u_h1 * u_h2, axis=1) / denom_sub, 0.0, 1.0)
        beta_sub = (2.0 * r_sub) / (1.0 + r_sub)
    else:
        sub_full = np.zeros_like(delta_c)
        res_full, res_h1, res_h2 = delta_c, delta_h1, delta_h2
        beta_sub = np.zeros(n_perts, dtype=np.float64)

    denom_res = 0.5 * (np.sum(res_h1 ** 2, axis=1) + np.sum(res_h2 ** 2, axis=1)) + eps
    r_res = np.clip(np.sum(res_h1 * res_h2, axis=1) / denom_res, 0.0, 1.0)
    beta_res = (2.0 * r_res) / (1.0 + r_res)

    b2 = (beta_res * beta_res)[:, None]
    t2 = t_vr * t_vr
    js_gate = np.maximum(t2 - config.js_t_null_sq, 0.0) / (t2 + config.js_tau0_sq)
    w_res = b2 + (1.0 - b2) * js_gate
    denoised = beta_sub[:, None] * sub_full + w_res * res_full
    return denoised, beta_sub, beta_res


def apply_basal_gate_and_knockdown(
    denoised_c: np.ndarray,
    mu_c: np.ndarray,
    mu_q: np.ndarray,
    t_raw: np.ndarray,
    pert_direct_idx: Sequence[Optional[int]],
    config: PerturbPrismConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Component 3: Smooth rational basal expression gating (and optional CRISPRi target KD).

    Attenuates downregulation of genes silent in target controls (`gamma_down`)
    and unsupported cell-type-specific induction (`gamma_up`).
    """
    mu_q_row = mu_q[None, :]
    ratio_down = np.minimum(
        config.downreg_cap,
        (mu_q_row + config.downreg_pseudo) / (mu_c + config.downreg_pseudo),
    )
    scale_up = (mu_q_row + config.upreg_pseudo) / (
        mu_q_row
        + config.upreg_pseudo
        + config.upreg_alpha * np.maximum(mu_c - config.upreg_ratio * mu_q_row, 0.0)
    )
    return np.where(denoised_c < 0.0, denoised_c * ratio_down, denoised_c * scale_up)


def project_to_target_manifold(
    basal_gated: np.ndarray,
    mu_c: np.ndarray,
    mu_q: np.ndarray,
    hvg_idx: np.ndarray,
    v_q: np.ndarray,
    has_dedicated_vq: bool,
    t_raw: np.ndarray,
    pert_direct_idx: Sequence[Optional[int]],
    config: PerturbPrismConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Component 4a: Map shifts to 32d target control manifold V_q + direct CRISPRi KD + floor."""
    eps = 1e-12
    if has_dedicated_vq and v_q.shape[1] > 0:
        mq_h = mu_q[hvg_idx] - np.mean(mu_q[hvg_idx])
        mc_h = mu_c[:, hvg_idx] - np.mean(mu_c[:, hvg_idx], axis=1, keepdims=True)
        r_ctrl = np.clip(
            (mc_h @ mq_h) / (np.maximum(np.linalg.norm(mc_h, axis=1), eps) * max(float(np.linalg.norm(mq_h)), eps)),
            0.0,
            1.0,
        )
        lam_q = np.clip(config.lam_q_a - config.lam_q_b * (r_ctrl ** 2), 0.0, 1.0)[:, None]
        d_combined = (1.0 - lam_q) * basal_gated + lam_q * ((basal_gated @ v_q) @ v_q.T)
    else:
        d_combined = basal_gated.copy()

    # Component 3b: Direct physical CRISPRi knockdown when perturbation matches an expressed gene
    for p_idx, direct_idx in enumerate(pert_direct_idx):
        if direct_idx is not None and mu_q[direct_idx] > config.kd_mu_q_min:
            if t_raw[p_idx, direct_idx] <= config.kd_t_neg_max or abs(t_raw[p_idx, direct_idx]) < config.kd_t_abs_unmeasured:
                d_combined[p_idx, direct_idx] = -config.kd_factor * float(mu_q[direct_idx])

    return np.maximum(d_combined, -config.floor_frac_of_mu * mu_q[None, :])


def restore_contrast(
    desired_tensor: np.ndarray,
    mu_query_ctrl: np.ndarray,
    beta_sub_pq: np.ndarray,
    config: PerturbPrismConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Component 4b: Reliability-gated zero-bias contrast restoration across perturbations."""
    n_perts = desired_tensor.shape[0]
    if config.decol_gamma_u <= 0.0 or n_perts < 2:
        return desired_tensor

    eps = 1e-12
    pooled_pred = np.mean(desired_tensor, axis=1)
    u_pred = pooled_pred / np.maximum(np.linalg.norm(pooled_pred, axis=1, keepdims=True), eps)
    cos_mat = u_pred @ u_pred.T
    max_offdiag_cos = float(np.max(cos_mat[~np.eye(n_perts, dtype=bool)]))
    if max_offdiag_cos <= config.decol_c0:
        return desired_tensor

    excess = float(np.clip((max_offdiag_cos - config.decol_c0) / max(1e-6, config.decol_span), 0.0, 1.0))
    gamma_u = float(config.decol_gamma_u) * excess * float(np.mean(beta_sub_pq))
    shared_q = np.mean(desired_tensor, axis=0, keepdims=True)
    return np.maximum(
        shared_q + (1.0 + gamma_u) * (desired_tensor - shared_q),
        -config.floor_frac_of_mu * mu_query_ctrl[None, :, :],
    )


def realize_multiplicative_params(
    desired_tensor: np.ndarray,
    mu_query_ctrl: np.ndarray,
    *,
    floor_frac_of_mu: float = 0.92,
) -> Tuple[np.ndarray, np.ndarray]:
    """Component 5a: Compute closed-form `(delta_cell_shift, cell_basal_slope)` parameters.

    For each cell `x_i >= 0` with target control mean `mu_q`:
      - Induced genes (`delta >= 0`):   x_hat = x_i + delta
      - Repressed genes (`delta < 0`):  x_hat = x_i * (1 + delta / mu_q) >= (1 - eta) * x_i >= 0
                                              = x_i + delta + (x_i - mu_q) * (delta / mu_q)

    Averaging over control cells reproduces `mu_q + delta` identically with zero clipping bias.
    """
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


def realize_single_cells(
    x_ctrl: np.ndarray,
    delta_shift: np.ndarray,
    basal_slope: np.ndarray,
    mu_ctrl: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Component 5b: Realize non-negative single-cell expression from control cells.

    Parameters
    ----------
    x_ctrl : ndarray of shape `(n_cells, n_genes)`
        Log-normalized unperturbed target control cells (`>= 0`).
    delta_shift : ndarray of shape `(n_genes,)`
        Desired pseudobulk shift vector.
    basal_slope : ndarray of shape `(n_genes,)`
        Multiplicative slope (`delta / mu_q` for repressed genes, `0` for induced genes).
    mu_ctrl : ndarray of shape `(n_genes,)`, optional
        Mean of `x_ctrl` (computed automatically if omitted).

    Returns
    -------
    x_pred : float32 ndarray of shape `(n_cells, n_genes)`
        Non-negative predicted perturbed single-cell expression matrix.
    """
    x = np.asarray(x_ctrl, dtype=np.float32)
    mu = np.mean(x, axis=0, dtype=np.float64).astype(np.float32) if mu_ctrl is None else np.asarray(mu_ctrl, dtype=np.float32)
    d = np.asarray(delta_shift, dtype=np.float32)[None, :]
    b = np.asarray(basal_slope, dtype=np.float32)[None, :]
    out = x + d + (x - mu[None, :]) * b
    return np.clip(out, 0.0, None).astype(np.float32)


# ==============================================================================
# 3. CORE ESTIMATOR ON PRECOMPUTED SUFFICIENT STATISTICS (BENCHMARK CONTRACT)
# ==============================================================================


def predict_from_bundle(
    pub_dict: Mapping[str, Any],
    config: PerturbPrismConfig = DEFAULT_CONFIG,
) -> Dict[str, Any]:
    """Run closed-form PerturbPrism directly on a precomputed blind `public.npz` bundle."""
    target_genes = [str(g) for g in np.asarray(pub_dict["target_genes"]).tolist()]
    p_key = "non_ctrl_perts" if "non_ctrl_perts" in pub_dict else "perturbation_names"
    q_key = "query_strata" if "query_strata" in pub_dict else "query_cell_type_names"
    non_ctrl_perts = [str(p) for p in np.asarray(pub_dict[p_key]).tolist()]
    query_strata = [str(q) for q in np.asarray(pub_dict[q_key]).tolist()]

    n_genes = len(target_genes)
    n_perts = len(non_ctrl_perts)
    n_q = len(query_strata)
    gene_to_idx = {g.upper(): i for i, g in enumerate(target_genes)}
    pert_direct_idx = [gene_to_idx.get(str(p).strip().upper()) for p in non_ctrl_perts]

    n_ctx_pert_by_ct = np.asarray(pub_dict["n_ctx_pert_by_ct"], dtype=np.float64)
    mu_ctx_ctrl_by_ct = np.asarray(pub_dict["mu_ctx_ctrl_by_ct"], dtype=np.float64)
    delta_ctx_by_ct = np.asarray(pub_dict["delta_ctx_by_ct"], dtype=np.float64)
    se_ctx_by_ct = np.asarray(pub_dict["se_ctx_by_ct"], dtype=np.float64)
    mu_query_ctrl = np.asarray(pub_dict["mu_query_ctrl"], dtype=np.float64)
    delta_half1 = np.asarray(pub_dict["delta_half1"], dtype=np.float64) if "delta_half1" in pub_dict else delta_ctx_by_ct
    delta_half2 = np.asarray(pub_dict["delta_half2"], dtype=np.float64) if "delta_half2" in pub_dict else delta_ctx_by_ct
    hvg = (
        np.asarray(pub_dict["blind_top2000_hvg_idx"], dtype=np.int32)
        if "blind_top2000_hvg_idx" in pub_dict and np.asarray(pub_dict["blind_top2000_hvg_idx"]).size >= 10
        else np.arange(n_genes, dtype=np.int32)
    )
    n_ct = mu_ctx_ctrl_by_ct.shape[0]

    v_joint_r = orthonormalize_sign_preserving(pub_dict["V_joint_128"], config.r_joint)
    vq_dedicated = np.asarray(pub_dict["V_query_has_dedicated_basis"], dtype=bool)
    v_query_bases = [
        np.zeros((n_genes, 0), dtype=np.float64)
        if config.r_query <= 0
        else (
            orthonormalize_sign_preserving(pub_dict[f"V_query_64_{q_idx}"], config.r_query)
            if vq_dedicated[q_idx] and f"V_query_64_{q_idx}" in pub_dict
            else v_joint_r[:, : min(config.r_query, v_joint_r.shape[1])]
        )
        for q_idx in range(n_q)
    ]

    desired_tensor = np.zeros((n_perts, n_q, n_genes), dtype=np.float64)
    beta_sub_pq = np.ones((n_perts, n_q), dtype=np.float64)
    beta_res_pq = np.zeros((n_perts, n_q), dtype=np.float64)

    for q_idx in range(n_q):
        mu_q = mu_query_ctrl[q_idx]

        # Component 1: Weight similar reference cell types
        if n_ct == 1:
            mu_c = np.broadcast_to(mu_ctx_ctrl_by_ct[0:1, :], (n_perts, n_genes))
            delta_c = delta_ctx_by_ct[:, 0, :]
            var_c = se_ctx_by_ct[:, 0, :] ** 2
            d_h1, d_h2 = delta_half1[:, 0, :], delta_half2[:, 0, :]
        else:
            w_norm = compute_context_weights(n_ctx_pert_by_ct, mu_ctx_ctrl_by_ct, mu_q, hvg, config)
            mu_c = w_norm @ mu_ctx_ctrl_by_ct
            delta_c = np.einsum("pc,pcg->pg", w_norm, delta_ctx_by_ct)
            var_c = np.einsum("pc,pcg->pg", w_norm ** 2, se_ctx_by_ct ** 2)
            d_h1 = np.einsum("pc,pcg->pg", w_norm, delta_half1)
            d_h2 = np.einsum("pc,pcg->pg", w_norm, delta_half2)

        t_raw = np.where(var_c > 1e-14, delta_c / np.sqrt(np.maximum(var_c, 1e-14)), 0.0)
        t_vr = compute_lopo_vs_rest_t(delta_c, var_c)

        # Component 2: Split-half SVD shrinkage + vs-rest James-Stein residual noise gate
        denoised_c, b_sub, b_res = denoise_splithalf_james_stein(
            delta_c, d_h1, d_h2, t_vr, v_joint_r, config
        )
        beta_sub_pq[:, q_idx] = b_sub
        beta_res_pq[:, q_idx] = b_res

        # Component 3: Smooth rational basal expression gating
        basal_gated = apply_basal_gate_and_knockdown(
            denoised_c, mu_c, mu_q, t_raw, pert_direct_idx, config
        )

        # Component 4a: Map to target control manifold V_q + direct CRISPRi KD + floor
        desired_tensor[:, q_idx, :] = project_to_target_manifold(
            basal_gated=basal_gated,
            mu_c=mu_c,
            mu_q=mu_q,
            hvg_idx=hvg,
            v_q=v_query_bases[q_idx],
            has_dedicated_vq=bool(vq_dedicated[q_idx]),
            t_raw=t_raw,
            pert_direct_idx=pert_direct_idx,
            config=config,
        )

    # Component 4b: Reliability-gated zero-bias contrast restoration
    desired_tensor = restore_contrast(desired_tensor, mu_query_ctrl, beta_sub_pq, config)

    # Component 5: Closed-form multiplicative single-cell realization parameters
    d_cell, b_slope = realize_multiplicative_params(
        desired_tensor, mu_query_ctrl[None, :, :], floor_frac_of_mu=config.floor_frac_of_mu
    )

    return {
        "target_genes": target_genes,
        "non_ctrl_perts": non_ctrl_perts,
        "query_strata": query_strata,
        "delta_cell_shift": d_cell,
        "desired_pseudobulk_delta": desired_tensor.astype(np.float32),
        "cell_basal_slope": b_slope,
        "diagnostics": {
            "config": asdict(config),
            "mean_beta_sub": round(float(np.mean(beta_sub_pq)), 4) if beta_sub_pq.size else 0.0,
            "mean_beta_res": round(float(np.mean(beta_res_pq)), 4) if beta_res_pq.size else 0.0,
        },
    }


# ==============================================================================
# 4. COMMUNITY-FRIENDLY ANNDATA & NUMPY ESTIMATOR INTERFACE
# ==============================================================================


def _is_anndata(obj: Any) -> bool:
    return hasattr(obj, "X") and hasattr(obj, "obs") and hasattr(obj, "var") and hasattr(obj, "var_names")


def _to_dense_f32(mat: Any) -> np.ndarray:
    if sparse.issparse(mat):
        return np.asarray(mat.toarray(), dtype=np.float32)
    return np.asarray(mat, dtype=np.float32)


def _extract_matrix_and_meta(
    data: Any,
    *,
    layer: Optional[str] = None,
    perturbation_key: Optional[str] = None,
    cell_type_key: Optional[str] = None,
    perturbations: Optional[Sequence[str]] = None,
    cell_types: Optional[Sequence[str]] = None,
    gene_names: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, List[str]]:
    """Extract dense float32 expression matrix `(N, G)` and metadata from AnnData or array."""
    if _is_anndata(data):
        raw = data.layers[layer] if layer is not None else data.X
        x = _to_dense_f32(raw)
        genes = [str(g) for g in data.var_names.tolist()] if gene_names is None else [str(g) for g in gene_names]
        p_arr = (
            np.asarray(data.obs[perturbation_key].astype(str).to_numpy(), dtype=object)
            if perturbation_key is not None and perturbation_key in data.obs
            else (np.asarray([str(p) for p in perturbations], dtype=object) if perturbations is not None else None)
        )
        if cell_type_key is not None and cell_type_key in data.obs:
            ct_arr = np.asarray(data.obs[cell_type_key].astype(str).to_numpy(), dtype=object)
        elif cell_types is not None:
            ct_arr = np.asarray([str(c) for c in cell_types], dtype=object)
        else:
            ct_arr = np.full(x.shape[0], "all", dtype=object)
    else:
        x = _to_dense_f32(data)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D expression matrix (cells x genes), got shape {x.shape}.")
        genes = [f"gene_{i}" for i in range(x.shape[1])] if gene_names is None else [str(g) for g in gene_names]
        p_arr = np.asarray([str(p) for p in perturbations], dtype=object) if perturbations is not None else None
        ct_arr = (
            np.asarray([str(c) for c in cell_types], dtype=object)
            if cell_types is not None
            else np.full(x.shape[0], "all", dtype=object)
        )

    if x.size > 0 and float(np.max(x)) > 50.0:
        warnings.warn(
            "Input expression values exceed 50.0. PerturbPrism expects log1p-normalized expression "
            "(e.g. `sc.pp.normalize_total(adata, target_sum=1e4); sc.pp.log1p(adata)`).",
            UserWarning,
            stacklevel=3,
        )
    return x, p_arr, ct_arr, genes


@dataclass
class PerturbPrismPrediction:
    """Structured pseudobulk & single-cell realization output from `PerturbPrism.predict_shifts`."""

    perturbations: List[str]
    target_cell_types: List[str]
    gene_names: List[str]
    delta: np.ndarray  # (P, Q, G) float32 desired pseudobulk shift
    delta_cell_shift: np.ndarray  # (P, Q, G) float32 additive realization shift
    basal_slope: np.ndarray  # (P, Q, G) float32 multiplicative realization slope
    target_ctrl_mean: np.ndarray  # (Q, G) float32 target control pseudobulk mean
    diagnostics: Dict[str, Any]

    def realize(
        self,
        x_ctrl: np.ndarray,
        perturbation: str,
        target_cell_type: Optional[str] = None,
    ) -> np.ndarray:
        """Realize predicted single-cell expression `(n_cells, G)` for one `(perturbation, cell_type)`."""
        p_idx = self.perturbations.index(perturbation)
        q_idx = 0 if target_cell_type is None else self.target_cell_types.index(target_cell_type)
        return realize_single_cells(
            x_ctrl,
            self.delta_cell_shift[p_idx, q_idx],
            self.basal_slope[p_idx, q_idx],
            mu_ctrl=self.target_ctrl_mean[q_idx],
        )

    def to_dataframe(self, target_cell_type: Optional[str] = None) -> Any:
        """Return a `pandas.DataFrame` `(P x G)` of predicted pseudobulk shifts for one target cell type."""
        import pandas as pd

        q_idx = 0 if target_cell_type is None else self.target_cell_types.index(target_cell_type)
        return pd.DataFrame(self.delta[:, q_idx, :], index=self.perturbations, columns=self.gene_names)


class PerturbPrism:
    """Closed-form cross-cell-type perturbation predictor.

    Parameters
    ----------
    config : PerturbPrismConfig, optional
        Hyperparameter specification (defaults to the 21 hyperparameters from the paper).
    random_state : int, default=42
        Random seed used only for deterministic 50/50 split-half partitioning and
        randomized truncated SVD.
    max_svd_cells : int, default=16384
        Maximum number of cells subsampled when computing the 64-dimensional joint SVD
        basis `V_J`, keeping CPU runtime under ~1 second even on large atlases.
    """

    def __init__(
        self,
        config: PerturbPrismConfig = DEFAULT_CONFIG,
        *,
        random_state: int = 42,
        max_svd_cells: int = 16384,
    ) -> None:
        self.config = config
        self.random_state = int(random_state)
        self.max_svd_cells = int(max_svd_cells)

        # Fitted reference statistics (populated by `.fit()`)
        self._is_fitted: bool = False
        self.gene_names_: List[str] = []
        self.reference_cell_types_: List[str] = []
        self.perturbations_: List[str] = []
        self.control_label_: str = "control"
        self.perturbation_key_: str = "perturbation"
        self.cell_type_key_: Optional[str] = None

        self._n_ctx_pert_by_ct: Optional[np.ndarray] = None
        self._mu_ctx_ctrl_by_ct: Optional[np.ndarray] = None
        self._delta_ctx_by_ct: Optional[np.ndarray] = None
        self._se_ctx_by_ct: Optional[np.ndarray] = None
        self._delta_half1: Optional[np.ndarray] = None
        self._delta_half2: Optional[np.ndarray] = None
        self._ctx_svd_sample: Optional[np.ndarray] = None

    def fit(
        self,
        reference: Any,
        *,
        perturbation_key: str = "perturbation",
        control_label: str = "control",
        cell_type_key: Optional[str] = "cell_type",
        perturbations: Optional[Sequence[str]] = None,
        cell_types: Optional[Sequence[str]] = None,
        gene_names: Optional[Sequence[str]] = None,
        layer: Optional[str] = None,
    ) -> "PerturbPrism":
        """Compute reference sufficient statistics and 50/50 split-half shifts.

        Parameters
        ----------
        reference : AnnData or 2D array-like `(n_cells, n_genes)`
            Log-normalized single-cell expression from observed reference cell type(s),
            containing both control cells (`control_label`) and perturbed cells.
        perturbation_key : str, default="perturbation"
            Column in `reference.obs` with perturbation labels (used if `reference` is AnnData).
        control_label : str, default="control"
            Label denoting unperturbed control cells (e.g. `"DMSO"`, `"non-targeting"`, `"PBS"`).
        cell_type_key : str or None, default="cell_type"
            Column in `reference.obs` with cell-type labels. If `None` or absent, all reference
            cells are treated as a single reference cell type.
        perturbations, cell_types, gene_names : sequence of str, optional
            Explicit arrays when `reference` is a NumPy/SciPy array instead of AnnData.
        layer : str, optional
            Optional `reference.layers[layer]` to use instead of `reference.X`.
        """
        x_ctx, p_arr, ct_arr, genes = _extract_matrix_and_meta(
            reference,
            layer=layer,
            perturbation_key=perturbation_key,
            cell_type_key=cell_type_key,
            perturbations=perturbations,
            cell_types=cell_types,
            gene_names=gene_names,
        )
        if p_arr is None:
            raise ValueError(
                f"Perturbation labels not found. Pass `perturbations=...` or ensure `obs['{perturbation_key}']` exists."
            )

        ctrl_val = str(control_label)
        ctx_cell_types = sorted(np.unique(ct_arr).tolist())
        non_ctrl_perts = sorted([p for p in np.unique(p_arr).tolist() if p != ctrl_val])
        if not non_ctrl_perts:
            raise ValueError(f"No non-control perturbations found (control_label='{ctrl_val}').")

        n_genes = x_ctx.shape[1]
        n_ct = len(ctx_cell_types)
        n_perts = len(non_ctrl_perts)

        mu_ctx_ctrl_by_ct = np.zeros((n_ct, n_genes), dtype=np.float32)
        n_ctx_pert_by_ct = np.zeros((n_perts, n_ct), dtype=np.int32)
        delta_ctx_by_ct = np.zeros((n_perts, n_ct, n_genes), dtype=np.float32)
        se_ctx_by_ct = np.ones((n_perts, n_ct, n_genes), dtype=np.float32)
        delta_half1 = np.zeros((n_perts, n_ct, n_genes), dtype=np.float32)
        delta_half2 = np.zeros((n_perts, n_ct, n_genes), dtype=np.float32)

        rng = np.random.default_rng(self.random_state)
        mu_c1 = np.zeros((n_ct, n_genes), dtype=np.float64)
        mu_c2 = np.zeros((n_ct, n_genes), dtype=np.float64)
        ctrl_var_by_ct = np.zeros((n_ct, n_genes), dtype=np.float64)
        n_ctrl_by_ct = np.zeros(n_ct, dtype=np.int32)

        for c_idx, ct_name in enumerate(ctx_cell_types):
            c_rows = np.where((ct_arr == ct_name) & (p_arr == ctrl_val))[0]
            n_c = int(c_rows.size)
            n_ctrl_by_ct[c_idx] = n_c
            if n_c >= 1:
                c_mat = x_ctx[c_rows]
                mu_ctx_ctrl_by_ct[c_idx] = np.mean(c_mat, axis=0, dtype=np.float64).astype(np.float32)
                if n_c >= 2:
                    ctrl_var_by_ct[c_idx] = np.var(c_mat, axis=0, ddof=1, dtype=np.float64)
                    perm = rng.permutation(c_rows)
                    mu_c1[c_idx] = np.mean(x_ctx[perm[: n_c // 2]], axis=0, dtype=np.float64)
                    mu_c2[c_idx] = np.mean(x_ctx[perm[n_c // 2 :]], axis=0, dtype=np.float64)
                else:
                    mu_c1[c_idx] = x_ctx[c_rows[0]].astype(np.float64)
                    mu_c2[c_idx] = mu_c1[c_idx].copy()

        for p_idx, pname in enumerate(non_ctrl_perts):
            for c_idx, ct_name in enumerate(ctx_cell_types):
                p_rows = np.where((ct_arr == ct_name) & (p_arr == pname))[0]
                n_p = int(p_rows.size)
                n_c = int(n_ctrl_by_ct[c_idx])
                n_ctx_pert_by_ct[p_idx, c_idx] = n_p
                if n_p >= 1 and n_c >= 1:
                    p_mat = x_ctx[p_rows]
                    mean_p = np.mean(p_mat, axis=0, dtype=np.float64)
                    delta_ctx_by_ct[p_idx, c_idx] = (mean_p - mu_ctx_ctrl_by_ct[c_idx].astype(np.float64)).astype(np.float32)
                    if n_p >= 2 and n_c >= 2:
                        v_p = np.var(p_mat, axis=0, ddof=1, dtype=np.float64)
                        se = np.sqrt(np.maximum((v_p / n_p) + (ctrl_var_by_ct[c_idx] / n_c), 1e-12))
                    else:
                        se = np.full(n_genes, 0.25, dtype=np.float64)
                    se_ctx_by_ct[p_idx, c_idx] = se.astype(np.float32)

                if n_p >= 2:
                    perm = rng.permutation(p_rows)
                    delta_half1[p_idx, c_idx] = (
                        np.mean(x_ctx[perm[: n_p // 2]], axis=0, dtype=np.float64) - mu_c1[c_idx]
                    ).astype(np.float32)
                    delta_half2[p_idx, c_idx] = (
                        np.mean(x_ctx[perm[n_p // 2 :]], axis=0, dtype=np.float64) - mu_c2[c_idx]
                    ).astype(np.float32)
                elif n_p == 1:
                    d_single = (x_ctx[p_rows[0]].astype(np.float64) - mu_c1[c_idx]).astype(np.float32)
                    delta_half1[p_idx, c_idx] = d_single
                    delta_half2[p_idx, c_idx] = d_single

        # Retain a deterministic subsample of reference cells for building the joint SVD basis V_J at predict time
        if x_ctx.shape[0] > self.max_svd_cells:
            rng_svd = np.random.default_rng(self.random_state)
            idx = np.sort(rng_svd.choice(x_ctx.shape[0], size=self.max_svd_cells, replace=False))
            self._ctx_svd_sample = x_ctx[idx].copy()
        else:
            self._ctx_svd_sample = x_ctx.copy()

        self.gene_names_ = genes
        self.reference_cell_types_ = ctx_cell_types
        self.perturbations_ = non_ctrl_perts
        self.control_label_ = ctrl_val
        self.perturbation_key_ = perturbation_key
        self.cell_type_key_ = cell_type_key
        self._n_ctx_pert_by_ct = n_ctx_pert_by_ct
        self._mu_ctx_ctrl_by_ct = mu_ctx_ctrl_by_ct
        self._delta_ctx_by_ct = delta_ctx_by_ct
        self._se_ctx_by_ct = se_ctx_by_ct
        self._delta_half1 = delta_half1
        self._delta_half2 = delta_half2
        self._is_fitted = True
        return self

    def _build_blind_bundle(
        self,
        x_target: np.ndarray,
        target_ct_arr: np.ndarray,
        target_genes: List[str],
    ) -> Dict[str, Any]:
        if not self._is_fitted:
            raise RuntimeError("PerturbPrism must be fitted via `.fit(reference, ...)` before calling predict.")
        if len(target_genes) != len(self.gene_names_):
            raise ValueError(
                f"Gene count mismatch: fitted on {len(self.gene_names_)} genes, got {len(target_genes)} target genes."
            )

        n_genes = len(self.gene_names_)
        query_strata = sorted(np.unique(target_ct_arr).tolist())
        n_q = len(query_strata)

        mu_query_ctrl = np.zeros((n_q, n_genes), dtype=np.float32)
        var_query_ctrl = np.zeros((n_q, n_genes), dtype=np.float32)
        for q_idx, q_name in enumerate(query_strata):
            q_mat = x_target[target_ct_arr == q_name]
            mu_query_ctrl[q_idx] = np.mean(q_mat, axis=0, dtype=np.float64).astype(np.float32)
            if q_mat.shape[0] >= 2:
                var_query_ctrl[q_idx] = np.var(q_mat, axis=0, ddof=1, dtype=np.float64).astype(np.float32)

        # Joint blind SVD basis V_J over combined (reference + target_ctrl) cells
        assert self._ctx_svd_sample is not None
        tot_blind = int(self._ctx_svd_sample.shape[0] + x_target.shape[0])
        if tot_blind > self.max_svd_cells:
            rng_svd = np.random.default_rng(self.random_state)
            n_ctx_sub = min(int(self._ctx_svd_sample.shape[0]), max(4096, self.max_svd_cells - int(x_target.shape[0])))
            c_idx = np.sort(rng_svd.choice(self._ctx_svd_sample.shape[0], size=n_ctx_sub, replace=False))
            n_tst_sub = min(int(x_target.shape[0]), self.max_svd_cells // 2)
            t_idx = (
                np.sort(rng_svd.choice(x_target.shape[0], size=n_tst_sub, replace=False))
                if x_target.shape[0] > n_tst_sub
                else np.arange(x_target.shape[0])
            )
            combined_blind = np.vstack([self._ctx_svd_sample[c_idx], x_target[t_idx]])
        else:
            combined_blind = np.vstack([self._ctx_svd_sample, x_target])

        blind_var = np.var(combined_blind, axis=0, dtype=np.float64)
        hvg_idx = np.argsort(-blind_var)[: min(2000, n_genes)].astype(np.int32)
        global_mean_joint = np.mean(combined_blind, axis=0, dtype=np.float64).astype(np.float32)
        centered_joint = combined_blind - global_mean_joint[None, :]
        k_joint = max(1, min(max(self.config.r_joint, 128), centered_joint.shape[0] - 2, n_genes - 1))
        svd_joint = TruncatedSVD(n_components=k_joint, random_state=self.random_state)
        svd_joint.fit(centered_joint)
        v_joint = np.asarray(svd_joint.components_.T, dtype=np.float32)
        v_joint[blind_var <= 1e-12, :] = 0.0

        # Per-stratum target control SVD basis V_q
        v_query_dedicated = np.zeros(n_q, dtype=bool)
        v_query_dict: Dict[str, np.ndarray] = {}
        for q_idx, q_name in enumerate(query_strata):
            q_cells = x_target[target_ct_arr == q_name]
            nq_cells = int(q_cells.shape[0])
            kq = max(1, min(max(self.config.r_query, 64), max(1, nq_cells - 2), n_genes - 1))
            if nq_cells >= 4 and kq >= 1:
                svd_q = TruncatedSVD(n_components=kq, random_state=self.random_state)
                svd_q.fit(q_cells - np.mean(q_cells, axis=0, keepdims=True))
                vq_f32 = np.asarray(svd_q.components_.T, dtype=np.float32)
                vq_f32[var_query_ctrl[q_idx] <= 1e-12, :] = 0.0
                v_query_dedicated[q_idx] = bool(nq_cells >= 16)
            else:
                vq_f32 = v_joint[:, : min(kq, v_joint.shape[1])].copy()
                v_query_dedicated[q_idx] = False
            v_query_dict[f"V_query_64_{q_idx}"] = vq_f32

        bundle: Dict[str, Any] = {
            "target_genes": np.array(self.gene_names_, dtype=object),
            "non_ctrl_perts": np.array(self.perturbations_, dtype=object),
            "query_strata": np.array(query_strata, dtype=object),
            "n_ctx_pert_by_ct": self._n_ctx_pert_by_ct,
            "mu_ctx_ctrl_by_ct": self._mu_ctx_ctrl_by_ct,
            "delta_ctx_by_ct": self._delta_ctx_by_ct,
            "se_ctx_by_ct": self._se_ctx_by_ct,
            "delta_half1": self._delta_half1,
            "delta_half2": self._delta_half2,
            "mu_query_ctrl": mu_query_ctrl,
            "blind_top2000_hvg_idx": hvg_idx,
            "V_joint_128": v_joint,
            "V_query_has_dedicated_basis": v_query_dedicated,
        }
        bundle.update(v_query_dict)
        return bundle

    def predict_shifts(
        self,
        target_ctrl: Any,
        *,
        cell_type_key: Optional[str] = None,
        cell_types: Optional[Sequence[str]] = None,
        layer: Optional[str] = None,
    ) -> PerturbPrismPrediction:
        """Predict pseudobulk shifts and multiplicative realization parameters for target controls."""
        ct_key = self.cell_type_key_ if cell_type_key is None else cell_type_key
        x_target, _, target_ct_arr, target_genes = _extract_matrix_and_meta(
            target_ctrl,
            layer=layer,
            cell_type_key=ct_key,
            cell_types=cell_types,
            gene_names=self.gene_names_ if not _is_anndata(target_ctrl) else None,
        )
        bundle = self._build_blind_bundle(x_target, target_ct_arr, target_genes)
        out = predict_from_bundle(bundle, config=self.config)
        return PerturbPrismPrediction(
            perturbations=out["non_ctrl_perts"],
            target_cell_types=out["query_strata"],
            gene_names=out["target_genes"],
            delta=out["desired_pseudobulk_delta"],
            delta_cell_shift=out["delta_cell_shift"],
            basal_slope=out["cell_basal_slope"],
            target_ctrl_mean=bundle["mu_query_ctrl"],
            diagnostics=out["diagnostics"],
        )

    def predict(
        self,
        target_ctrl: Any,
        *,
        perturbations: Optional[Sequence[str]] = None,
        cell_type_key: Optional[str] = None,
        cell_types: Optional[Sequence[str]] = None,
        layer: Optional[str] = None,
        return_anndata: Optional[bool] = None,
    ) -> Union[Any, Dict[str, np.ndarray]]:
        """Predict perturbed single-cell expression profiles for unmeasured target control cells.

        Parameters
        ----------
        target_ctrl : AnnData or 2D array-like `(n_target_cells, n_genes)`
            Unperturbed control cells from one or more target cell types.
        perturbations : sequence of str, optional
            Subset of fitted perturbations to realize (defaults to all fitted perturbations).
        cell_type_key : str, optional
            Column in `target_ctrl.obs` giving target cell-type labels (defaults to the key used in `fit`).
        cell_types : sequence of str, optional
            Explicit target cell-type labels when `target_ctrl` is a NumPy/SciPy array.
        layer : str, optional
            Optional `target_ctrl.layers[layer]` to use instead of `target_ctrl.X`.
        return_anndata : bool, optional
            If `True` (default when `target_ctrl` is an `AnnData`), return an `AnnData` containing
            predicted cells for all requested perturbations. If `False` (default for NumPy arrays),
            return a `dict[str, np.ndarray]` mapping each perturbation name to `(n_target_cells, G)`.
        """
        is_ad = _is_anndata(target_ctrl)
        want_ad = is_ad if return_anndata is None else bool(return_anndata)
        ct_key = self.cell_type_key_ if cell_type_key is None else cell_type_key

        x_target, _, target_ct_arr, target_genes = _extract_matrix_and_meta(
            target_ctrl,
            layer=layer,
            cell_type_key=ct_key,
            cell_types=cell_types,
            gene_names=self.gene_names_ if not is_ad else None,
        )
        bundle = self._build_blind_bundle(x_target, target_ct_arr, target_genes)
        out = predict_from_bundle(bundle, config=self.config)

        all_perts = out["non_ctrl_perts"]
        query_strata = out["query_strata"]
        selected_perts = list(all_perts) if perturbations is None else [str(p) for p in perturbations]
        pert_to_idx = {p: i for i, p in enumerate(all_perts)}
        for p in selected_perts:
            if p not in pert_to_idx:
                raise KeyError(f"Perturbation '{p}' was not seen during `.fit()`. Available: {all_perts[:10]}")

        stratum_rows = [np.where(target_ct_arr == q)[0] for q in query_strata]
        pred_by_pert: Dict[str, np.ndarray] = {}
        for p_name in selected_perts:
            p_idx = pert_to_idx[p_name]
            x_pred = np.empty_like(x_target, dtype=np.float32)
            for q_idx, rows in enumerate(stratum_rows):
                if rows.size > 0:
                    x_pred[rows] = realize_single_cells(
                        x_target[rows],
                        out["delta_cell_shift"][p_idx, q_idx],
                        out["cell_basal_slope"][p_idx, q_idx],
                        mu_ctrl=bundle["mu_query_ctrl"][q_idx],
                    )
            pred_by_pert[p_name] = x_pred

        if not want_ad:
            return pred_by_pert

        import anndata as ad
        import pandas as pd

        blocks = [pred_by_pert[p] for p in selected_perts]
        obs_frames = []
        base_obs = target_ctrl.obs.copy() if is_ad else pd.DataFrame({ct_key or "cell_type": target_ct_arr})
        for p_name in selected_perts:
            obs_p = base_obs.copy()
            obs_p[self.perturbation_key_] = p_name
            obs_p.index = [f"{idx}__{p_name}" for idx in obs_p.index.astype(str)]
            obs_frames.append(obs_p)

        var_df = target_ctrl.var.copy() if is_ad else pd.DataFrame(index=self.gene_names_)
        return ad.AnnData(
            X=np.vstack(blocks),
            obs=pd.concat(obs_frames, axis=0),
            var=var_df,
            uns={"perturbprism": out["diagnostics"]},
        )


def predict(
    reference: Any,
    target_ctrl: Any,
    *,
    perturbation_key: str = "perturbation",
    control_label: str = "control",
    cell_type_key: Optional[str] = "cell_type",
    perturbations: Optional[Sequence[str]] = None,
    config: PerturbPrismConfig = DEFAULT_CONFIG,
    random_state: int = 42,
    layer: Optional[str] = None,
    return_anndata: Optional[bool] = None,
) -> Union[Any, Dict[str, np.ndarray]]:
    """One-liner to fit PerturbPrism on `reference` and predict perturbed `target_ctrl` cells."""
    model = PerturbPrism(config=config, random_state=random_state)
    model.fit(
        reference,
        perturbation_key=perturbation_key,
        control_label=control_label,
        cell_type_key=cell_type_key,
        layer=layer,
    )
    return model.predict(
        target_ctrl,
        perturbations=perturbations,
        cell_type_key=cell_type_key,
        layer=layer,
        return_anndata=return_anndata,
    )
