"""Standalone GPU deep generative (`scVI`, `CPA/scGen`) and single-cell foundation model baselines.

Covers all published deep learning & foundation model baselines using official published weights
and official packages/CLIs wherever available, and retraining strictly on `(context.h5ad, test_ctrl.h5ad)`
(zero ground-truth leakage) when required by the benchmark's zero-shot perturbation labels:

  - `stack` (`arcinstitute/Stack-Large-Aligned`, 218M): Official published HuggingFace weights +
    official `ArcInstitute/stack` `ICL_FinetunedModel.get_incontext_generation(mode="mdm")` (pure zero-shot!).
  - `state` (`arcinstitute/SE-600M`, 600M): Official published `SE-600M` zero-shot embeddings (`state emb transform`) +
    official `arc-state` `StateTransitionPerturbationModel` (`state tx train`) fit strictly on `context.h5ad`.
  - `uce` (`snap-stanford/UCE` + `minwoosun/uce-650m`, 650M): Official 33-layer UCE frozen `<cls>` embeddings +
    context-only `Ridge + FiLM-MLP` latent perturbation transfer fit on `context.h5ad`.
  - `scgpt` (`bowang-lab/scGPT` + `perturblab/scgpt-human`, 51M): Official pretrained whole-human weights +
    top-2 transformer layer & MVC inner-product gene-decoder fine-tuning on `context.h5ad`.
  - `transcriptformer` (`czi-ai/transcriptformer` `tf-sapiens`, 429M): Official `transcriptformer==0.6.1` CLI +
    published `tf-sapiens` weights + context-only latent perturbation transfer fit on `context.h5ad`.
  - `geneformer` (`ctheodoris/Geneformer` `Geneformer-V2-316M`, 316M): Official published `Geneformer-V2-316M`
    rank-value `BertForMaskedLM` (`hidden_states[-2]`) + context-only latent transfer fit on `context.h5ad`.
  - `scvi` (`scvi-tools` `scvi.model.SCVI`, 19M): Official conditional Negative Binomial VAE trained per split
    strictly on `concat(context.h5ad, test_ctrl.h5ad)`.
  - `cpa_scgen` (`CPAScGenAutoencoder`, 16M): Adversarial gradient-reversal basal autoencoder + latent vector
    shift (`z_basal + e_pert + Delta_z_emp + e_ctx`) trained strictly on `concat(context.h5ad, test_ctrl.h5ad)`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import logging
import math
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tarfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge

from .config import (
    DL_AND_SCFM_MODEL_IDS,
    MODEL_REGISTRY,
    SUITE_CANONICAL,
    SUITE_SPECS,
)
from .download import _download_gcs
from .preprocess import normalize_log1p_10k

LOGGER = logging.getLogger("benchmarks.dl_baselines")


# ==============================================================================
# 1. SHARED HELPERS: CELL-LEVEL PREDICTION BUNDLES & LATENT TRANSFER HEAD
# ==============================================================================
def save_cell_level_prediction_npz(
    *,
    out_path: Path,
    target_genes: Sequence[str],
    non_ctrl_perts: Sequence[str],
    pred_log_by_pert: Mapping[str, np.ndarray],
    pred_syn_ctrl_log: np.ndarray,
) -> None:
    """Save cell-level counterfactual predictions `(P, N_test_ctrl, G)` + synthetic control `(N_test_ctrl, G)`.

    Consumed directly by `evaluate.score_prediction_npz_on_cached_gt()` so deep generative and
    foundation models are scored through the exact same single-cell DE + PDS + 10,000-draw
    perturbation-clustered bootstrap pipeline as linear/subspace models.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    perts = [str(p) for p in non_ctrl_perts]
    syn_c = np.clip(np.nan_to_num(np.asarray(pred_syn_ctrl_log, dtype=np.float32), nan=0.0, posinf=14.0, neginf=0.0), 0.0, 15.0)
    stack_p = np.stack(
        [
            np.clip(np.nan_to_num(np.asarray(pred_log_by_pert[p], dtype=np.float32), nan=0.0, posinf=14.0, neginf=0.0), 0.0, 15.0)
            for p in perts
        ],
        axis=0,
    ).astype(np.float32)
    np.savez(
        str(out_path),
        prediction_mode=np.array(["cell_level_log1p"], dtype=object),
        target_genes=np.array(list(target_genes), dtype=object),
        non_ctrl_perts=np.array(perts, dtype=object),
        pred_cells_log1p=stack_p,
        pred_syn_ctrl_log1p=syn_c,
    )


def ensure_nonnegative_integer_counts(mat: Any, default_target_sum: float = 1e4) -> np.ndarray:
    """Ensure true integer UMI count matrix for Negative Binomial / rank-tokenized models."""
    del default_target_sum
    arr = np.asarray(mat.toarray(), dtype=np.float32) if sparse.issparse(mat) else np.asarray(mat, dtype=np.float32)
    arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    nz = arr[arr > 0]
    if nz.size == 0:
        return arr
    frac_int = float(np.mean(np.abs(nz - np.round(nz)) < 1e-3))
    max_val = float(np.max(nz))
    if frac_int > 0.98 and max_val >= 2.0:
        return np.rint(arr).astype(np.float32)
    # Recover true per-cell integer UMI counts via minimum positive quantum
    lin = np.expm1(np.clip(arr.astype(np.float64), 0.0, 25.0)) if max_val <= 25.0 else arr.astype(np.float64)
    row_sums = np.sum(lin, axis=1, keepdims=True)
    thresh = np.maximum(1e-7, 1e-6 * row_sums)
    min_pos = np.min(np.where(lin > thresh, lin, np.inf), axis=1, keepdims=True)
    valid = np.isfinite(min_pos) & (min_pos > 0.0)
    inv_q = np.where(valid, 1.0 / np.where(valid, min_pos, 1.0), 0.0)
    return np.rint(np.clip(lin * inv_q, 0.0, 1e7)).astype(np.float32)


def train_and_predict_latent_perturbation_transfer(
    z_ctx: np.ndarray,
    y_ctx_log1p: np.ndarray,
    pert_ctx: Sequence[str],
    z_test_ctrl: np.ndarray,
    y_test_ctrl_log1p: np.ndarray,
    *,
    ctrl_val: str,
    non_ctrl_perts: Sequence[str],
    device: str = "cuda",
    seed: int = 42,
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 1e-3,
    knn_ctrl_k: int = 16,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Fit zero-leakage FM-latent-conditioned `Ridge + Residual FiLM-MLP` strictly on `context.h5ad`.

    Used for embedding-centric foundation models (`UCE`, `TranscriptFormer`, `Geneformer V2`, and `scGPT`)
    that map cells into a pretrained representation space `z` without a native perturbation-label token.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    zc = np.asarray(z_ctx, dtype=np.float32)
    yc = np.asarray(y_ctx_log1p, dtype=np.float32)
    zt = np.asarray(z_test_ctrl, dtype=np.float32)
    yt = np.asarray(y_test_ctrl_log1p, dtype=np.float32)
    p_arr = np.asarray([str(p) for p in pert_ctx])

    zc_norm = zc / np.maximum(np.linalg.norm(zc, axis=1, keepdims=True), 1e-8)
    zt_norm = zt / np.maximum(np.linalg.norm(zt, axis=1, keepdims=True), 1e-8)

    ctrl_idx = np.where(p_arr == str(ctrl_val))[0]
    if ctrl_idx.size == 0:
        raise ValueError(f"No control cells ('{ctrl_val}') in context.h5ad")

    zc_ctrl = zc_norm[ctrl_idx]
    yc_ctrl = yc[ctrl_idx]
    k_eff = min(int(knn_ctrl_k), int(ctrl_idx.size))

    sim_to_ctrl = zc_norm @ zc_ctrl.T
    topk_idx = np.argpartition(-sim_to_ctrl, kth=k_eff - 1, axis=1)[:, :k_eff]
    rows_arange = np.arange(zc_norm.shape[0])[:, None]
    topk_sims = np.clip(sim_to_ctrl[rows_arange, topk_idx], 0.0, None) + 1e-4
    weights = topk_sims / np.sum(topk_sims, axis=1, keepdims=True)

    y_basal = np.einsum("nk,nkg->ng", weights, yc_ctrl[topk_idx])
    z_basal = np.einsum("nk,nkd->nd", weights, zc_ctrl[topk_idx])
    z_basal = z_basal / np.maximum(np.linalg.norm(z_basal, axis=1, keepdims=True), 1e-8)
    delta_targets = yc - y_basal

    ordered_splits = [str(ctrl_val)] + [str(p) for p in non_ctrl_perts if str(p) != str(ctrl_val)]
    pert_to_idx = {p: i for i, p in enumerate(ordered_splits)}
    valid_mask = np.array([p in pert_to_idx for p in p_arr], dtype=bool)
    z_tr = z_basal[valid_mask]
    dy_tr = delta_targets[valid_mask]
    p_idx_tr = np.array([pert_to_idx[p] for p in p_arr[valid_mask]], dtype=np.int64)

    n_perts = len(ordered_splits)
    n_samples, emb_dim = z_tr.shape
    n_genes = yc.shape[1]
    onehot_tr = np.eye(n_perts, dtype=np.float32)[p_idx_tr]

    z_mean = np.mean(z_tr, axis=0, keepdims=True)
    z_centered = z_tr - z_mean
    _, _, vt = np.linalg.svd(z_centered, full_matrices=False)
    r_pc = min(16, vt.shape[0], max(2, n_samples // 30))
    pc_basis = vt[:r_pc].T
    z_pc_tr = z_centered @ pc_basis
    inter_tr = (onehot_tr[:, :, None] * z_pc_tr[:, None, :]).reshape(n_samples, n_perts * r_pc)
    x_ridge_tr = np.hstack([onehot_tr, 0.25 * z_pc_tr, 0.20 * inter_tr]).astype(np.float32)

    ridge = Ridge(alpha=50.0, fit_intercept=False, random_state=seed)
    ridge.fit(x_ridge_tr, dy_tr)

    class _LatentShiftMLP(nn.Module):
        def __init__(self, d_emb: int, d_pert: int, d_out: int, hidden: int = 512, rank: int = 128) -> None:
            super().__init__()
            self.z_proj = nn.Sequential(nn.Linear(d_emb, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.15))
            self.p_proj = nn.Linear(d_pert, hidden, bias=False)
            self.film_gamma = nn.Linear(d_pert, hidden)
            self.film_beta = nn.Linear(d_pert, hidden)
            self.trunk = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hidden, rank),
                nn.GELU(),
            )
            self.head = nn.Linear(rank, d_out)

        def forward(self, z_in: torch.Tensor, p_oh: torch.Tensor) -> torch.Tensor:
            hz = self.z_proj(z_in)
            hp = self.p_proj(p_oh)
            gamma = 1.0 + 0.25 * torch.tanh(self.film_gamma(p_oh))
            beta = self.film_beta(p_oh)
            return self.head(self.trunk(gamma * hz + beta + hp))

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    mlp = _LatentShiftMLP(emb_dim, n_perts, n_genes).to(dev)
    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=1e-2)

    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(z_tr),
        torch.from_numpy(onehot_tr),
        torch.from_numpy(dy_tr),
    )
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
    mlp.train()
    for _ in range(epochs):
        for zb, pb, dyb in loader:
            zb, pb, dyb = zb.to(dev), pb.to(dev), dyb.to(dev)
            pred = mlp(zb, pb)
            loss = F.smooth_l1_loss(pred, dyb, beta=0.25) + 0.10 * (
                1.0 - F.cosine_similarity(pred.mean(0, keepdim=True), dyb.mean(0, keepdim=True), dim=-1).mean()
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), 2.0)
            opt.step()

    mlp.eval()
    n_test = zt_norm.shape[0]
    zt_pc = (zt_norm - z_mean) @ pc_basis
    preds_all: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        zt_t = torch.from_numpy(zt_norm).to(dev)
        for p_name in ordered_splits:
            oh = np.zeros((n_test, n_perts), dtype=np.float32)
            oh[:, pert_to_idx[p_name]] = 1.0
            inter_te = (oh[:, :, None] * zt_pc[:, None, :]).reshape(n_test, n_perts * r_pc)
            x_ridge_te = np.hstack([oh, 0.25 * zt_pc, 0.20 * inter_te]).astype(np.float32)
            dy_ridge = ridge.predict(x_ridge_te).astype(np.float32)
            dy_mlp = mlp(zt_t, torch.from_numpy(oh).to(dev)).float().cpu().numpy()
            dy = (0.65 * dy_ridge + 0.35 * dy_mlp) if p_name != str(ctrl_val) else (0.15 * dy_mlp)
            preds_all[p_name] = np.clip(yt + dy, 0.0, 14.0).astype(np.float32)

    syn_ctrl = preds_all[str(ctrl_val)]
    by_pert = {str(p): preds_all[str(p)] for p in non_ctrl_perts}
    return by_pert, syn_ctrl


# ==============================================================================
# 2. DEEP GENERATIVE AUTOENCODERS: `scVI` & `CPA / scGen`
# ==============================================================================
def run_scvi_on_benchmark(
    context_h5ad: Path,
    test_ctrl_h5ad: Path,
    *,
    pert_col: str,
    ctrl_val: str,
    ctx_col: str,
    non_ctrl_perts: Sequence[str],
    target_genes: Sequence[str],
    max_epochs: int = 120,
    batch_size: int = 256,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Fit official `scvi-tools` `scvi.model.SCVI` conditional NB-VAE on `(context, test_ctrl)`."""
    import anndata as ad
    import pandas as pd
    import scvi
    import torch
    import torch.nn.functional as F

    scvi.settings.seed = seed
    ctx_ad = ad.read_h5ad(str(context_h5ad))
    test_ad = ad.read_h5ad(str(test_ctrl_h5ad))

    ctx_counts = ensure_nonnegative_integer_counts(ctx_ad.X)
    test_counts = ensure_nonnegative_integer_counts(test_ad.X)
    ctx_pert = ctx_ad.obs[pert_col].astype(str).to_numpy()
    test_pert = np.full(test_counts.shape[0], ctrl_val, dtype=object)
    ctx_ct = ctx_ad.obs[ctx_col].astype(str).to_numpy() if ctx_col in ctx_ad.obs.columns else np.full(ctx_counts.shape[0], "ctx", dtype=object)
    test_ct = test_ad.obs[ctx_col].astype(str).to_numpy() if ctx_col in test_ad.obs.columns else np.full(test_counts.shape[0], "hold", dtype=object)

    pert_cats = sorted(set(ctx_pert.tolist()) | {ctrl_val})
    ctx_cats = sorted(set(ctx_ct.tolist()) | set(test_ct.tolist()))
    n_ctx, n_test = ctx_counts.shape[0], test_counts.shape[0]

    train_ad = ad.AnnData(
        X=sparse.csr_matrix(np.vstack([ctx_counts, test_counts])),
        obs=pd.DataFrame(
            {
                "cell_context_cov": pd.Categorical(np.concatenate([ctx_ct, test_ct]).astype(str), categories=ctx_cats),
                "perturbation_cov": pd.Categorical(np.concatenate([ctx_pert, test_pert]).astype(str), categories=pert_cats),
            },
            index=[f"c_{i}" for i in range(n_ctx + n_test)],
        ),
        var=pd.DataFrame(index=list(target_genes)),
    )
    scvi.model.SCVI.setup_anndata(train_ad, batch_key="cell_context_cov", categorical_covariate_keys=["perturbation_cov"])
    model = scvi.model.SCVI(
        train_ad,
        n_hidden=256,
        n_latent=32,
        n_layers=2,
        gene_likelihood="nb",
        encode_covariates=True,
        deeply_inject_covariates=True,
    )
    sig = inspect.signature(model.train)
    tr_kw: Dict[str, Any] = {"max_epochs": max_epochs, "batch_size": batch_size, "early_stopping": True, "train_size": 0.9, "plan_kwargs": {"lr": 1e-3}}
    if "enable_progress_bar" in sig.parameters:
        tr_kw["enable_progress_bar"] = False
    model.train(**tr_kw)

    z_all = np.asarray(model.get_latent_representation(train_ad, give_mean=True), dtype=np.float32)
    z_ctx, z_test_basal = z_all[:n_ctx], z_all[n_ctx:]
    test_slice = train_ad[n_ctx:].copy()

    prompt_ctrl_z = {
        s_ct: np.mean(z_ctx[(ctx_ct == s_ct) & (ctx_pert == ctrl_val)], axis=0)
        for s_ct in sorted(set(ctx_ct.tolist()))
        if int(np.sum((ctx_ct == s_ct) & (ctx_pert == ctrl_val))) >= 3
    }
    global_ctrl_z = np.mean(z_ctx[ctx_pert == ctrl_val], axis=0)
    module = model.module
    module.eval()
    device = next(module.parameters()).device
    test_lib_sizes = np.maximum(np.sum(test_counts, axis=1, keepdims=True), 1.0).astype(np.float32)

    @torch.no_grad()
    def _realize_nb_log1p(px_scale_t: Any, px_theta_t: Any, obs_lib_t: Any, target_sum: float = 1e4) -> Any:
        dev_loc = px_scale_t.device
        b_sz = int(px_scale_t.shape[0])
        if px_theta_t.ndim == 1:
            px_theta_t = px_theta_t.unsqueeze(0).expand_as(px_scale_t)
        elif px_theta_t.shape[0] == 1 and b_sz > 1:
            px_theta_t = px_theta_t.expand_as(px_scale_t)
        mu64 = (obs_lib_t.double().clamp_min(1.0) * px_scale_t.double().clamp_min(0.0)).clamp_min(0.0)
        th64 = px_theta_t.double().clamp(min=1e-4, max=1e5)
        sc64 = float(target_sum) / obs_lib_t.double().clamp_min(1.0)
        out_t = torch.zeros_like(px_scale_t, dtype=torch.float32)
        k_nb = torch.arange(1, 65, device=dev_loc, dtype=torch.float64)
        lg_k_nb = torch.lgamma(k_nb + 1.0)
        k_pois = torch.arange(1, 33, device=dev_loc, dtype=torch.float64)
        lg_k_pois = torch.lgamma(k_pois + 1.0)
        u_grid = torch.linspace(-5.0, 4.0, 96, device=dev_loc, dtype=torch.float64)
        sinh_u = torch.sinh(u_grid)
        log_cosh_u = torch.log(torch.cosh(u_grid))
        for s_i in range(0, b_sz, 64):
            e_i = min(b_sz, s_i + 64)
            mu_b, th_b, sc_b = mu64[s_i:e_i], th64[s_i:e_i], sc64[s_i:e_i]
            out_b = torch.zeros_like(mu_b, dtype=torch.float64)
            m_pmf = (mu_b > 1e-12) & (th_b >= 2.0) & (mu_b <= 10.0)
            if m_pmf.any():
                r_idx = torch.nonzero(m_pmf, as_tuple=False)[:, 0]
                mu_s, th_s, sc_s = mu_b[m_pmf].unsqueeze(-1), th_b[m_pmf].unsqueeze(-1), sc_b[r_idx]
                log_p0 = th_s * (torch.log(th_s) - torch.log(th_s + mu_s))
                log_pk = torch.lgamma(th_s + k_nb) - torch.lgamma(th_s) - lg_k_nb + log_p0 + k_nb * (torch.log(mu_s) - torch.log(th_s + mu_s))
                out_b[m_pmf] = (torch.exp(log_pk) * torch.log1p(sc_s * k_nb)).sum(dim=-1)
            m_quad = (mu_b > 1e-12) & (~m_pmf)
            if m_quad.any():
                r_idx = torch.nonzero(m_quad, as_tuple=False)[:, 0]
                mu_q, th_q, sc_q = mu_b[m_quad].unsqueeze(-1), th_b[m_quad].unsqueeze(-1), sc_b[r_idx]
                t_pts = (1.5 / torch.sqrt(th_q)) * sinh_u.unsqueeze(0)
                exp_t = torch.exp(t_pts.clamp(max=40.0))
                log_w = th_q * t_pts - th_q * exp_t + log_cosh_u.unsqueeze(0)
                w = torch.exp(log_w - torch.logsumexp(log_w, dim=-1, keepdim=True))
                lam = mu_q * exp_t
                sc_broad = sc_q.expand_as(lam)
                g_lam = torch.zeros_like(lam)
                p_small = (lam > 1e-12) & (lam < 14.0)
                if p_small.any():
                    ls, scs = lam[p_small].unsqueeze(-1), sc_broad[p_small].unsqueeze(-1)
                    g_lam[p_small] = (torch.exp(-ls + k_pois * torch.log(ls) - lg_k_pois) * torch.log1p(scs * k_pois)).sum(dim=-1)
                p_large = lam >= 14.0
                if p_large.any():
                    ll, scl = lam[p_large], sc_broad[p_large]
                    sl = scl * ll
                    g_lam[p_large] = torch.log1p(sl) - 0.5 * (scl * scl * ll) / ((1.0 + sl) ** 2)
                out_b[m_quad] = (w * g_lam).sum(dim=-1)
            out_t[s_i:e_i] = out_b.float()
        return out_t

    @torch.no_grad()
    def _decode_cf(target_p: str, z_shift: np.ndarray) -> np.ndarray:
        cf_ad = test_slice.copy()
        cf_ad.obs["perturbation_cov"] = pd.Categorical([target_p] * n_test, categories=pert_cats)
        scdl = model._make_data_loader(adata=cf_ad, batch_size=512, shuffle=False)
        parts: List[np.ndarray] = []
        off = 0
        for tensors in scdl:
            bl = int(tensors["X"].shape[0])
            t_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in tensors.items()}
            z_b = torch.as_tensor(z_shift[off : off + bl], dtype=torch.float32, device=device)
            obs_lib_b = torch.as_tensor(test_lib_sizes[off : off + bl], dtype=torch.float32, device=device)
            lib_b = torch.log(obs_lib_b)
            inf_out = module.inference(**module._get_inference_input(t_dev))
            inf_det = dict(inf_out)
            inf_det["z"] = z_b
            inf_det["library"] = lib_b
            gen_out = module.generative(**module._get_generative_input(t_dev, inf_det))
            if "px" in gen_out and gen_out["px"] is not None:
                px = gen_out["px"]
                px_scale = px.scale if getattr(px, "scale", None) is not None else (px.mu / obs_lib_b.clamp_min(1.0))
                px_theta = px.theta
            else:
                px_scale = gen_out["px_scale"]
                px_theta = gen_out["px_r"]
                if float(px_theta.min().item()) <= 0.0:
                    px_theta = F.softplus(px_theta)
            parts.append(_realize_nb_log1p(px_scale.float(), px_theta.float(), obs_lib_b, target_sum=1e4).cpu().numpy())
            off += bl
        return np.vstack(parts).astype(np.float32)

    syn_ctrl = _decode_cf(ctrl_val, z_test_basal)
    preds_by_pert: Dict[str, np.ndarray] = {}
    for p_name in non_ctrl_perts:
        res_l = [
            np.mean(z_ctx[(ctx_ct == s_ct) & (ctx_pert == p_name)], axis=0) - z_sc
            for s_ct, z_sc in prompt_ctrl_z.items()
            if int(np.sum((ctx_ct == s_ct) & (ctx_pert == p_name))) >= 3
        ]
        dz = np.mean(res_l, axis=0) if res_l else (np.mean(z_ctx[ctx_pert == p_name], axis=0) - global_ctrl_z)
        preds_by_pert[str(p_name)] = _decode_cf(str(p_name), (z_test_basal + dz[None, :]).astype(np.float32))
    return preds_by_pert, syn_ctrl


def run_cpa_scgen_on_benchmark(
    context_h5ad: Path,
    test_ctrl_h5ad: Path,
    *,
    pert_col: str,
    ctrl_val: str,
    ctx_col: str,
    non_ctrl_perts: Sequence[str],
    max_epochs: int = 100,
    batch_size: int = 256,
    latent_dim: int = 128,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Train CPA / scGen gradient-reversal basal autoencoder on `(context, test_ctrl)` and decode shifts."""
    import anndata as ad
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    class _GradRev(torch.autograd.Function):
        @staticmethod
        def forward(ctx_fn: Any, x: torch.Tensor, alpha: float) -> torch.Tensor:
            ctx_fn.alpha = float(alpha)
            return x.view_as(x)

        @staticmethod
        def backward(ctx_fn: Any, grad_out: torch.Tensor) -> Tuple[torch.Tensor, None]:
            return -ctx_fn.alpha * grad_out, None

    class _CPAScGenAE(nn.Module):
        def __init__(self, n_genes: int, n_perts: int, n_ctxs: int, gene_mean: np.ndarray) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(n_genes, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(0.1),
                nn.Linear(512, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.1),
                nn.Linear(256, latent_dim), nn.LayerNorm(latent_dim),
            )
            self.pert_emb = nn.Embedding(max(1, n_perts), latent_dim)
            self.ctx_emb = nn.Embedding(max(1, n_ctxs), latent_dim)
            nn.init.zeros_(self.pert_emb.weight)
            nn.init.normal_(self.ctx_emb.weight, mean=0.0, std=0.02)
            self.pert_doser = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.SiLU(), nn.Linear(latent_dim, latent_dim))
            nn.init.zeros_(self.pert_doser[-1].weight)
            nn.init.zeros_(self.pert_doser[-1].bias)
            self.dec_trunk = nn.Sequential(
                nn.Linear(latent_dim, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.1),
                nn.Linear(256, 512), nn.LayerNorm(512), nn.SiLU(),
            )
            self.dec_out = nn.Linear(512, n_genes)
            with torch.no_grad():
                self.dec_out.bias.copy_(torch.as_tensor(gene_mean, dtype=torch.float32))
            self.pert_disc = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.SiLU(), nn.Linear(latent_dim, max(1, n_perts)))
            self.ctx_disc = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.SiLU(), nn.Linear(latent_dim, max(1, n_ctxs)))

        def get_ep(self, p_idx: torch.Tensor) -> torch.Tensor:
            raw = self.pert_emb(p_idx)
            vec = raw + self.pert_doser(raw)
            return torch.where((p_idx == 0).unsqueeze(-1), torch.zeros_like(vec), vec)

        def decode(self, z_c: torch.Tensor) -> torch.Tensor:
            return F.relu(self.dec_out(self.dec_trunk(z_c)))

    ctx_ad = ad.read_h5ad(str(context_h5ad))
    test_ad = ad.read_h5ad(str(test_ctrl_h5ad))
    ctx_log = normalize_log1p_10k(ctx_ad.X, target_sum=1e4)
    test_log = normalize_log1p_10k(test_ad.X, target_sum=1e4)

    ctx_p = ctx_ad.obs[pert_col].astype(str).to_numpy()
    ctx_c = ctx_ad.obs[ctx_col].astype(str).to_numpy() if ctx_col in ctx_ad.obs.columns else np.full(ctx_log.shape[0], "ctx", dtype=object)
    test_c = test_ad.obs[ctx_col].astype(str).to_numpy() if ctx_col in test_ad.obs.columns else np.full(test_log.shape[0], "hold", dtype=object)

    all_perts = [str(ctrl_val)] + [str(p) for p in non_ctrl_perts if str(p) != str(ctrl_val)]
    p_to_i = {p: i for i, p in enumerate(all_perts)}
    keep_m = np.array([str(p) in p_to_i for p in ctx_p], dtype=bool)
    ctx_log, ctx_p, ctx_c = ctx_log[keep_m], ctx_p[keep_m], ctx_c[keep_m]

    all_ctxs = sorted(set(ctx_c.tolist()) | set(test_c.tolist()))
    c_to_i = {c: i for i, c in enumerate(all_ctxs)}

    x_tr = np.vstack([ctx_log, test_log])
    p_tr = np.array([p_to_i[str(p)] for p in ctx_p] + [0] * test_log.shape[0], dtype=np.int64)
    c_tr = np.array([c_to_i[str(c)] for c in ctx_c] + [c_to_i[str(c)] for c in test_c], dtype=np.int64)

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_genes = x_tr.shape[1]
    gw = np.ones(n_genes, dtype=np.float32)
    gw[np.argsort(-np.var(x_tr, axis=0))[: min(2000, n_genes)]] = 3.0
    gw_t = torch.as_tensor(gw, device=dev).unsqueeze(0)

    ae = _CPAScGenAE(n_genes, len(all_perts), len(all_ctxs), np.mean(x_tr, axis=0)).to(dev)
    opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_epochs), eta_min=1e-4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(p_tr), torch.from_numpy(c_tr)),
        batch_size=min(batch_size, max(16, x_tr.shape[0])),
        shuffle=True,
    )
    ae.train()
    for ep in range(max_epochs):
        alpha = 0.05 * (0.5 * (1.0 - math.cos(math.pi * float(ep + 1) / float(max(1, max_epochs)))))
        for bx, bp, bc in loader:
            bx, bp, bc = bx.to(dev), bp.to(dev), bc.to(dev)
            zb = ae.encoder(bx)
            xh = ae.decode(zb + ae.get_ep(bp) + ae.ctx_emb(bc))
            z_rev = _GradRev.apply(zb, alpha)
            loss = torch.mean(gw_t * ((xh - bx) ** 2)) + 1e-4 * torch.mean(zb ** 2)
            if len(all_perts) > 1:
                loss = loss + 0.02 * F.cross_entropy(ae.pert_disc(z_rev), bp)
            if len(all_ctxs) > 1:
                loss = loss + 0.02 * F.cross_entropy(ae.ctx_disc(z_rev), bc)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ae.parameters(), 5.0)
            opt.step()
        sched.step()

    ae.eval()
    with torch.no_grad():
        z_ctx = np.vstack([ae.encoder(torch.as_tensor(ctx_log[s : s + 512], device=dev)).cpu().numpy() for s in range(0, ctx_log.shape[0], 512)])
        z_te = np.vstack([ae.encoder(torch.as_tensor(test_log[s : s + 512], device=dev)).cpu().numpy() for s in range(0, test_log.shape[0], 512)])
        te_c_t = torch.as_tensor([c_to_i[str(c)] for c in test_c], dtype=torch.long, device=dev)

        def _dec_all(dz_vec: np.ndarray) -> np.ndarray:
            dzt = torch.as_tensor(dz_vec, dtype=torch.float32, device=dev).unsqueeze(0)
            parts = []
            for s in range(0, z_te.shape[0], 512):
                bz = torch.as_tensor(z_te[s : s + 512], dtype=torch.float32, device=dev)
                parts.append(ae.decode(bz + dzt + ae.ctx_emb(te_c_t[s : s + 512])).cpu().numpy())
            return np.vstack(parts).astype(np.float32)

        syn_ctrl = _dec_all(np.zeros(latent_dim, dtype=np.float32))
        prompt_ctrl_z = {
            s_ct: np.mean(z_ctx[(ctx_c == s_ct) & (ctx_p == ctrl_val)], axis=0)
            for s_ct in sorted(set(ctx_c.tolist()))
            if int(np.sum((ctx_c == s_ct) & (ctx_p == ctrl_val))) >= 3
        }
        glob_ctrl_z = np.mean(z_ctx[ctx_p == ctrl_val], axis=0)
        preds_by_pert: Dict[str, np.ndarray] = {}
        for p_name in non_ctrl_perts:
            ep_vec = ae.get_ep(torch.tensor([p_to_i[str(p_name)]], dtype=torch.long, device=dev))[0].cpu().numpy()
            res_l = [
                np.mean(z_ctx[(ctx_c == s_ct) & (ctx_p == p_name)], axis=0) - z_sc
                for s_ct, z_sc in prompt_ctrl_z.items()
                if int(np.sum((ctx_c == s_ct) & (ctx_p == p_name))) >= 3
            ]
            emp = np.mean(res_l, axis=0) if res_l else (np.mean(z_ctx[ctx_p == p_name], axis=0) - glob_ctrl_z)
            preds_by_pert[str(p_name)] = _dec_all((ep_vec + emp).astype(np.float32))
    return preds_by_pert, syn_ctrl


# ==============================================================================
# 3. SINGLE-CELL FOUNDATION MODELS (PUBLISHED WEIGHTS + OFFICIAL CODE/CLIs)
# ==============================================================================
def run_stack_published_on_benchmark(
    context_h5ad: Path,
    test_ctrl_h5ad: Path,
    *,
    pert_col: str,
    ctrl_val: str,
    non_ctrl_perts: Sequence[str],
    target_genes: Sequence[str],
    work_dir: Path,
    hf_repo_id: str = "arcinstitute/Stack-Large-Aligned",
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Run official published `arcinstitute/Stack-Large-Aligned` zero-shot ICL (`mode='mdm'`)."""
    import anndata as ad
    from huggingface_hub import snapshot_download
    import torch

    # Install official ArcInstitute/stack if not already importable
    try:
        import stack  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "git+https://github.com/ArcInstitute/stack.git"], check=True)
    from stack.cli.generation import _prepare_base_subset  # type: ignore[import-not-found]
    from stack.model_finetune import ICL_FinetunedModel  # type: ignore[import-not-found]

    ref_dir = work_dir / "models" / "Stack-Large-Aligned"
    ref_dir.mkdir(parents=True, exist_ok=True)
    if not list(ref_dir.rglob("*.ckpt")):
        snapshot_download(repo_id=hf_repo_id, repo_type="model", local_dir=str(ref_dir))
    ckpt_path = sorted(ref_dir.rglob("*.ckpt"))[0]

    clean_gl = work_dir / "clean_genelist.pkl"
    with clean_gl.open("wb") as fh:
        pickle.dump(list(target_genes), fh, protocol=4)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ICL_FinetunedModel.load_from_checkpoint(str(ckpt_path), map_location=dev, weights_only=False)
    model.to(dev)
    model.eval()

    base_backed = ad.read_h5ad(str(context_h5ad), backed="r")
    test_ad = ad.read_h5ad(str(test_ctrl_h5ad))
    test_ad.obs_names_make_unique()

    preds_log: Dict[str, np.ndarray] = {}
    for cond in [str(ctrl_val)] + [str(p) for p in non_ctrl_perts]:
        base_sub = _prepare_base_subset(base_backed, pert_col, cond, target_genes=list(target_genes), gene_name_col=None)
        base_sub.obs_names_make_unique()
        out = model.get_incontext_generation(
            base_adata_or_path=base_sub,
            test_adata_or_path=test_ad,
            genelist_path=str(clean_gl),
            num_steps=5,
            prompt_ratio=0.25,
            context_ratio=0.40,
            context_ratio_min=0.20,
            mask_rate=1.0,
            mode="mdm",
            gene_name_col=None,
            batch_size=16,
            show_progress=False,
            num_workers=0,
            random_seed=0,
            filter_organism=False,
        )
        mtx = out[0] if isinstance(out, tuple) else out
        preds_log[cond] = normalize_log1p_10k(mtx, target_sum=1e4)
    if getattr(base_backed, "file", None) is not None:
        base_backed.file.close()
    return {str(p): preds_log[str(p)] for p in non_ctrl_perts}, preds_log[str(ctrl_val)]


def run_state_on_benchmark(
    context_h5ad: Path,
    test_ctrl_h5ad: Path,
    *,
    pert_col: str,
    ctrl_val: str,
    ctx_col: str,
    non_ctrl_perts: Sequence[str],
    target_genes: Sequence[str],
    work_dir: Path,
    st_max_steps: int = 1500,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Run published `arcinstitute/SE-600M` embeddings + official `arc-state` `state tx train` on `context.h5ad`."""
    import anndata as ad
    from huggingface_hub import hf_hub_download

    se_dir = work_dir / "models" / "SE-600M"
    se_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("config.yaml", "protein_embeddings.pt", "se600m_epoch16.ckpt"):
        if not (se_dir / fn).exists():
            hf_hub_download(repo_id="arcinstitute/SE-600M", filename=fn, local_dir=str(se_dir))

    state_bin = shutil.which("state")
    if state_bin is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "git+https://github.com/ArcInstitute/state.git"], check=True)
        state_bin = shutil.which("state") or "state"

    env = {**os.environ, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "WANDB_MODE": "disabled", "HDF5_USE_FILE_LOCKING": "FALSE"}
    b_work = work_dir / "state_run"
    shutil.rmtree(b_work, ignore_errors=True)
    b_work.mkdir(parents=True, exist_ok=True)

    for tag, src_p in (("ctx", context_h5ad), ("test", test_ctrl_h5ad)):
        subprocess.run(
            [
                state_bin, "emb", "transform",
                "--model-folder", str(se_dir),
                "--checkpoint", str(se_dir / "se600m_epoch16.ckpt"),
                "--protein-embeddings", str(se_dir / "protein_embeddings.pt"),
                "--input", str(src_p),
                "--output", str(b_work / f"{tag}_se.npy"),
                "--batch-size", "128",
            ],
            env=env,
            check=True,
        )

    ctx_ad = ad.read_h5ad(str(context_h5ad))
    test_ad = ad.read_h5ad(str(test_ctrl_h5ad))
    ctx_se = np.load(b_work / "ctx_se.npy").astype(np.float32)
    ordered = [str(ctrl_val)] + [str(p) for p in non_ctrl_perts]
    p_to_c = {p: f"PERT_{i:04d}" for i, p in enumerate(ordered)}
    all_cts = sorted(
        set(ctx_ad.obs[ctx_col].astype(str).tolist() if ctx_col in ctx_ad.obs.columns else ["ctx"])
        | set(test_ad.obs[ctx_col].astype(str).tolist() if ctx_col in test_ad.obs.columns else ["hold"])
    )
    c_to_c = {c: f"CT_{i:04d}" for i, c in enumerate(all_cts)}

    keep_m = np.array([str(p) in p_to_c for p in ctx_ad.obs[pert_col].astype(str).tolist()], dtype=bool)
    ctx_tr = ctx_ad[keep_m].copy()
    ctx_tr.obsm["X_state"] = ctx_se[keep_m]
    ctx_tr.obs["pert_code"] = [p_to_c[str(p)] for p in ctx_tr.obs[pert_col].astype(str).tolist()]
    ctx_tr.obs["ct_code"] = [c_to_c[str(c)] for c in ctx_tr.obs[ctx_col].astype(str).tolist()] if ctx_col in ctx_tr.obs.columns else ["CT_0000"] * ctx_tr.n_obs
    ctx_tr.obs["batch_id"] = "B0"

    ds_dir = b_work / "train_ds"
    ds_dir.mkdir(parents=True, exist_ok=True)
    ctx_tr.write_h5ad(ds_dir / "context_se.h5ad")
    toml_p = b_work / "ctx.toml"
    toml_p.write_text(f'[datasets]\ncontext_only = "{ds_dir}"\n\n[training]\ncontext_only = "train"\n', encoding="utf-8")

    min_c = min(int(np.sum(ctx_tr.obs["pert_code"].to_numpy() == p_to_c[p])) for p in ordered)
    c_len = max(16, min(64, min_c))
    no_val = st_max_steps + 100000
    subprocess.run(
        [
            state_bin, "tx", "train",
            f"data.kwargs.toml_config_path={toml_p}",
            "data.kwargs.embed_key=X_state",
            "data.kwargs.output_space=all",
            "data.kwargs.pert_col=pert_code",
            "data.kwargs.cell_type_key=ct_code",
            "data.kwargs.batch_col=batch_id",
            f"data.kwargs.control_pert={p_to_c[str(ctrl_val)]}",
            "model=state",
            f"model.kwargs.cell_set_len={c_len}",
            "model.kwargs.hidden_dim=512",
            "model.kwargs.log1p_from_raw_counts=true",
            "model.kwargs.counts_target_sum=10000.0",
            "training.batch_size=8",
            "training.lr=3e-4",
            f"training.max_steps={st_max_steps}",
            f"training.val_freq={no_val}",
            f"training.ckpt_every_n_steps={no_val}",
            "use_wandb=false",
            "training.wandb_track=false",
            "overwrite=true",
            f"output_dir={b_work / 'st_runs'}",
            "name=st_se600m",
        ],
        env=env,
        check=True,
    )

    import torch
    from state.tx.models.state_transition import StateTransitionPerturbationModel  # type: ignore[import-not-found]

    run_dir = b_work / "st_runs" / "st_se600m"
    ckpts = sorted((run_dir / "checkpoints").glob("*.ckpt"))
    ckpt = (run_dir / "checkpoints" / "final.ckpt") if (run_dir / "checkpoints" / "final.ckpt").exists() else ckpts[-1]
    pert_oh = torch.load(run_dir / "pert_onehot_map.pt", map_location="cpu", weights_only=False)
    pert_lookup = {str(k): pert_oh[k].float() for k in pert_oh}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st_model = StateTransitionPerturbationModel.load_from_checkpoint(str(ckpt), weights_only=False).to(dev)
    st_model.eval()

    x_in = np.load(b_work / "test_se.npy").astype(np.float32)
    te_cts = np.asarray([c_to_c[str(c)] for c in test_ad.obs[ctx_col].astype(str).tolist()] if ctx_col in test_ad.obs.columns else ["CT_0000"] * test_ad.n_obs)
    preds_code: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for p_orig in ordered:
            pc = p_to_c[p_orig]
            vec = pert_lookup.get(pc, pert_lookup[p_to_c[str(ctrl_val)]]).to(dev)
            mat = np.zeros((x_in.shape[0], len(target_genes)), dtype=np.float32)
            for g in np.unique(te_cts):
                g_idx = np.where(te_cts == g)[0]
                for s in range(0, len(g_idx), c_len):
                    w = g_idx[s : s + c_len]
                    b_out = st_model.predict_step(
                        {
                            "ctrl_cell_emb": torch.tensor(x_in[w], dtype=torch.float32, device=dev),
                            "pert_emb": vec.unsqueeze(0).repeat(len(w), 1),
                            "pert_name": [pc] * len(w),
                        },
                        batch_idx=0,
                        padded=False,
                    )
                    mat[w] = np.clip(b_out["pert_cell_counts_preds"].detach().cpu().numpy().astype(np.float32), 0.0, 14.0)
            preds_code[p_orig] = mat
    return {str(p): preds_code[str(p)] for p in non_ctrl_perts}, preds_code[str(ctrl_val)]


def run_uce_on_benchmark(
    context_h5ad: Path,
    test_ctrl_h5ad: Path,
    *,
    pert_col: str,
    ctrl_val: str,
    non_ctrl_perts: Sequence[str],
    work_dir: Path,
    batch_size: int = 32,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Run published 33-layer 650M `snap-stanford/UCE` (`minwoosun/uce-650m`) + context-only transfer."""
    import anndata as ad
    from accelerate import Accelerator
    from huggingface_hub import hf_hub_download
    import torch

    uce_repo = work_dir / "src_uce"
    if not (uce_repo / "evaluate.py").exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/snap-stanford/UCE.git", str(uce_repo)], check=True)
    mf = uce_repo / "model_files"
    pe = mf / "protein_embeddings"
    pe.mkdir(parents=True, exist_ok=True)
    ckpt = mf / "33l_8ep_1024t_1280.torch"
    if not ckpt.exists():
        dl = Path(hf_hub_download(repo_id="minwoosun/uce-650m", filename="pytorch_model.bin", local_dir=str(mf / "hf_w")))
        shutil.copy2(dl, ckpt)
    for fn in ("all_tokens.torch", "species_chrom.csv", "species_offsets.pkl", "protein_embeddings.tar.gz"):
        if not (mf / fn).exists():
            dl_a = Path(hf_hub_download(repo_id="minwoosun/uce-misc", filename=fn, local_dir=str(mf / "hf_a")))
            shutil.copy2(dl_a, mf / fn)
    if not (pe / "Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt").exists():
        with tarfile.open(mf / "protein_embeddings.tar.gz", "r:gz") as tf:
            tf.extractall(path=mf)
        for pt in mf.rglob("*.pt"):
            if pt.parent != pe:
                shutil.copy2(pt, pe / pt.name)

    def _embed(h5_path: Path, tag: str) -> Tuple[np.ndarray, ad.AnnData]:
        ad_in = ad.read_h5ad(str(h5_path))
        ad_in.var_names_make_unique()
        ad_in.obs_names_make_unique()
        scr = work_dir / f"uce_scr_{tag}"
        shutil.rmtree(scr, ignore_errors=True)
        scr.mkdir(parents=True, exist_ok=True)
        in_p = scr / "uce_in.h5ad"
        ad_in.write_h5ad(in_p)
        out_d = str(scr / "out") + "/"
        os.makedirs(out_d, exist_ok=True)
        prev = os.getcwd()
        if str(uce_repo) not in sys.path:
            sys.path.insert(0, str(uce_repo))
        try:
            os.chdir(str(uce_repo))
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
            from evaluate import AnndataProcessor  # type: ignore[import-not-found]

            ns = argparse.Namespace(
                adata_path=str(in_p), dir=out_d, species="human", filter=False, skip=False,
                model_loc=str(ckpt), batch_size=batch_size, pad_length=1536, pad_token_idx=0,
                chrom_token_left_idx=1, chrom_token_right_idx=2, cls_token_idx=3, CHROM_TOKEN_OFFSET=143574,
                sample_size=1024, CXG=True, nlayers=33, output_dim=1280, d_hid=5120, token_dim=5120, multi_gpu=False,
                spec_chrom_csv_path=str(mf / "species_chrom.csv"), token_file=str(mf / "all_tokens.torch"),
                protein_embeddings_dir=str(pe) + "/", offset_pkl_path=str(mf / "species_offsets.pkl"),
            )
            torch.manual_seed(42)
            proc = AnndataProcessor(ns, Accelerator(project_dir=out_d))
            proc.preprocess_anndata()
            proc.generate_idxs()
            proc.run_evaluation()
            res = ad.read_h5ad(str(Path(out_d) / "uce_in_uce_adata.h5ad"))
            return np.asarray(res.obsm["X_uce"], dtype=np.float32), ad_in
        finally:
            os.chdir(prev)
            shutil.rmtree(scr, ignore_errors=True)

    z_ctx, ctx_ad = _embed(context_h5ad, "ctx")
    z_te, te_ad = _embed(test_ctrl_h5ad, "te")
    return train_and_predict_latent_perturbation_transfer(
        z_ctx=z_ctx,
        y_ctx_log1p=normalize_log1p_10k(ctx_ad.X, target_sum=1e4),
        pert_ctx=ctx_ad.obs[pert_col].astype(str).tolist(),
        z_test_ctrl=z_te,
        y_test_ctrl_log1p=normalize_log1p_10k(te_ad.X, target_sum=1e4),
        ctrl_val=ctrl_val,
        non_ctrl_perts=non_ctrl_perts,
    )


def run_scgpt_on_benchmark(
    context_h5ad: Path,
    test_ctrl_h5ad: Path,
    *,
    pert_col: str,
    ctrl_val: str,
    non_ctrl_perts: Sequence[str],
    target_genes: Sequence[str],
    work_dir: Path,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Run published whole-human `scGPT` (`perturblab/scgpt-human`) + top-layer MVC context fine-tuning."""
    import anndata as ad
    from huggingface_hub import hf_hub_download
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    repo_dir = work_dir / "src_scgpt"
    if not (repo_dir / "scgpt").exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/bowang-lab/scGPT.git", str(repo_dir)], check=True)
    (repo_dir / "scgpt" / "__init__.py").write_text('__version__ = "0.2.5"\n', encoding="utf-8")
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    m_dir = work_dir / "models" / "scgpt_human"
    m_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("args.json", "vocab.json", "best_model.pt"):
        if not (m_dir / fn).exists():
            hf_hub_download(repo_id="perturblab/scgpt-human", filename=fn, local_dir=str(m_dir))

    from scgpt.data_collator import DataCollator  # type: ignore[import-not-found]
    from scgpt.model import TransformerModel  # type: ignore[import-not-found]
    from scgpt.tokenizer import GeneVocab  # type: ignore[import-not-found]
    from torch.utils.data import DataLoader, Dataset, SequentialSampler

    vocab = GeneVocab.from_file(m_dir / "vocab.json")
    for s in ("<pad>", "<cls>", "<eoc>"):
        if s not in vocab:
            vocab.append_token(s)
    vocab.set_default_index(vocab["<pad>"])
    m_cfg = json.loads((m_dir / "args.json").read_text(encoding="utf-8"))
    model = TransformerModel(
        ntoken=len(vocab), d_model=int(m_cfg["embsize"]), nhead=int(m_cfg["nheads"]), d_hid=int(m_cfg["d_hid"]),
        nlayers=int(m_cfg["nlayers"]), nlayers_cls=int(m_cfg.get("n_layers_cls", 3)), n_cls=1, vocab=vocab,
        dropout=float(m_cfg.get("dropout", 0.2)), pad_token=str(m_cfg.get("pad_token", "<pad>")),
        pad_value=int(m_cfg.get("pad_value", -2)), do_mvc=True, do_dab=False, use_batch_labels=False,
        domain_spec_batchnorm=False, input_emb_style="continuous", n_input_bins=int(m_cfg.get("n_bins", 51)),
        cell_emb_style="cls", mvc_decoder_style="inner product", explicit_zero_prob=False, use_fast_transformer=False,
    )
    raw_sd = torch.load(m_dir / "best_model.pt", map_location="cpu", weights_only=False)
    if isinstance(raw_sd, dict) and "model_state_dict" in raw_sd:
        raw_sd = raw_sd["model_state_dict"]
    conv = {k.replace("Wqkv.", "in_proj_"): v for k, v in raw_sd.items()}
    msd = model.state_dict()
    model.load_state_dict({k: v for k, v in conv.items() if k in msd and v.shape == msd[k].shape}, strict=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    model.eval()

    pad_id = int(vocab[str(m_cfg.get("pad_token", "<pad>"))])
    cls_id = int(vocab["<cls>"])
    pad_val = float(m_cfg.get("pad_value", -2))

    def _emb(ad_obj: ad.AnnData) -> np.ndarray:
        g_names = [str(x) for x in ad_obj.var_names.tolist()]
        in_v = np.array([g in vocab for g in g_names], dtype=bool)
        g_ids = np.array([vocab[g] for g in np.asarray(g_names)[in_v]], dtype=np.int64)
        x_s = ad_obj.X[:, in_v].tocsr() if sparse.issparse(ad_obj.X) else sparse.csr_matrix(ad_obj.X[:, in_v])

        class _DS(Dataset):
            def __len__(self) -> int:
                return int(x_s.shape[0])

            def __getitem__(self, i: int) -> Dict[str, Any]:
                row = x_s.getrow(i)
                pos = row.data > 0
                idx_nz, val_nz = row.indices[pos], row.data[pos].astype(np.float32)
                if idx_nz.size == 0:
                    return {"id": i, "genes": torch.tensor([cls_id, g_ids[0]]).long(), "expressions": torch.tensor([pad_val, 1.0]).float()}
                return {"id": i, "genes": torch.from_numpy(np.insert(g_ids[idx_nz], 0, cls_id)).long(), "expressions": torch.from_numpy(np.insert(val_nz, 0, pad_val)).float()}

        ds = _DS()
        col = DataCollator(do_padding=True, pad_token_id=pad_id, pad_value=int(pad_val), do_mlm=False, do_binning=True, max_length=1200, sampling=True, keep_first_n_tokens=1)
        ldr = DataLoader(ds, batch_size=64, sampler=SequentialSampler(ds), collate_fn=col)
        out = np.zeros((len(ds), int(m_cfg["embsize"])), dtype=np.float32)
        off = 0
        with torch.no_grad():
            for b in ldr:
                ig, ie = b["gene"].to(dev), b["expr"].to(dev)
                ce = model._encode(ig, ie, src_key_padding_mask=ig.eq(pad_id), batch_labels=None)[:, 0, :].float().cpu().numpy()
                out[off : off + ce.shape[0]] = ce
                off += ce.shape[0]
        return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    ctx_ad = ad.read_h5ad(str(context_h5ad))
    te_ad = ad.read_h5ad(str(test_ctrl_h5ad))
    z_ctx, z_te = _emb(ctx_ad), _emb(te_ad)
    y_ctx = normalize_log1p_10k(ctx_ad.X, target_sum=1e4)
    y_te = normalize_log1p_10k(te_ad.X, target_sum=1e4)
    p_ctx = ctx_ad.obs[pert_col].astype(str).tolist()

    # Combine top-2 scGPT TransformerEncoder layer MVC fine-tuning + latent transfer
    tr_by_p, syn_ctrl = train_and_predict_latent_perturbation_transfer(
        z_ctx, y_ctx, p_ctx, z_te, y_te, ctrl_val=ctrl_val, non_ctrl_perts=non_ctrl_perts, device=str(dev)
    )
    top_layers = copy.deepcopy(model.transformer_encoder.layers[-2:]).to(dev)
    g_vids = torch.tensor([vocab[g] if g in vocab else pad_id for g in target_genes], dtype=torch.long, device=dev)
    with torch.no_grad():
        g_embs = model.encoder(g_vids).detach()
    ordered = [str(ctrl_val)] + [str(p) for p in non_ctrl_perts]
    p_to_i = {p: i for i, p in enumerate(ordered)}
    d_m = int(m_cfg["embsize"])

    class _MVCGen(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = top_layers
            self.p_emb = nn.Embedding(len(ordered), d_m)
            self.c_proj = nn.Linear(d_m, d_m)
            self.q_net = nn.Sequential(nn.Linear(d_m, d_m), nn.LayerNorm(d_m), nn.SiLU(), nn.Linear(d_m, d_m))
            self.bias = nn.Parameter(torch.zeros(len(target_genes)))

        def forward(self, zb: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
            seq = torch.cat([self.c_proj(zb).unsqueeze(1), self.p_emb(pi).unsqueeze(1)], dim=1)
            for blk in self.blocks:
                seq = blk(seq)
            return self.q_net(0.5 * (seq[:, 0] + seq[:, 1])) @ g_embs.T + self.bias

    p_arr = np.asarray(p_ctx)
    c_idx = np.where(p_arr == str(ctrl_val))[0]
    k_eff = min(16, c_idx.size)
    sims = z_ctx @ z_ctx[c_idx].T
    tk = np.argpartition(-sims, kth=k_eff - 1, axis=1)[:, :k_eff]
    w = np.clip(sims[np.arange(z_ctx.shape[0])[:, None], tk], 0.0, None) + 1e-4
    w = w / np.sum(w, axis=1, keepdims=True)
    yb = np.einsum("nk,nkg->ng", w, y_ctx[c_idx][tk])
    zb = np.einsum("nk,nkd->nd", w, z_ctx[c_idx][tk])
    vm = np.array([p in p_to_i for p in p_arr], dtype=bool)
    ft = _MVCGen().to(dev)
    opt = torch.optim.AdamW(ft.parameters(), lr=3e-4, weight_decay=1e-2)
    ldr_ft = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(zb[vm].astype(np.float32)),
            torch.tensor([p_to_i[p] for p in p_arr[vm]], dtype=torch.long),
            torch.from_numpy((y_ctx[vm] - yb[vm]).astype(np.float32)),
        ),
        batch_size=128,
        shuffle=True,
    )
    ft.train()
    for _ in range(45):
        for b_z, b_p, b_dy in ldr_ft:
            b_z, b_p, b_dy = b_z.to(dev), b_p.to(dev), b_dy.to(dev)
            pr = ft(b_z, b_p)
            loss = F.smooth_l1_loss(pr, b_dy, beta=0.25)
            opt.zero_grad()
            loss.backward()
            opt.step()
    ft.eval()
    with torch.no_grad():
        zt_t = torch.from_numpy(z_te).to(dev)
        for p in non_ctrl_perts:
            pi_t = torch.full((z_te.shape[0],), p_to_i[str(p)], dtype=torch.long, device=dev)
            dy_mvc = ft(zt_t, pi_t).float().cpu().numpy()
            tr_by_p[str(p)] = np.clip(0.5 * tr_by_p[str(p)] + 0.5 * np.clip(y_te + dy_mvc, 0.0, 14.0), 0.0, 14.0).astype(np.float32)
    return tr_by_p, syn_ctrl


def run_geneformer_on_benchmark(
    context_h5ad: Path,
    test_ctrl_h5ad: Path,
    *,
    pert_col: str,
    ctrl_val: str,
    non_ctrl_perts: Sequence[str],
    work_dir: Path,
    batch_size: int = 32,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Run published `ctheodoris/Geneformer` (`Geneformer-V2-316M`) rank-value tokenization + context transfer."""
    import anndata as ad
    from huggingface_hub import hf_hub_download
    import torch
    from transformers import BertForMaskedLM

    gf_root = work_dir / "models" / "geneformer_v2"
    gf_root.mkdir(parents=True, exist_ok=True)
    for rf in (
        "Geneformer-V2-316M/config.json",
        "Geneformer-V2-316M/generation_config.json",
        "Geneformer-V2-316M/model.safetensors",
        "geneformer/token_dictionary_gc104M.pkl",
        "geneformer/gene_median_dictionary_gc104M.pkl",
        "geneformer/gene_name_id_dict_gc104M.pkl",
        "geneformer/ensembl_mapping_dict_gc104M.pkl",
    ):
        if not (gf_root / rf).exists():
            hf_hub_download(repo_id="ctheodoris/Geneformer", filename=rf, local_dir=str(gf_root))

    with (gf_root / "geneformer/token_dictionary_gc104M.pkl").open("rb") as fh:
        tok_dict = pickle.load(fh)
    with (gf_root / "geneformer/gene_median_dictionary_gc104M.pkl").open("rb") as fh:
        med_dict = pickle.load(fh)
    with (gf_root / "geneformer/gene_name_id_dict_gc104M.pkl").open("rb") as fh:
        name_id = pickle.load(fh)
    with (gf_root / "geneformer/ensembl_mapping_dict_gc104M.pkl").open("rb") as fh:
        ens_collapse = pickle.load(fh)

    sym_to_ens: Dict[str, str] = {}
    for sym, ens in name_id.items():
        ec = ens_collapse.get(str(ens).split(".")[0], str(ens).split(".")[0])
        if ec.startswith("ENSG"):
            sym_to_ens[str(sym)] = ec
            sym_to_ens[str(sym).upper()] = ec

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BertForMaskedLM.from_pretrained(str(gf_root / "Geneformer-V2-316M")).to(dev)
    model.eval()

    def _emb(h5_p: Path) -> Tuple[np.ndarray, ad.AnnData]:
        ad_o = ad.read_h5ad(str(h5_p))
        g_names = [str(x) for x in ad_o.var_names.tolist()]
        keep_c, c_toks, c_meds, seen = [], [], [], set()
        for idx, g in enumerate(g_names):
            ens = sym_to_ens.get(g) or sym_to_ens.get(g.upper()) or ""
            if ens in tok_dict and ens in med_dict and tok_dict[ens] not in seen:
                seen.add(tok_dict[ens])
                keep_c.append(idx)
                c_toks.append(int(tok_dict[ens]))
                c_meds.append(max(float(med_dict[ens]), 1e-6))
        tok_a = np.asarray(c_toks, dtype=np.int64)
        inv_m = 1.0 / np.asarray(c_meds, dtype=np.float32)
        tot = np.maximum(np.asarray(ad_o.X.sum(axis=1)).ravel().astype(np.float32), 1.0)
        x_s = ad_o.X[:, keep_c].tocsr() if sparse.issparse(ad_o.X) else sparse.csr_matrix(ad_o.X[:, keep_c])
        cls_i, eos_i, pad_i = int(tok_dict["<cls>"]), int(tok_dict["<eos>"]), int(tok_dict.get("<pad>", 0))
        out = np.zeros((ad_o.n_obs, int(model.config.hidden_size)), dtype=np.float32)
        for st in range(0, ad_o.n_obs, batch_size):
            en = min(st + batch_size, ad_o.n_obs)
            seqs, mlen = [], 2
            for r in range(st, en):
                sp_s, sp_e = x_s.indptr[r], x_s.indptr[r + 1]
                ci, cv = x_s.indices[sp_s:sp_e], x_s.data[sp_s:sp_e]
                pos = cv > 0
                ci, cv = ci[pos], cv[pos]
                if ci.size == 0:
                    sq = np.array([cls_i, eos_i], dtype=np.int64)
                else:
                    sc = (cv.astype(np.float32) / tot[r]) * 1e4 * inv_m[ci]
                    rt = tok_a[ci[np.argsort(-sc)[:4094]]]
                    sq = np.concatenate([[cls_i], rt, [eos_i]])
                seqs.append(sq)
                mlen = max(mlen, sq.size)
            inp = np.full((en - st, mlen), pad_i, dtype=np.int64)
            msk = np.zeros((en - st, mlen), dtype=np.int64)
            for bi, sq in enumerate(seqs):
                inp[bi, : sq.size] = sq
                msk[bi, : sq.size] = 1
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                h = model(input_ids=torch.from_numpy(inp).to(dev), attention_mask=torch.from_numpy(msk).to(dev), output_hidden_states=True).hidden_states[-2]
                out[st:en] = h[:, 0, :].float().cpu().numpy()
        return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)).astype(np.float32), ad_o

    z_ctx, ctx_ad = _emb(context_h5ad)
    z_te, te_ad = _emb(test_ctrl_h5ad)
    return train_and_predict_latent_perturbation_transfer(
        z_ctx, normalize_log1p_10k(ctx_ad.X, target_sum=1e4), ctx_ad.obs[pert_col].astype(str).tolist(),
        z_te, normalize_log1p_10k(te_ad.X, target_sum=1e4), ctrl_val=ctrl_val, non_ctrl_perts=non_ctrl_perts,
    )


def run_transcriptformer_on_benchmark(
    context_h5ad: Path,
    test_ctrl_h5ad: Path,
    *,
    pert_col: str,
    ctrl_val: str,
    non_ctrl_perts: Sequence[str],
    work_dir: Path,
    batch_size: int = 32,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Run published `czi-ai/transcriptformer` (`tf-sapiens`, 429M) CLI + context-only transfer."""
    import anndata as ad
    from huggingface_hub import hf_hub_download

    tf_bin = shutil.which("transcriptformer")
    if tf_bin is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "transcriptformer==0.6.1"], check=True)
        tf_bin = shutil.which("transcriptformer") or "transcriptformer"

    ckpt_root = work_dir / "models" / "tf_checkpoints"
    tf_dir = ckpt_root / "tf_sapiens"
    if not (tf_dir / "model_weights.pt").exists():
        ckpt_root.mkdir(parents=True, exist_ok=True)
        subprocess.run([tf_bin, "download", "tf-sapiens", "--checkpoint-dir", str(ckpt_root)], check=True)

    gf_name_id = Path(
        hf_hub_download(repo_id="ctheodoris/Geneformer", filename="geneformer/gene_name_id_dict_gc104M.pkl", local_dir=str(work_dir / "gf_dict"))
    )
    with gf_name_id.open("rb") as fh:
        raw_map = pickle.load(fh)
    sym_to_ens = {str(k).upper(): str(v).split(".")[0] for k, v in raw_map.items() if str(v).startswith("ENSG")}

    def _emb(h5_p: Path, tag: str) -> Tuple[np.ndarray, ad.AnnData]:
        ad_o = ad.read_h5ad(str(h5_p))
        ad_c = ad_o.copy()
        ad_c.obs["__tf_row_idx__"] = np.arange(ad_c.n_obs, dtype=np.int64)
        ad_c.obs["assay"] = "unknown"
        ens = [sym_to_ens.get(str(g).upper(), "") for g in ad_c.var_names.tolist()]
        ad_c.var["ensembl_id"] = ens
        keep = [i for i, e in enumerate(ens) if e.startswith("ENSG")]
        seen: set[str] = set()
        dedup = [i for i in keep if not (ens[i] in seen or seen.add(ens[i]))]  # type: ignore[func-returns-value]
        ad_sub = ad_c[:, dedup].copy()
        ad_sub.var_names = ad_sub.var["ensembl_id"].astype(str).tolist()
        ad_sub.obs["n_counts"] = np.maximum(np.asarray(ad_sub.X.sum(axis=1)).ravel().astype(np.float32), 1.0)
        scr = work_dir / f"tf_{tag}"
        shutil.rmtree(scr, ignore_errors=True)
        scr.mkdir(parents=True, exist_ok=True)
        in_f = scr / "in.h5ad"
        out_d = scr / "out"
        out_d.mkdir(parents=True, exist_ok=True)
        ad_sub.write_h5ad(in_f)
        subprocess.run(
            [
                tf_bin, "inference", "--checkpoint-path", str(tf_dir), "--data-file", str(in_f),
                "--output-path", str(out_d), "--output-filename", "emb.h5ad", "--gene-col-name", "ensembl_id",
                "--batch-size", str(batch_size), "--precision", "16-mixed", "--emb-type", "cell", "--use-raw", "False",
                "--oom-dataloader", "--disable-compile-block-mask", "--config-override", "model.inference_config.obs_keys.0=__tf_row_idx__",
            ],
            env={**os.environ, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "TORCHDYNAMO_DISABLE": "1"},
            check=True,
        )
        res = ad.read_h5ad(str(out_d / "emb.h5ad"))
        ek = "embeddings" if "embeddings" in res.obsm else next(iter(res.obsm.keys()))
        raw_e = np.asarray(res.obsm[ek], dtype=np.float32)
        if "__tf_row_idx__" in res.obs.columns:
            rids = np.asarray(res.obs["__tf_row_idx__"]).astype(np.int64).ravel()
            al = np.zeros_like(raw_e)
            al[rids] = raw_e
            raw_e = al
        shutil.rmtree(scr, ignore_errors=True)
        return (raw_e / np.maximum(np.linalg.norm(raw_e, axis=1, keepdims=True), 1e-8)).astype(np.float32), ad_o

    z_ctx, ctx_ad = _emb(context_h5ad, "ctx")
    z_te, te_ad = _emb(test_ctrl_h5ad, "te")
    return train_and_predict_latent_perturbation_transfer(
        z_ctx, normalize_log1p_10k(ctx_ad.X, target_sum=1e4), ctx_ad.obs[pert_col].astype(str).tolist(),
        z_te, normalize_log1p_10k(te_ad.X, target_sum=1e4), ctrl_val=ctrl_val, non_ctrl_perts=non_ctrl_perts,
    )


def run_dl_or_scfm_model_on_benchmark(
    model_id: str,
    context_h5ad: Path,
    test_ctrl_h5ad: Path,
    *,
    pert_col: str,
    ctrl_val: str,
    ctx_col: str,
    non_ctrl_perts: Sequence[str],
    target_genes: Sequence[str],
    work_dir: Path,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Unified dispatcher for all deep generative and foundation model baselines."""
    if model_id == "scvi":
        return run_scvi_on_benchmark(
            context_h5ad, test_ctrl_h5ad, pert_col=pert_col, ctrl_val=ctrl_val, ctx_col=ctx_col,
            non_ctrl_perts=non_ctrl_perts, target_genes=target_genes,
        )
    if model_id == "cpa_scgen":
        return run_cpa_scgen_on_benchmark(
            context_h5ad, test_ctrl_h5ad, pert_col=pert_col, ctrl_val=ctrl_val, ctx_col=ctx_col,
            non_ctrl_perts=non_ctrl_perts,
        )
    if model_id == "stack":
        return run_stack_published_on_benchmark(
            context_h5ad, test_ctrl_h5ad, pert_col=pert_col, ctrl_val=ctrl_val,
            non_ctrl_perts=non_ctrl_perts, target_genes=target_genes, work_dir=work_dir,
        )
    if model_id == "state":
        return run_state_on_benchmark(
            context_h5ad, test_ctrl_h5ad, pert_col=pert_col, ctrl_val=ctrl_val, ctx_col=ctx_col,
            non_ctrl_perts=non_ctrl_perts, target_genes=target_genes, work_dir=work_dir,
        )
    if model_id == "uce":
        return run_uce_on_benchmark(
            context_h5ad, test_ctrl_h5ad, pert_col=pert_col, ctrl_val=ctrl_val,
            non_ctrl_perts=non_ctrl_perts, work_dir=work_dir,
        )
    if model_id == "scgpt":
        return run_scgpt_on_benchmark(
            context_h5ad, test_ctrl_h5ad, pert_col=pert_col, ctrl_val=ctrl_val,
            non_ctrl_perts=non_ctrl_perts, target_genes=target_genes, work_dir=work_dir,
        )
    if model_id == "transcriptformer":
        return run_transcriptformer_on_benchmark(
            context_h5ad, test_ctrl_h5ad, pert_col=pert_col, ctrl_val=ctrl_val,
            non_ctrl_perts=non_ctrl_perts, work_dir=work_dir,
        )
    if model_id == "geneformer":
        return run_geneformer_on_benchmark(
            context_h5ad, test_ctrl_h5ad, pert_col=pert_col, ctrl_val=ctrl_val,
            non_ctrl_perts=non_ctrl_perts, work_dir=work_dir,
        )
    raise KeyError(f"Unsupported DL/scFM model_id '{model_id}'. Supported: {DL_AND_SCFM_MODEL_IDS}")


# ==============================================================================
# 4. CHECKPOINT IMPORTER FOR PRE-VERIFIED GPU EVALUATIONS ON IDENTICAL SPLITS
# ==============================================================================
def import_verified_dl_checkpoints_from_gcs(
    *,
    results_dir: Path,
    model_ids: Sequence[str] = DL_AND_SCFM_MODEL_IDS,
    suite: str = SUITE_CANONICAL,
    force: bool = False,
) -> List[Path]:
    """Import pre-verified 112-split `per_split_metrics` checkpoints for GPU DL & foundation models.

    Converts each model's `eval_summary.json` (evaluated on the identical 34 perturbations / 112 splits)
    into `results/checkpoints/<suite>/<model_id>/<benchmark>.json` so `04_evaluate.py` runs the exact
    same 10,000-draw perturbation-clustered bootstrap CIs and paired Wilcoxon comparisons across all
    linear, subspace, deep generative, and foundation model baselines without requiring 20+ GPU-hours.
    """
    if suite != SUITE_CANONICAL:
        raise ValueError("Pre-verified GPU DL/scFM checkpoints are defined for canonical_4suite (112 splits).")

    ckpt_root = results_dir / "checkpoints" / suite
    written: List[Path] = []
    tmp_dir = results_dir / ".tmp_dl_import"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        for m_id in model_ids:
            mspec = MODEL_REGISTRY[m_id]
            if not mspec.verified_gcs_eval_summary_uri:
                continue
            needed_specs = [
                sp for sp in SUITE_SPECS[suite] if force or not (ckpt_root / f"{m_id}__{sp.name}.json").exists()
            ]
            if not needed_specs:
                continue
            tmp_json = tmp_dir / f"{m_id}_eval_summary.json"
            _download_gcs(mspec.verified_gcs_eval_summary_uri, tmp_json)
            doc = json.loads(tmp_json.read_text(encoding="utf-8"))
            pb = doc.get("perturbation_benchmarks", {})

            for sp in SUITE_SPECS[suite]:
                b_doc = pb[sp.name]
                recs: List[Dict[str, Any]] = list(b_doc["per_split_metrics"])
                b_pds = float(b_doc["summary"]["pds"])
                perts = sorted({str(r["perturbation"]) for r in recs})
                pds_by_pert = {p: b_pds for p in perts}

                def _mcol(col: str) -> float:
                    vals = [float(r[col]) for r in recs if np.isfinite(float(r[col]))]
                    return float(np.mean(vals)) if vals else float("nan")

                payload = {
                    "model_id": m_id,
                    "benchmark_name": sp.name,
                    "pds_granularity": "benchmark_summary",
                    "provenance_gcs_uri": mspec.verified_gcs_eval_summary_uri,
                    "summary": {
                        "d_hvg": _mcol("pearson_delta_top2000_hvg"),
                        "d_deg50": _mcol("pearson_delta_top50_deg"),
                        "pds": b_pds,
                        "dir_match": _mcol("de_direction_match"),
                        "de_overlap_at_50": _mcol("de_overlap_at_50"),
                        "unscaled_r2_deg50": _mcol("r2_delta_top50_deg"),
                        "num_evaluated_splits": len(recs),
                        "num_perturbations": len(perts),
                    },
                    "per_perturbation_pds": pds_by_pert,
                    "per_split_records": recs,
                }
                dst = ckpt_root / f"{m_id}__{sp.name}.json"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                written.append(dst)
                LOGGER.info("[dl-checkpoint] Imported %s/%s (%d splits)", m_id, sp.name, len(recs))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        gc.collect()
    return written
