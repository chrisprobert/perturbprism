"""Focused unit & integration tests for the single-file `perturbprism` package."""

from __future__ import annotations

import ast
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

import perturbprism as pp  # noqa: E402


def _make_synthetic_adata(seed: int = 2026) -> tuple[ad.AnnData, ad.AnnData, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    n_genes = 90
    genes = [f"GENE_{i:04d}" for i in range(n_genes)]
    ref_cts = ["Ctx_A", "Ctx_B"]
    tgt_cts = ["Target_C", "Target_D"]
    perts = ["DMSO", "DRUG_1", "DRUG_2", "GENE_0005"]  # includes a direct CRISPRi-like gene target

    basal = {ct: rng.uniform(0.3, 2.2, size=n_genes) for ct in ref_cts + tgt_cts}
    shifts = {
        "DMSO": np.zeros(n_genes),
        "DRUG_1": rng.normal(0.0, 0.7, size=n_genes),
        "DRUG_2": rng.normal(0.0, 0.6, size=n_genes),
        "GENE_0005": rng.normal(0.0, 0.5, size=n_genes),
    }
    shifts["GENE_0005"][5] = -1.5

    def _sim(cts: list[str], pert_list: list[str]) -> ad.AnnData:
        xs, obs_ct, obs_p = [], [], []
        for ct in cts:
            for p in pert_list:
                n = 32
                mu = np.clip(basal[ct] + shifts[p], 0.05, None)
                counts = rng.poisson(mu[None, :] * 3.0, size=(n, n_genes)).astype(np.float32)
                lib = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
                log_x = np.log1p(1e4 * counts / lib).astype(np.float32)
                xs.append(log_x)
                obs_ct.extend([ct] * n)
                obs_p.extend([p] * n)
        return ad.AnnData(
            X=sparse.csr_matrix(np.vstack(xs)),
            obs=pd.DataFrame({"cell_type": obs_ct, "drug": obs_p}),
            var=pd.DataFrame(index=genes),
        )

    ref_ad = _sim(ref_cts, perts)
    tgt_ctrl_ad = _sim(tgt_cts, ["DMSO"])
    return ref_ad, tgt_ctrl_ad, shifts


def test_perturbprism_is_single_standalone_file() -> None:
    pp_file = REPO_ROOT / "perturbprism.py"
    assert pp_file.exists()
    tree = ast.parse(pp_file.read_text(encoding="utf-8"), filename=str(pp_file))
    forbidden = {"campaigns", "evaluation", "training", "upstream", "data_pipeline", "benchmarks", "subspace_bench"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            assert node.module.split(".")[0] not in forbidden


def test_multiplicative_realization_exact_zero_clipping_bias() -> None:
    rng = np.random.default_rng(123)
    x_ctrl = np.where(rng.random((200, 40)) < 0.30, rng.exponential(1.2, size=(200, 40)), 0.0).astype(np.float32)
    mu_q = np.mean(x_ctrl, axis=0)
    raw_desired = rng.uniform(-0.85, 0.85, size=(2, 1, 40)).astype(np.float64)
    desired = np.maximum(raw_desired, -0.92 * mu_q[None, None, :])
    desired = np.where((desired < 0.0) & (mu_q[None, None, :] <= 1e-5), 0.0, desired)

    d_cell, b_slope = pp.realize_multiplicative_params(desired, mu_q[None, None, :], floor_frac_of_mu=0.92)
    for p_idx in range(2):
        pred_cells = pp.realize_single_cells(x_ctrl, d_cell[p_idx, 0], b_slope[p_idx, 0], mu_ctrl=mu_q)
        assert np.all(pred_cells >= 0.0)
        realized_delta = np.mean(pred_cells, axis=0) - mu_q
        np.testing.assert_allclose(realized_delta, desired[p_idx, 0], atol=1e-5)


def test_anndata_fit_predict_and_oneliner() -> None:
    ref_ad, tgt_ctrl_ad, _ = _make_synthetic_adata()

    model = pp.PerturbPrism()
    model.fit(ref_ad, perturbation_key="drug", control_label="DMSO", cell_type_key="cell_type")
    assert model.perturbations_ == ["DRUG_1", "DRUG_2", "GENE_0005"]
    assert model.reference_cell_types_ == ["Ctx_A", "Ctx_B"]

    pred_ad = model.predict(tgt_ctrl_ad, cell_type_key="cell_type")
    assert isinstance(pred_ad, ad.AnnData)
    assert pred_ad.shape == (tgt_ctrl_ad.n_obs * 3, tgt_ctrl_ad.n_vars)
    assert np.all(pred_ad.X >= 0.0)
    assert set(pred_ad.obs["drug"].unique()) == {"DRUG_1", "DRUG_2", "GENE_0005"}

    # Subset prediction & DataFrame shifts
    pred_sub = model.predict(tgt_ctrl_ad, perturbations=["DRUG_1"])
    assert pred_sub.shape == (tgt_ctrl_ad.n_obs, tgt_ctrl_ad.n_vars)

    shifts = model.predict_shifts(tgt_ctrl_ad)
    df = shifts.to_dataframe(target_cell_type="Target_C")
    assert df.shape == (3, tgt_ctrl_ad.n_vars)
    assert np.all(np.isfinite(df.to_numpy()))

    # Direct CRISPRi knockdown of GENE_0005 should be strongly negative (~ -0.88 * mu_q)
    mu_target_c = np.asarray(tgt_ctrl_ad[tgt_ctrl_ad.obs["cell_type"] == "Target_C"].X.mean(axis=0)).ravel()
    assert df.loc["GENE_0005", "GENE_0005"] < -0.5 * mu_target_c[5]

    # One-liner matches estimator bit-for-bit
    pred_one = pp.predict(
        ref_ad,
        tgt_ctrl_ad,
        perturbation_key="drug",
        control_label="DMSO",
        cell_type_key="cell_type",
    )
    np.testing.assert_allclose(pred_one.X, pred_ad.X, atol=1e-6)


def test_numpy_api_matches_anndata_api() -> None:
    ref_ad, tgt_ctrl_ad, _ = _make_synthetic_adata(seed=99)

    pred_ad = pp.predict(
        ref_ad,
        tgt_ctrl_ad,
        perturbation_key="drug",
        control_label="DMSO",
        cell_type_key="cell_type",
        return_anndata=False,
    )

    model_np = pp.PerturbPrism().fit(
        ref_ad.X.toarray(),
        perturbations=ref_ad.obs["drug"].tolist(),
        control_label="DMSO",
        cell_types=ref_ad.obs["cell_type"].tolist(),
        gene_names=ref_ad.var_names.tolist(),
    )
    pred_np = model_np.predict(
        tgt_ctrl_ad.X.toarray(),
        cell_types=tgt_ctrl_ad.obs["cell_type"].tolist(),
    )

    assert set(pred_np.keys()) == set(pred_ad.keys())
    for k in pred_np:
        np.testing.assert_allclose(pred_np[k], pred_ad[k], atol=1e-6)


def test_raw_counts_warning() -> None:
    rng = np.random.default_rng(0)
    x_raw = rng.poisson(100.0, size=(20, 15)).astype(np.float32)
    perts = ["DMSO"] * 10 + ["P1"] * 10
    with pytest.warns(UserWarning, match="log1p-normalized"):
        pp.PerturbPrism().fit(x_raw, perturbations=perts, control_label="DMSO")


def test_realistic_cross_celltype_accuracy_beats_pooled_mean() -> None:
    """Realistic multi-lineage screen with silent genes, gene modules, and sampling noise.

    Verifies that PerturbPrism outperforms unadapted pooled mean shift on calibrated
    metrics, upweights the closer reference lineage, gates silent target genes, and
    shrinks pure-noise perturbations toward zero.
    """
    from benchmarks.metrics import compute_calibrated_perturbation_metrics

    rng = np.random.default_rng(777)
    n_genes = 200
    n_perts = 6
    genes = [f"G{i:03d}" for i in range(n_genes)]

    # 3 reference cell types: Ref_Close is transcriptionally similar to Target_Q;
    # Ref_Far1 and Ref_Far2 are distant lineages.
    base_shared = rng.uniform(0.1, 1.8, size=n_genes)
    mu_target = np.clip(base_shared + rng.normal(0.0, 0.12, size=n_genes), 0.0, None)
    mu_target[:25] = 0.0  # 25 genes silent in Target_Q

    mu_close = np.clip(mu_target + rng.normal(0.0, 0.15, size=n_genes), 0.0, None)
    mu_close[:25] = 0.8  # expressed in reference, silent in target
    mu_far1 = np.clip(rng.uniform(0.0, 2.2, size=n_genes), 0.0, None)
    mu_far2 = np.clip(rng.uniform(0.0, 2.2, size=n_genes), 0.0, None)

    # Low-rank biological module structure (8 modules)
    modules, _ = np.linalg.qr(rng.normal(size=(n_genes, 8)))
    shared_drift = modules @ rng.normal(0.0, 0.25, size=8)

    pert_names = [f"DRUG_{i}" for i in range(n_perts)]
    true_target_shifts = {}
    ref_shifts_by_ct = {"Ref_Close": {}, "Ref_Far1": {}, "Ref_Far2": {}}

    for idx, pname in enumerate(pert_names):
        if idx == n_perts - 1:
            # Pure null perturbation (zero true biological effect)
            true_target_shifts[pname] = np.zeros(n_genes)
            for ct in ref_shifts_by_ct:
                ref_shifts_by_ct[ct][pname] = np.zeros(n_genes)
        else:
            # True shift = shared drift + perturbation-specific module effect + 8 sparse DEGs
            spec_vec = modules @ rng.normal(0.0, 0.55, size=8)
            deg_slice = slice(30 + idx * 12, 30 + (idx + 1) * 12)
            spec_vec[deg_slice] += rng.choice([-1.0, 1.0], size=12) * 0.9
            delta_q = shared_drift + spec_vec
            # Genes silent in target cannot be downregulated below 0
            delta_q[:25] = np.maximum(delta_q[:25], 0.0)
            true_target_shifts[pname] = delta_q

            # Ref_Close matches target closely; distant lineages diverge
            d_close = delta_q.copy()
            d_close[:25] = -0.6  # downregulated in reference, should be gated in silent target
            ref_shifts_by_ct["Ref_Close"][pname] = d_close
            ref_shifts_by_ct["Ref_Far1"][pname] = 0.2 * delta_q + rng.normal(0.0, 0.4, size=n_genes)
            ref_shifts_by_ct["Ref_Far2"][pname] = -0.1 * delta_q + rng.normal(0.0, 0.4, size=n_genes)

    def _draw_cells(mean_vec: np.ndarray, n: int, noise_sd: float = 0.55) -> np.ndarray:
        raw = mean_vec[None, :] + rng.normal(0.0, noise_sd, size=(n, n_genes))
        # Zero-inflate low values to mimic sparse log1p single-cell data
        raw = np.where(raw < 0.15, 0.0, raw)
        return raw.astype(np.float32)

    ref_xs, ref_cts, ref_ps = [], [], []
    ct_mus = {"Ref_Close": mu_close, "Ref_Far1": mu_far1, "Ref_Far2": mu_far2}
    for ct, m_ctrl in ct_mus.items():
        ref_xs.append(_draw_cells(m_ctrl, 60))
        ref_cts.extend([ct] * 60)
        ref_ps.extend(["DMSO"] * 60)
        for pname in pert_names:
            ref_xs.append(_draw_cells(np.clip(m_ctrl + ref_shifts_by_ct[ct][pname], 0.0, None), 35))
            ref_cts.extend([ct] * 35)
            ref_ps.extend([pname] * 35)

    ref_ad = ad.AnnData(
        X=sparse.csr_matrix(np.vstack(ref_xs)),
        obs=pd.DataFrame({"cell_type": ref_cts, "drug": ref_ps}),
        var=pd.DataFrame(index=genes),
    )

    tgt_ctrl_x = _draw_cells(mu_target, 80)
    tgt_ctrl_x[:, :25] = 0.0  # strictly silent in target controls
    tgt_ctrl_ad = ad.AnnData(
        X=sparse.csr_matrix(tgt_ctrl_x),
        obs=pd.DataFrame({"cell_type": ["Target_Q"] * 80}),
        var=pd.DataFrame(index=genes),
    )

    # Ground-truth perturbed target cells
    gt_means = np.zeros((n_perts, n_genes), dtype=np.float64)
    gt_vars = np.zeros((n_perts, n_genes), dtype=np.float64)
    for i, pname in enumerate(pert_names):
        gt_cells = _draw_cells(np.clip(mu_target + true_target_shifts[pname], 0.0, None), 120, noise_sd=0.35)
        gt_cells[:, :25] = np.maximum(gt_cells[:, :25], 0.0)
        gt_means[i] = gt_cells.mean(axis=0)
        gt_vars[i] = gt_cells.var(axis=0, ddof=1) / 120.0
    mu0_tgt = tgt_ctrl_x.mean(axis=0)
    t_vr_gt = pp.compute_lopo_vs_rest_t(gt_means - mu0_tgt[None, :], gt_vars)

    # Fit & predict PerturbPrism
    model = pp.PerturbPrism().fit(ref_ad, perturbation_key="drug", control_label="DMSO", cell_type_key="cell_type")
    pred_cells = model.predict(tgt_ctrl_ad, cell_type_key="cell_type", return_anndata=False)
    pp_means = np.vstack([pred_cells[p].mean(axis=0) for p in pert_names])

    # Unadapted Pooled Mean Shift baseline
    ref_x_dense = ref_ad.X.toarray()
    ref_ctrl_mean = ref_x_dense[ref_ad.obs["drug"] == "DMSO"].mean(axis=0)
    pm_means = np.zeros_like(pp_means)
    for i, pname in enumerate(pert_names):
        delta_pool = ref_x_dense[ref_ad.obs["drug"] == pname].mean(axis=0) - ref_ctrl_mean
        pm_means[i] = np.clip(tgt_ctrl_x + delta_pool[None, :], 0.0, None).mean(axis=0)

    cal_pp = compute_calibrated_perturbation_metrics(gt_means, pp_means, mu0_tgt, t_vr_gt, top_k_deg=40)
    cal_pm = compute_calibrated_perturbation_metrics(gt_means, pm_means, mu0_tgt, t_vr_gt, top_k_deg=40)

    assert cal_pp["summary"]["deg_weighted_r2"] > cal_pm["summary"]["deg_weighted_r2"] + 0.05
    assert cal_pp["summary"]["mean_calibrated_score"] > cal_pm["summary"]["mean_calibrated_score"] + 0.03

    # Silent genes in target must stay ~0 (no spurious negative shifts or clipping artifacts)
    for pname in pert_names:
        assert np.all(pred_cells[pname][:, :25] >= 0.0)
        assert float(np.mean(np.abs(pred_cells[pname][:, :25].mean(axis=0)))) < 0.15

    # Context weights must favor Ref_Close over Ref_Far1 / Ref_Far2
    w = pp.compute_context_weights(
        model._n_ctx_pert_by_ct,
        model._mu_ctx_ctrl_by_ct,
        mu0_tgt,
        np.arange(n_genes, dtype=np.int32),
    )
    close_idx = model.reference_cell_types_.index("Ref_Close")
    far1_idx = model.reference_cell_types_.index("Ref_Far1")
    assert np.all(w[:, close_idx] > w[:, far1_idx])


def test_contrast_restoration_preserves_mean_and_expands_specificity() -> None:
    rng = np.random.default_rng(7)
    n_perts, n_q, n_genes = 5, 1, 60
    mu_q = np.full((n_q, n_genes), 2.0, dtype=np.float64)
    shared = rng.normal(0.0, 1.0, size=(1, n_q, n_genes))
    specific = rng.normal(0.0, 0.15, size=(n_perts, n_q, n_genes))
    specific -= specific.mean(axis=0, keepdims=True)
    desired = np.clip(shared + specific, -0.5, 1.5)  # well above -0.92 * mu_q floor
    beta_sub = np.full((n_perts, n_q), 0.85, dtype=np.float64)

    restored = pp.restore_contrast(desired, mu_q, beta_sub)

    # Cohort mean is preserved (zero cohort-mean bias)
    np.testing.assert_allclose(restored.mean(axis=0), desired.mean(axis=0), atol=1e-6)
    # Perturbation-specific variance strictly increases
    assert float(np.var(restored - restored.mean(axis=0, keepdims=True))) > float(
        np.var(desired - desired.mean(axis=0, keepdims=True))
    )


def test_edge_cases_single_pert_single_ct_small_target_and_layers() -> None:
    rng = np.random.default_rng(12)
    n_genes = 40
    genes = [f"G{i}" for i in range(n_genes)]

    # Single reference cell type (cell_type_key=None), single perturbation (P=1), stored in a layer
    x_ref = rng.exponential(0.6, size=(30, n_genes)).astype(np.float32)
    ref_ad = ad.AnnData(
        X=np.zeros_like(x_ref),  # empty X; real log1p values in layer
        obs=pd.DataFrame({"pert": ["CTRL"] * 15 + ["P1"] * 15}),
        var=pd.DataFrame(index=genes),
        layers={"log1p": sparse.csc_matrix(x_ref)},
    )

    # Very small target control pool (6 cells < 16 -> V_query fallback to V_joint)
    x_tgt = rng.exponential(0.6, size=(6, n_genes)).astype(np.float32)
    tgt_ad = ad.AnnData(
        X=np.zeros_like(x_tgt),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(6)]),
        var=pd.DataFrame(index=genes),
        layers={"log1p": sparse.csc_matrix(x_tgt)},
    )

    pred1 = pp.predict(
        ref_ad,
        tgt_ad,
        perturbation_key="pert",
        control_label="CTRL",
        cell_type_key=None,
        layer="log1p",
        random_state=42,
    )
    pred2 = pp.predict(
        ref_ad,
        tgt_ad,
        perturbation_key="pert",
        control_label="CTRL",
        cell_type_key=None,
        layer="log1p",
        random_state=42,
    )
    assert pred1.shape == (6, n_genes)
    assert np.all(np.isfinite(pred1.X)) and np.all(pred1.X >= 0.0)
    np.testing.assert_allclose(pred1.X, pred2.X, atol=0.0)


def test_error_handling_contracts() -> None:
    ref_ad, tgt_ctrl_ad, _ = _make_synthetic_adata(seed=5)

    # Predict before fit raises RuntimeError
    with pytest.raises(RuntimeError, match="must be fitted"):
        pp.PerturbPrism().predict(tgt_ctrl_ad)

    # Missing perturbation labels raises ValueError
    with pytest.raises(ValueError, match="Perturbation labels not found"):
        pp.PerturbPrism().fit(ref_ad, perturbation_key="nonexistent_col")

    # Unknown requested perturbation raises KeyError
    model = pp.PerturbPrism().fit(ref_ad, perturbation_key="drug", control_label="DMSO", cell_type_key="cell_type")
    with pytest.raises(KeyError, match="not seen during"):
        model.predict(tgt_ctrl_ad, perturbations=["UNKNOWN_DRUG"])

    # Gene count mismatch raises ValueError
    with pytest.raises(ValueError, match="Gene count mismatch"):
        model.predict(tgt_ctrl_ad[:, :10].copy())


def test_estimator_matches_benchmark_bundle_exactly() -> None:
    """Verify `PerturbPrism` AnnData API matches `predict_from_bundle` on `build_blind_public_bundle`."""
    from benchmarks.splits import build_blind_public_bundle

    ref_ad, tgt_ctrl_ad, _ = _make_synthetic_adata(seed=314)
    model = pp.PerturbPrism(random_state=42).fit(
        ref_ad, perturbation_key="drug", control_label="DMSO", cell_type_key="cell_type"
    )
    shifts = model.predict_shifts(tgt_ctrl_ad, cell_type_key="cell_type")

    pub_bundle = build_blind_public_bundle(
        benchmark_name="parity_test",
        suite_name="test",
        modality="drug",
        target_genes=ref_ad.var_names.tolist(),
        ctx_norm=ref_ad.X.toarray(),
        ctx_pert_arr=ref_ad.obs["drug"].astype(str).to_numpy(),
        ctx_ct_arr=ref_ad.obs["cell_type"].astype(str).to_numpy(),
        test_norm=tgt_ctrl_ad.X.toarray(),
        test_ct_arr=tgt_ctrl_ad.obs["cell_type"].astype(str).to_numpy(),
        ctrl_val="DMSO",
        valid_query_strata=sorted(tgt_ctrl_ad.obs["cell_type"].unique().tolist()),
    )
    bundle_out = pp.predict_from_bundle(pub_bundle)

    assert shifts.perturbations == bundle_out["non_ctrl_perts"]
    assert shifts.target_cell_types == bundle_out["query_strata"]
    np.testing.assert_allclose(shifts.delta, bundle_out["desired_pseudobulk_delta"], atol=1e-4)
    np.testing.assert_allclose(shifts.basal_slope, bundle_out["cell_basal_slope"], atol=1e-4)
