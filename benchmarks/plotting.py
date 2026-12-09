"""Checkpoint-driven publication figure generator covering Linear/Subspace, Deep Generative, & Foundation Models.

Reads ONLY lightweight JSON summary checkpoints from `results/` (zero single-cell `.h5ad`/`.npz` loading
and zero model recomputation), rendering 4 publication-ready figures in vector PDF (Type-42 fonts) + 400-DPI PNG:
  - `fig1_canonical_benchmark`: All 14 benchmarked methods across Foundation Models (`Stack`, `STATE`,
    `Geneformer V2`, `scGPT`, `TranscriptFormer`, `UCE`), Deep Generative Autoencoders (`scVI`, `CPA/scGen`),
    and Linear/Subspace Baselines (`Linear Shift`, `Nearest Cell Type`, `PCA + Ridge`, `Linear Ridge Transfer`,
    `Subspace`) on `canonical_4suite` (`34` perturbations, `112` splits) with 95% bootstrap CIs.
  - `fig2_maxperturb_scaling`: Scaling zero-shot baselines to `MaxPerturb-Bench` (`7` suites, `713` perturbations,
    `986` zero-shot splits) with 95% bootstrap CIs, paired gains, and Wilcoxon win rates.
  - `fig3_subspace_ablation_pareto`: Stepwise cumulative `Subspace` mechanism ablation ladder & parameter-count
    vs. zero-shot accuracy Pareto frontier across closed-form models, 16M–19M VAEs, and 51M–959M scFMs.
  - `fig4_head_to_head_forest`: Paired perturbation-clustered bootstrap `ΔHVG` & `ΔDEG50` gains (±95% CI) and
    Wilcoxon win/loss rates of `Subspace` against every published foundation, generative, and linear baseline.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

from .config import (
    CANONICAL_4SUITE_SPECS,
    DEFAULT_FIGURES_DIR,
    DEFAULT_RESULTS_DIR,
    MAXPERTURB_7SUITE_SPECS,
    MODEL_REGISTRY,
)

for _fp in glob.glob("/usr/share/fonts/opentype/inter/Inter-*.otf"):
    fm.fontManager.addfont(_fp)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Inter", "DejaVu Sans"]
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.85
plt.rcParams["xtick.color"] = "#334155"
plt.rcParams["ytick.color"] = "#334155"
plt.rcParams["text.color"] = "#0F172A"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

BLUE = "#1000EB"
TEAL = "#0D9488"
CYAN = "#0284C7"
AMBER = "#D97706"
SLATE = "#475569"
INK = "#0F172A"
BG = "#FFFFFF"

FAMILY_COLORS: Dict[str, str] = {
    "foundation_model": "#0284C7",
    "deep_generative": "#D97706",
    "linear_subspace": "#64748B",
    "subspace": BLUE,
}


def _model_color(m_id: str) -> str:
    if m_id == "subspace":
        return BLUE
    if m_id == "linear_ridge_transfer":
        return TEAL
    spec = MODEL_REGISTRY.get(m_id)
    if spec is None:
        return SLATE
    return FAMILY_COLORS.get(spec.family, SLATE)


def _short_label(m_id: str, models_doc: Mapping[str, Any]) -> str:
    spec = MODEL_REGISTRY.get(m_id)
    if spec is not None:
        return spec.short_label
    return str(models_doc[m_id].get("short_label") or models_doc[m_id].get("display_name") or m_id)


def _clean_ax(ax: Any, grid_axis: str = "x") -> None:
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    if grid_axis:
        ax.grid(axis=grid_axis, color="#F1F5F9", linestyle="-", linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def _asym_err(stat_dict: Mapping[str, float]) -> Tuple[float, float, float]:
    m = float(stat_dict["mean"])
    lo = max(0.0, m - float(stat_dict["ci95_low"]))
    hi = max(0.0, float(stat_dict["ci95_high"]) - m)
    return m, lo, hi


def _save_fig(fig: Any, out_dir: Path, stem: str, formats: Sequence[str], dpi: int) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for fmt in formats:
        p = out_dir / f"{stem}.{fmt.lstrip('.')}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor=BG)
        written.append(p)
    plt.close(fig)
    return written


def make_fig1_canonical_benchmark(
    canonical_doc: Mapping[str, Any],
    *,
    out_dir: Path = DEFAULT_FIGURES_DIR,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 400,
) -> List[Path]:
    """Figure 1: All Foundation, Deep Generative, & Linear/Subspace Models on Canonical 4-Suite (112 Splits)."""
    models = canonical_doc["models"]
    active_ids = [m for m in models if m != "zero_ctrl"]
    order = sorted(active_ids, key=lambda m: float(models[m]["benchmark_macro"]["d_hvg"]["mean"]))

    fig = plt.figure(figsize=(14.6, 10.6), dpi=dpi)
    fig.patch.set_facecolor(BG)
    gs = GridSpec(2, 2, height_ratios=[1.35, 1.02], width_ratios=[1.10, 1.0], hspace=0.44, wspace=0.32)

    y = np.arange(len(order))

    # --- Panel A: 4-Benchmark Macro ΔHVG (±95% Bootstrap CI) across ALL Models ---
    ax_a = fig.add_subplot(gs[0, 0])
    _clean_ax(ax_a, "x")
    means_a, elo_a, ehi_a, cols_a = [], [], [], []
    for m in order:
        mv, lo, hi = _asym_err(models[m]["benchmark_macro"]["d_hvg"])
        means_a.append(mv)
        elo_a.append(lo)
        ehi_a.append(hi)
        cols_a.append(_model_color(m))

    ax_a.barh(y, means_a, height=0.68, color=cols_a, alpha=0.92, edgecolor="none", zorder=3)
    ax_a.errorbar(means_a, y, xerr=[elo_a, ehi_a], fmt="none", ecolor="#1E293B", elinewidth=0.95, capsize=2.2, capthick=0.9, zorder=5)
    for yi, (m, mv, hi) in enumerate(zip(order, means_a, ehi_a)):
        ax_a.text(
            mv + hi + 0.008,
            yi,
            f"{mv:.3f}",
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight="bold" if m == "subspace" else "normal",
            color=BLUE if m == "subspace" else INK,
        )

    ax_a.set_yticks(y)
    ax_a.set_yticklabels([_short_label(m, models) for m in order], fontsize=8.2)
    for tl, m in zip(ax_a.get_yticklabels(), order):
        if m == "subspace":
            tl.set_fontweight("bold")
            tl.set_color(BLUE)
    ax_a.set_xlim(0.0, 0.62)
    ax_a.set_xlabel("4-Benchmark Macro ΔHVG (±95% Clustered Bootstrap CI) ↑", fontsize=8.6, color=SLATE)
    ax_a.set_title(
        "A. Transcriptome-wide shift accuracy (ΔHVG, 34 perts, 112 splits)",
        fontsize=10.2,
        fontweight="bold",
        loc="left",
        pad=32,
    )

    legend_handles = [
        Patch(facecolor=BLUE, label="Subspace (Ours)"),
        Patch(facecolor=TEAL, label="Linear Ridge Transfer"),
        Patch(facecolor="#64748B", label="Linear Baselines"),
        Patch(facecolor=AMBER, label="Deep Generative (scVI, CPA/scGen)"),
        Patch(facecolor=CYAN, label="Foundation Models (51M–959M)"),
    ]
    ax_a.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=3,
        frameon=False,
        fontsize=7.1,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    # --- Panel B: Top-50 DEG Correlation (ΔDEG50) & Perturbation Discrimination (PDS) ---
    ax_b = fig.add_subplot(gs[0, 1])
    _clean_ax(ax_b, "x")
    bh = 0.36
    for idx_m, mk, lbl_m, off_y, alpha_m in [
        (0, "d_deg50", "ΔDEG50 (Top-50 DEGs, solid)", +bh / 2.0, 0.92),
        (1, "pds", "PDS (Perturbation Specificity, light)", -bh / 2.0, 0.40),
    ]:
        ms, elo, ehi, cs = [], [], [], []
        for m in order:
            mv, lo, hi = _asym_err(models[m]["benchmark_macro"][mk])
            ms.append(mv)
            elo.append(lo)
            ehi.append(hi)
            cs.append(_model_color(m))
        ax_b.barh(y + off_y, ms, height=bh * 0.90, color=cs, alpha=alpha_m, label=lbl_m, zorder=3)
        ax_b.errorbar(ms, y + off_y, xerr=[elo, ehi], fmt="none", ecolor="#1E293B", elinewidth=0.85, capsize=1.8, zorder=5)
        if idx_m == 0:
            for yi, (m, mv, hi) in enumerate(zip(order, ms, ehi)):
                if m in ("stack", "state", "uce", "scvi", "cpa_scgen", "perturb_mean", "pca_ridge", "linear_ridge_transfer", "subspace"):
                    ax_b.text(
                        mv + hi + 0.008,
                        yi + off_y,
                        f"{mv:.3f}",
                        va="center",
                        ha="left",
                        fontsize=6.9,
                        fontweight="bold" if m == "subspace" else "normal",
                        color=BLUE if m == "subspace" else SLATE,
                    )

    ax_b.set_yticks(y)
    ax_b.set_yticklabels([_short_label(m, models) for m in order], fontsize=8.0)
    for tl, m in zip(ax_b.get_yticklabels(), order):
        if m == "subspace":
            tl.set_fontweight("bold")
            tl.set_color(BLUE)
    ax_b.set_xlim(0.20, 1.08)
    ax_b.set_xlabel("4-Benchmark Macro Score (±95% Bootstrap CI) ↑", fontsize=8.6, color=SLATE)
    ax_b.set_title(
        "B. Top-50 DEG correlation (ΔDEG50) & specificity (PDS)",
        fontsize=10.2,
        fontweight="bold",
        loc="left",
        pad=32,
    )
    ax_b.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.3,
        columnspacing=1.0,
    )

    # --- Panel C (Bottom Full Width): Per-Benchmark ΔHVG Across Key Representatives of All 3 Families ---
    ax_c = fig.add_subplot(gs[1, :])
    _clean_ax(ax_c, "y")
    bench_specs = CANONICAL_4SUITE_SPECS
    x = np.arange(len(bench_specs))
    rep_candidates = (
        "stack",
        "state",
        "uce",
        "scvi",
        "cpa_scgen",
        "perturb_mean",
        "pca_ridge",
        "linear_ridge_transfer",
        "subspace",
    )
    show_models = [m for m in rep_candidates if m in models]
    bw = min(0.15, 0.78 / max(1, len(show_models)))
    offsets = (np.arange(len(show_models)) - (len(show_models) - 1) / 2.0) * (bw * 1.07)

    rep_palette = {
        "stack": "#7DD3FC",
        "state": "#38BDF8",
        "uce": "#0284C7",
        "scvi": "#FBBF24",
        "cpa_scgen": "#D97706",
        "perturb_mean": "#CBD5E1",
        "pca_ridge": "#64748B",
        "linear_ridge_transfer": TEAL,
        "subspace": BLUE,
    }

    for m_i, m in enumerate(show_models):
        means, elo, ehi = [], [], []
        for sp in bench_specs:
            mv, lo, hi = _asym_err(models[m]["per_benchmark"][sp.name]["d_hvg"])
            means.append(mv)
            elo.append(lo)
            ehi.append(hi)
        ax_c.bar(
            x + offsets[m_i],
            means,
            width=bw,
            color=rep_palette.get(m, _model_color(m)),
            label=_short_label(m, models),
            zorder=3,
        )
        ax_c.errorbar(
            x + offsets[m_i],
            means,
            yerr=[elo, ehi],
            fmt="none",
            ecolor="#1E293B",
            elinewidth=0.85,
            capsize=2.0,
            zorder=5,
        )
        if m == "subspace":
            for bi, (mv, hi) in enumerate(zip(means, ehi)):
                ax_c.text(
                    x[bi] + offsets[m_i],
                    mv + hi + 0.012,
                    f"{mv:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                    color=BLUE,
                )

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(
        [
            f"{sp.short_label}\n({models['subspace']['per_benchmark'][sp.name]['d_hvg']['n_perturbations']} perts, "
            f"{models['subspace']['per_benchmark'][sp.name]['d_hvg']['n_splits']} splits)"
            for sp in bench_specs
        ],
        fontsize=8.6,
    )
    ax_c.set_ylim(0.0, 0.72)
    ax_c.set_ylabel("Pearson Δ on Top-2,000 HVGs (±95% CI) ↑", fontsize=8.8, color=SLATE)
    ax_c.set_title(
        "C. Per-benchmark zero-shot ΔHVG across drugs, CRISPRi knockdowns, and primary human donors (all 3 model families)",
        fontsize=10.2,
        fontweight="bold",
        loc="left",
        pad=32,
    )
    ax_c.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        frameon=False,
        ncol=5,
        fontsize=7.3,
        columnspacing=1.0,
    )

    return _save_fig(fig, out_dir, "fig1_canonical_benchmark", formats, dpi)


def make_fig2_maxperturb_scaling(
    maxperturb_doc: Mapping[str, Any],
    *,
    out_dir: Path = DEFAULT_FIGURES_DIR,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 400,
) -> List[Path]:
    """Figure 2: Scaling to 713 Perturbations / 986 Splits (`MaxPerturb-Bench`) with 95% Bootstrap CIs."""
    models = maxperturb_doc["models"]
    fig = plt.figure(figsize=(14.2, 9.0), dpi=dpi)
    fig.patch.set_facecolor(BG)
    gs = GridSpec(2, 2, height_ratios=[1.0, 1.15], width_ratios=[1.12, 1.0], hspace=0.48, wspace=0.30)

    # --- Panel A: Perturbation-Macro across 713 Perturbations ---
    ax_a = fig.add_subplot(gs[0, 0])
    _clean_ax(ax_a, "y")
    metrics_a = [("d_hvg", "ΔHVG"), ("d_deg50", "ΔDEG50"), ("pds", "PDS"), ("dir_match", "DirMatch")]
    xm = np.arange(len(metrics_a))
    core_m = [m for m in ("perturb_mean", "nearest_celltype", "pca_ridge", "linear_ridge_transfer", "subspace") if m in models]
    bw = 0.15
    offs = (np.arange(len(core_m)) - (len(core_m) - 1) / 2.0) * (bw * 1.08)
    m_cols = {
        "perturb_mean": "#CBD5E1",
        "nearest_celltype": "#94A3B8",
        "pca_ridge": "#64748B",
        "linear_ridge_transfer": TEAL,
        "subspace": BLUE,
    }

    for mi, m in enumerate(core_m):
        means, elo, ehi = [], [], []
        for mk, _ in metrics_a:
            mv, lo, hi = _asym_err(models[m]["perturbation_macro"][mk])
            means.append(mv)
            elo.append(lo)
            ehi.append(hi)
        ax_a.bar(xm + offs[mi], means, width=bw, color=m_cols[m], label=_short_label(m, models), zorder=3)
        ax_a.errorbar(xm + offs[mi], means, yerr=[elo, ehi], fmt="none", ecolor="#1E293B", elinewidth=0.95, capsize=2.2, zorder=5)
        for ki, (mv, hi) in enumerate(zip(means, ehi)):
            if m == "subspace":
                ax_a.text(xm[ki] + offs[mi], mv + hi + 0.014, f"{mv:.3f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=BLUE)

    ax_a.set_xticks(xm)
    ax_a.set_xticklabels([lbl for _, lbl in metrics_a], fontsize=9.0, fontweight="semibold")
    ax_a.set_ylim(0.0, 1.02)
    ax_a.set_ylabel("Perturbation-Macro Score across 713 Perts (±95% CI) ↑", fontsize=8.5, color=SLATE)
    ax_a.set_title(
        "A. 713-perturbation macro accuracy (986 zero-shot splits)",
        fontsize=10.2,
        fontweight="bold",
        loc="left",
        pad=32,
    )
    ax_a.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        frameon=False,
        ncol=3,
        fontsize=7.2,
        columnspacing=0.9,
    )

    # --- Panel B: Paired Bootstrap Gains of Subspace vs. PCA+Ridge & Linear Shift ---
    ax_b = fig.add_subplot(gs[0, 1])
    _clean_ax(ax_b, "x")
    sub_cmp = models["subspace"]["paired_comparisons"]
    cmp_rows: List[Tuple[str, float, float, float, str]] = []
    for ref_key, ref_lbl in [("vs_pca_ridge", "vs. PCA + Ridge"), ("vs_perturb_mean", "vs. Linear Shift")]:
        if ref_key in sub_cmp:
            for mk, mlbl in [("d_hvg", "ΔHVG"), ("d_deg50", "ΔDEG50"), ("pds", "PDS"), ("dir_match", "DirMatch")]:
                c = sub_cmp[ref_key][mk]
                d_val = float(c["delta_pert_macro"])
                lo = max(0.0, d_val - float(c["ci95_pert_macro"][0]))
                hi = max(0.0, float(c["ci95_pert_macro"][1]) - d_val)
                win_str = f"{c['wins']}W/{c['losses']}L (p={c['wilcoxon_p']:.1e})"
                cmp_rows.append((f"{mlbl} {ref_lbl}", d_val, lo, hi, win_str))
    cmp_rows = cmp_rows[::-1]
    yb = np.arange(len(cmp_rows))
    ax_b.axvline(0.0, color=INK, lw=1.0, ls="--", zorder=2)
    vals_b = [r[1] for r in cmp_rows]
    elo_b = [r[2] for r in cmp_rows]
    ehi_b = [r[3] for r in cmp_rows]
    cols_b = [BLUE if "PCA + Ridge" in r[0] else TEAL for r in cmp_rows]
    ax_b.barh(yb, vals_b, height=0.56, color=cols_b, alpha=0.88, zorder=3)
    ax_b.errorbar(vals_b, yb, xerr=[elo_b, ehi_b], fmt="none", ecolor="#1E293B", elinewidth=0.95, capsize=2.2, zorder=5)
    max_right = max(v + h for v, h in zip(vals_b, ehi_b)) if vals_b else 0.1
    for yi, (_, dv, _, hi, wstr) in enumerate(cmp_rows):
        ax_b.text(dv + hi + 0.004, yi, f"{dv:+.3f} [{wstr}]", va="center", ha="left", fontsize=6.9, color=INK, fontweight="semibold")

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in cmp_rows], fontsize=8.0)
    ax_b.set_xlim(min(-0.01, min(vals_b) - 0.02), max_right + 0.15)
    ax_b.set_xlabel("Paired Perturbation-Macro Gain of Subspace (±95% CI) ↑", fontsize=8.5, color=SLATE)
    ax_b.set_title("B. Paired head-to-head gains & Wilcoxon win rates (N = 713)", fontsize=10.2, fontweight="bold", loc="left", pad=16)

    # --- Panel C: Per-Benchmark ΔHVG Across All 7 MaxPerturb Suites ---
    ax_c = fig.add_subplot(gs[1, :])
    _clean_ax(ax_c, "y")
    specs_7 = MAXPERTURB_7SUITE_SPECS
    x7 = np.arange(len(specs_7))
    m4 = [m for m in ("perturb_mean", "pca_ridge", "linear_ridge_transfer", "subspace") if m in models]
    bw7 = 0.17
    offs7 = (np.arange(len(m4)) - (len(m4) - 1) / 2.0) * (bw7 * 1.08)

    for mi, m in enumerate(m4):
        means, elo, ehi = [], [], []
        for sp in specs_7:
            mv, lo, hi = _asym_err(models[m]["per_benchmark"][sp.name]["d_hvg"])
            means.append(mv)
            elo.append(lo)
            ehi.append(hi)
        ax_c.bar(x7 + offs7[mi], means, width=bw7, color=m_cols[m], label=_short_label(m, models), zorder=3)
        ax_c.errorbar(x7 + offs7[mi], means, yerr=[elo, ehi], fmt="none", ecolor="#1E293B", elinewidth=0.9, capsize=2.2, zorder=5)
        if m == "subspace":
            for bi, (mv, hi) in enumerate(zip(means, ehi)):
                ax_c.text(
                    x7[bi] + offs7[mi],
                    mv + hi + 0.014,
                    f"{mv:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                    fontweight="bold",
                    color=BLUE,
                )

    ax_c.set_xticks(x7)
    ax_c.set_xticklabels(
        [
            f"{sp.short_label}\n(P={models['subspace']['per_benchmark'][sp.name]['d_hvg']['n_perturbations']}, "
            f"S={models['subspace']['per_benchmark'][sp.name]['d_hvg']['n_splits']})"
            for sp in specs_7
        ],
        fontsize=8.0,
    )
    ax_c.set_ylim(0.0, 0.96)
    ax_c.set_ylabel("Pearson Δ on Top-2,000 HVGs (±95% CI) ↑", fontsize=8.6, color=SLATE)
    ax_c.set_title(
        "C. Per-suite zero-shot accuracy across all 7 MaxPerturb-Bench screens",
        fontsize=10.2,
        fontweight="bold",
        loc="left",
        pad=26,
    )
    ax_c.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        frameon=False,
        ncol=4,
        fontsize=7.8,
    )

    return _save_fig(fig, out_dir, "fig2_maxperturb_scaling", formats, dpi)


def make_fig3_subspace_ablation_pareto(
    ablation_doc: Mapping[str, Any],
    canonical_doc: Mapping[str, Any],
    *,
    out_dir: Path = DEFAULT_FIGURES_DIR,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 400,
) -> List[Path]:
    """Figure 3: Stepwise Subspace Mechanism Ablation (Panel A) & Parameter Scale vs. Accuracy Pareto (Panel B)."""
    ab_models = ablation_doc["models"]
    can_models = canonical_doc["models"]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(14.6, 5.8), dpi=dpi, gridspec_kw={"width_ratios": [1.04, 1.18], "wspace": 0.28}
    )
    fig.patch.set_facecolor(BG)

    # --- Panel A: Stepwise Cumulative Ablation Ladder with 95% Bootstrap CIs ---
    _clean_ax(ax_a, "x")
    step_keys = [
        k
        for k in (
            "ablate_step0_perturb_mean",
            "ablate_step1_ctx_weighted",
            "ablate_step2_splithalf_wiener",
            "ablate_step3_basal_vq_kd",
            "ablate_step4_subspace_full",
        )
        if k in ab_models
    ][::-1]
    ya = np.arange(len(step_keys))
    bh = 0.35

    for idx_m, mk, lbl_m, off_y, base_col in [
        (0, "d_hvg", "ΔHVG (Top-2,000 HVGs)", +bh / 2.0, BLUE),
        (1, "d_deg50", "ΔDEG50 (Top-50 DEGs)", -bh / 2.0, TEAL),
    ]:
        means, elo, ehi, cols = [], [], [], []
        for k in step_keys:
            mv, lo, hi = _asym_err(ab_models[k]["benchmark_macro"][mk])
            means.append(mv)
            elo.append(lo)
            ehi.append(hi)
            is_full = k == "ablate_step4_subspace_full"
            cols.append(base_col if is_full else ("#818CF8" if idx_m == 0 else "#5EEAD4"))
        ax_a.barh(ya + off_y, means, height=bh * 0.90, color=cols, label=lbl_m, zorder=3)
        ax_a.errorbar(means, ya + off_y, xerr=[elo, ehi], fmt="none", ecolor="#1E293B", elinewidth=1.0, capsize=2.4, zorder=5)
        for yi, (k, mv, hi) in enumerate(zip(step_keys, means, ehi)):
            ax_a.text(
                mv + hi + 0.010,
                yi + off_y,
                f"{mv:.3f}",
                va="center",
                ha="left",
                fontsize=7.3,
                fontweight="bold" if k == "ablate_step4_subspace_full" else "normal",
                color=base_col if k == "ablate_step4_subspace_full" else INK,
            )

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([ab_models[k]["display_name"] for k in step_keys], fontsize=8.2)
    for tl, k in zip(ax_a.get_yticklabels(), step_keys):
        if k == "ablate_step4_subspace_full":
            tl.set_fontweight("bold")
            tl.set_color(BLUE)
    ax_a.set_xlim(0.25, 0.86)
    ax_a.set_xlabel("4-Benchmark Macro Correlation (±95% Bootstrap CI) ↑", fontsize=8.6, color=SLATE)
    ax_a.set_title(
        "A. Cumulative contribution of Subspace mechanisms",
        fontsize=10.2,
        fontweight="bold",
        loc="left",
        pad=28,
    )
    ax_a.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.5,
    )

    # --- Panel B: Parameter Scale vs. Zero-Shot ΔHVG (±95% Bootstrap CI on EVERY Benchmarked Model) ---
    _clean_ax(ax_b, "both")
    # Carefully fanned callouts `(dx_pts, dy_pts, use_arrow)` so all 14 labels sit in clean whitespace
    callouts: Dict[str, Tuple[int, int, bool]] = {
        "subspace": (10, -2, False),
        "nearest_celltype": (10, 7, False),
        "perturb_mean": (10, -13, False),
        "pca_ridge": (-34, -26, True),
        "linear_ridge_transfer": (-102, 16, True),
        "cpa_scgen": (-22, 30, True),
        "scvi": (-84, -18, True),
        "scgpt": (-64, 24, True),
        "geneformer": (-88, -36, True),
        "transcriptformer": (-44, 38, True),
        "uce": (12, 24, True),
        "stack_retrained": (-48, -52, True),
        "stack": (-76, 8, True),
        "state": (10, -4, False),
    }
    pareto_names: Dict[str, str] = {
        "subspace": "Subspace (Ours)",
        "nearest_celltype": "Nearest Cell Type",
        "perturb_mean": "Linear Shift (PerturbMean)",
        "pca_ridge": "PCA + Ridge (2025)",
        "linear_ridge_transfer": "Linear Ridge Transfer",
        "cpa_scgen": "CPA / scGen (16M)",
        "scvi": "scVI (19M)",
        "scgpt": "scGPT (51M)",
        "geneformer": "Geneformer V2 (316M)",
        "transcriptformer": "TranscriptFormer (430M)",
        "uce": "UCE (650M)",
        "stack_retrained": "Stack Retrained (959M)",
        "stack": "Stack Published (218M)",
        "state": "STATE (600M)",
    }

    for m_id, m_doc in can_models.items():
        if m_id == "zero_ctrl":
            continue
        spec = MODEL_REGISTRY.get(m_id)
        params_m = float(spec.params_m if spec else m_doc.get("params_m", 0.0))
        if params_m <= 0.0:
            px = 0.0 if m_id == "subspace" else (-0.13 if m_id == "perturb_mean" else 0.13)
        else:
            px = float(np.log10(params_m * 1e6))
        mv, lo, hi = _asym_err(m_doc["benchmark_macro"]["d_hvg"])
        col = _model_color(m_id)
        marker = "D" if m_id == "subspace" else ("s" if (spec and spec.family == "deep_generative") else "o")
        msz = 8.5 if m_id == "subspace" else 6.0
        ax_b.errorbar(
            [px],
            [mv],
            yerr=[[lo], [hi]],
            fmt=marker,
            color=col,
            markersize=msz,
            ecolor="#334155",
            elinewidth=0.85,
            capsize=2.2,
            zorder=6 if m_id == "subspace" else 4,
        )
        dx, dy, use_arr = callouts.get(m_id, (8, 4, False))
        lbl_txt = pareto_names.get(m_id, _short_label(m_id, can_models))
        ax_b.annotate(
            lbl_txt,
            xy=(px, mv),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.0,
            fontweight="bold" if m_id == "subspace" else "normal",
            color=BLUE if m_id == "subspace" else INK,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82),
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.70, shrinkA=0, shrinkB=3) if use_arr else None,
            zorder=7,
        )

    ax_b.set_xticks([0, 2, 4, 6, 7, 8, 9])
    ax_b.set_xticklabels(["0\n(Closed-form)", "$10^2$", "$10^4$", "1M", "10M", "100M", "1B"], fontsize=8.0)
    ax_b.set_xlim(-0.50, 9.85)
    ax_b.set_ylim(0.18, 0.56)
    ax_b.set_xlabel("Pretrained / Fitted Parameters (log scale)", fontsize=8.6, color=SLATE)
    ax_b.set_ylabel("4-Benchmark Macro ΔHVG (±95% CI) ↑", fontsize=8.6, color=SLATE)
    ax_b.set_title(
        "B. Zero-shot accuracy vs. parameter scale across 14 models",
        fontsize=10.2,
        fontweight="bold",
        loc="left",
        pad=28,
    )

    return _save_fig(fig, out_dir, "fig3_subspace_ablation_pareto", formats, dpi)


def make_fig4_head_to_head_forest(
    canonical_doc: Mapping[str, Any],
    *,
    out_dir: Path = DEFAULT_FIGURES_DIR,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 400,
) -> List[Path]:
    """Figure 4: Paired Bootstrap Forest Plot of `Subspace` Gains vs. Every Benchmarked Model (N=34 Perts / 112 Splits)."""
    models = canonical_doc["models"]
    if "subspace" not in models:
        return []
    sub_cmps = models["subspace"].get("paired_comparisons", {})
    comparators = [
        m for m in models
        if m not in ("subspace", "zero_ctrl") and f"vs_{m}" in sub_cmps
    ]
    if not comparators:
        return []
    comparators.sort(key=lambda m: float(sub_cmps[f"vs_{m}"]["d_hvg"]["delta_bench_macro"]))

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=dpi, sharey=True, gridspec_kw={"wspace": 0.14})
    fig.patch.set_facecolor(BG)
    y = np.arange(len(comparators))

    for ax, mk, title_str in [
        (ax_l, "d_hvg", "A. Paired ΔHVG gain of Subspace vs. baseline (±95% CI)"),
        (ax_r, "d_deg50", "B. Paired ΔDEG50 gain of Subspace vs. baseline (±95% CI)"),
    ]:
        _clean_ax(ax, "x")
        ax.axvline(0.0, color=INK, lw=1.0, ls="--", zorder=2)
        vals, elo, ehi, cols, notes = [], [], [], [], []
        for m in comparators:
            c = sub_cmps[f"vs_{m}"][mk]
            dv = float(c["delta_bench_macro"])
            lo = max(0.0, dv - float(c["ci95_bench_macro"][0]))
            hi = max(0.0, float(c["ci95_bench_macro"][1]) - dv)
            vals.append(dv)
            elo.append(lo)
            ehi.append(hi)
            cols.append(_model_color(m))
            notes.append(f"{dv:+.3f}  ({c['wins']}W/{c['losses']}L, p={c['wilcoxon_p']:.1e})")

        ax.barh(y, vals, height=0.62, color=cols, alpha=0.88, zorder=3)
        ax.errorbar(vals, y, xerr=[elo, ehi], fmt="none", ecolor="#1E293B", elinewidth=0.95, capsize=2.2, zorder=5)
        max_r = max(v + h for v, h in zip(vals, ehi))
        min_l = min(min(v - l for v, l in zip(vals, elo)), -0.01)
        for yi, (dv, hi, nt) in enumerate(zip(vals, ehi, notes)):
            ax.text(max(dv + hi, 0.0) + 0.006, yi, nt, va="center", ha="left", fontsize=7.0, color=INK)
        ax.set_xlim(min_l - 0.015, max_r + 0.19)
        ax.set_xlabel("Paired 4-Benchmark Macro Gain (Subspace − Comparator) ↑", fontsize=8.5, color=SLATE)
        ax.set_title(title_str, fontsize=10.0, fontweight="bold", loc="left", pad=12)

    ax_l.set_yticks(y)
    ax_l.set_yticklabels([f"vs. {_short_label(m, models)}" for m in comparators], fontsize=8.3)

    return _save_fig(fig, out_dir, "fig4_head_to_head_forest", formats, dpi)


def generate_all_figures_from_checkpoints(
    *,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 400,
) -> List[Path]:
    """Render all publication figures strictly from checkpointed JSON files in `results_dir`."""
    written: List[Path] = []
    can_path = results_dir / "canonical_4suite_summary.json"
    max_path = results_dir / "maxperturb_7suite_summary.json"
    abl_path = results_dir / "ablation_4suite_summary.json"

    if not can_path.exists():
        raise FileNotFoundError(f"Missing checkpoint summary {can_path}. Run 04_evaluate.py first.")
    can_doc = json.loads(can_path.read_text(encoding="utf-8"))
    written.extend(make_fig1_canonical_benchmark(can_doc, out_dir=figures_dir, formats=formats, dpi=dpi))

    if max_path.exists():
        max_doc = json.loads(max_path.read_text(encoding="utf-8"))
        written.extend(make_fig2_maxperturb_scaling(max_doc, out_dir=figures_dir, formats=formats, dpi=dpi))

    if abl_path.exists():
        abl_doc = json.loads(abl_path.read_text(encoding="utf-8"))
        written.extend(make_fig3_subspace_ablation_pareto(abl_doc, can_doc, out_dir=figures_dir, formats=formats, dpi=dpi))

    written.extend(make_fig4_head_to_head_forest(can_doc, out_dir=figures_dir, formats=formats, dpi=dpi))
    return written
