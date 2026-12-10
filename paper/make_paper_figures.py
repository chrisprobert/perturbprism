#!/usr/bin/env python3
"""Generate the 4 self-contained publication figures for the PerturbPrism manuscript.

Reads ONLY lightweight precomputed JSON summaries from `../results/calibrated_paper_summary.json`
(zero parent-repository imports, zero `.h5ad`/`.npz`/`.ckpt` loading) and renders vector PDF + 400-DPI PNG:
  - `figures/paper_fig1_perturbprism_method.{pdf,png}`
  - `figures/paper_fig2_benchmark_comparison.{pdf,png}`
  - `figures/paper_ed_fig1_calibration_and_paired.{pdf,png}`
  - `figures/paper_ed_fig2_pareto_and_screens.{pdf,png}`
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import matplotlib.pyplot as plt
import numpy as np

for _fp in glob.glob("/usr/share/fonts/opentype/inter/Inter-*.otf"):
    fm.fontManager.addfont(_fp)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Inter", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.85
plt.rcParams["xtick.color"] = "#334155"
plt.rcParams["ytick.color"] = "#334155"
plt.rcParams["text.color"] = "#0F172A"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
SUMMARY_JSON = REPO_ROOT / "benchmarks" / "results" / "calibrated_paper_summary.json"
FIGURES_DIR = REPO_ROOT / "figures"

BLUE = "#0F4C81"
NAVY_ACCENT = "#1D4ED8"
INDIGO = "#4F46E5"
INDIGO_LIGHT = "#6366F1"
TEAL = "#0D9488"
TEAL_DARK = "#0F766E"
TEAL_SOFT = "#CCFBF1"
CYAN = "#0284C7"
CYAN_DARK = "#0369A1"
CYAN_SOFT = "#E0F2FE"
BLUE_SOFT = "#EFF6FF"
AMBER = "#D97706"
AMBER_DARK = "#B45309"
AMBER_SOFT = "#FEF3C7"
VIOLET = "#7C3AED"
VIOLET_DARK = "#5B21B6"
ROSE = "#E11D48"
ROSE_SOFT = "#FFE4E6"
SLATE = "#475569"
MUTED = "#64748B"
LIGHT_BAR = "#94A3B8"
PALE_BAR = "#CBD5E1"
HAIR = "#E2E8F0"
INK = "#0F172A"
BG = "#FFFFFF"


def _clean_ax(ax: Any, grid_axis: str = "x") -> None:
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    if grid_axis:
        ax.grid(axis=grid_axis, color="#F1F5F9", linestyle="-", linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def _soft_box(ax: Any, x: float, y: float, w: float, h: float, fc: str = "#F8FAFC", ec: str = "none", lw: float = 0.0, pad: float = 0.06, z: int = 2) -> Any:
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={pad}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=z,
    )
    ax.add_patch(p)
    return p


def _under_bracket(ax: Any, x1: float, x2: float, y: float, col: str, label: str, label_dy: float = -0.155, fs: float = 7.3, z: int = 4) -> None:
    tick = 0.052
    ax.plot([x1, x1, x2, x2], [y + tick, y, y, y + tick], color=col, lw=1.1, zorder=z)
    ax.text(0.5 * (x1 + x2), y + label_dy, label, fontsize=fs, fontweight="semibold", color=col, ha="center", va="center", zorder=z + 1)


def _asym_err(st: Mapping[str, Any] | None) -> Tuple[float, float, float]:
    if not st or st.get("mean") is None:
        return float("nan"), 0.0, 0.0
    m = float(st["mean"])
    lo = max(0.0, m - float(st.get("ci95_low", m)))
    hi = max(0.0, float(st.get("ci95_high", m)) - m)
    return m, lo, hi


def _sem_err(st: Mapping[str, Any] | None) -> Tuple[float, float]:
    if not st or st.get("mean") is None:
        return float("nan"), 0.0
    m = float(st["mean"])
    sem = max(0.0, float(st.get("sem", 0.0)))
    return m, sem


def _save_both(fig: Any, stem: str, dpi: int = 400) -> List[Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out: List[Path] = []
    for ext in ("pdf", "png"):
        p = FIGURES_DIR / f"{stem}.{ext}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.06, facecolor=BG)
        out.append(p)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 1: PERTURBPRISM — EQUATION, RESPONSE CURVES, ABLATION & ACCURACY
# ==============================================================================
def make_fig1_perturbprism_method(doc: Mapping[str, Any]) -> List[Path]:
    fig = plt.figure(figsize=(12.4, 6.85), dpi=400)
    fig.patch.set_facecolor(BG)

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_facecolor(BG)
    ax.set_xlim(0.0, 12.4)
    ax.set_ylim(0.0, 6.85)
    ax.axis("off")

    # --------------------------------------------------------------------------
    # TOP EQUATION BANNER (y = 5.56 .. 6.76)
    # --------------------------------------------------------------------------
    _soft_box(ax, 0.05, 5.56, 12.30, 1.20, fc="#F8FAFC", ec=HAIR, lw=0.9, pad=0.07, z=1)

    ax.text(0.24, 6.56, "PerturbPrism: closed-form cross-cell-type shift estimator (21 frozen scalar constants, no gradient training)", fontsize=8.6, fontweight="bold", color=INK, va="center", zorder=3)
    ax.text(8.42, 6.56, "Non-negative single-cell realization (per gene $g$)", fontsize=8.6, fontweight="bold", color=INK, va="center", zorder=3)
    ax.plot([8.20, 8.20], [5.68, 6.66], color=HAIR, lw=0.95, zorder=2)

    y_eq = 6.16
    y_br = 5.88
    eq_specs = [
        (r"$\hat{\delta}_{p,q} \;=$", 10.6, INK, None, 6.8, 0.0),
        (r"$\left((1-\lambda_q)I + \lambda_q V_q V_q^\top\right)$", 9.6, TEAL_DARK, "4. Map to manifold", 6.7, 0.14),
        (r"$\cdot$", 10.4, MUTED, None, 6.7, 0.14),
        (r"$g(\mu_q, \bar{\mu}_c)$", 9.6, AMBER_DARK, "3. Smooth shifts", 6.7, 0.14),
        (r"$\cdot$", 10.4, MUTED, None, 6.7, 0.18),
        (r"$\mathcal{W}_{V_J,t}$", 9.6, NAVY_ACCENT, "2. Denoise", 6.7, 0.18),
        (r"$\left(\sum_c w_{p,q,c}\,\Delta_{p,c}\right)$", 9.6, CYAN_DARK, "1. Weight similar cells", 6.7, 0.24),
        (r"$+$", 9.8, MUTED, None, 6.7, 0.16),
        (r"$\gamma_u(\tilde{\delta}_p - \bar{\tilde{\delta}})$", 9.4, SLATE, "Zero-bias contrast", 6.6, 0.14),
    ]

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_trans = ax.transData.inverted()
    x_cur = 0.24
    brackets = []
    for tex, fs_t, col_t, br_lbl, br_fs, gap_b in eq_specs:
        x_cur += gap_b
        t_obj = ax.text(x_cur, y_eq, tex, fontsize=fs_t, color=col_t, va="center", ha="left", zorder=4)
        bb = t_obj.get_window_extent(renderer=renderer)
        (x0_d, _), (x1_d, _) = inv_trans.transform(bb.get_points())
        if br_lbl is not None:
            brackets.append((x0_d, x1_d, col_t if col_t != SLATE else MUTED, br_lbl, br_fs))
        x_cur = x1_d

    for x0_d, x1_d, br_col, br_lbl, br_fs in brackets:
        _under_bracket(ax, x0_d, x1_d, y_br, br_col, br_lbl, label_dy=-0.15, fs=br_fs)

    ax.text(8.42, 6.26, r"$\hat{x}_{i,g} \;=\; x_{i,g} + \hat{\delta}_{p,q,g}$", fontsize=9.4, color=INK, va="center", zorder=4)
    ax.text(10.68, 6.26, r"if $\hat{\delta}_{p,q,g} \geq 0$", fontsize=8.0, color=SLATE, va="center", zorder=4)
    ax.text(8.42, 5.93, r"$\hat{x}_{i,g} \;=\; x_{i,g}\!\left(1 + \frac{\hat{\delta}_{p,q,g}}{\mu_{q,g}}\right)$", fontsize=9.4, color=TEAL_DARK, va="center", zorder=4)
    ax.text(10.68, 5.93, r"if $\hat{\delta}_{p,q,g} < 0$", fontsize=8.0, color=TEAL_DARK, fontweight="semibold", va="center", zorder=4)
    ax.text(8.42, 5.66, r"Floored at $-0.92\,\mu_{q,g}$ so $\hat{x}_{i,g} \geq 0.08\,x_{i,g} \geq 0$ (exact mean, 0 clipping bias)", fontsize=7.0, color=MUTED, va="center", zorder=4)

    # --------------------------------------------------------------------------
    # MIDDLE ROW: 4 COMPACT ANALYTICAL RESPONSE CURVES (a-d, y = 3.22 .. 5.34)
    # --------------------------------------------------------------------------
    col_x = [0.08, 3.19, 6.30, 9.41]
    col_w = 2.86
    y_hdr = 5.28
    y_plot_bot = 3.55
    y_plot_h = 1.48

    # --- Panel a: Weight similar reference cell types ---
    c1 = col_x[0]
    ax.text(c1, y_hdr, "a  Weight similar cells", fontsize=8.6, fontweight="bold", color=CYAN_DARK, va="center")

    ax1 = fig.add_axes([(c1 + 0.44) / 12.4, y_plot_bot / 6.85, (col_w - 0.54) / 12.4, y_plot_h / 6.85])
    _clean_ax(ax1, "both")
    cos_grid = np.linspace(-0.2, 1.0, 200)
    pos_cos2 = np.maximum(cos_grid, 0.0) ** 2
    for n_val, col_n, ls_n, lbl_n in [
        (320, CYAN_DARK, "-", r"$n=320$"),
        (80, CYAN, "-", r"$n=80$"),
        (20, "#93C5FD", "--", r"$n=20$"),
    ]:
        ax1.plot(cos_grid, np.sqrt(n_val) * pos_cos2, color=col_n, ls=ls_n, lw=1.65, label=lbl_n, zorder=4)
    ax1.axvspan(-0.2, 0.0, color="#F8FAFC", zorder=1)
    ax1.axvline(0.0, color="#94A3B8", ls=":", lw=0.85, zorder=2)
    ax1.text(0.05, 16.5, r"$\tilde{w} = \sqrt{n}\,\max(\cos,0)^2$", fontsize=6.5, color=CYAN_DARK, fontweight="semibold")
    ax1.set_xlim(-0.2, 1.0)
    ax1.set_ylim(-0.5, 19.5)
    ax1.set_xticks([-0.2, 0.0, 0.5, 1.0])
    ax1.set_yticks([0, 6, 12, 18])
    ax1.tick_params(labelsize=6.5)
    ax1.set_xlabel(r"HVG control $\cos(\mu_q,\mu_c)$", fontsize=6.9, color=SLATE, labelpad=2)
    ax1.set_ylabel(r"Weight $\tilde{w}_{p,q,c}$", fontsize=6.9, color=SLATE, labelpad=2)
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.52), frameon=False, fontsize=6.0, handlelength=1.2, labelspacing=0.2)

    # --- Panel b: Denoise background genes & shrink shifts ---
    c2 = col_x[1]
    ax.text(c2, y_hdr, "b  Denoise background genes", fontsize=8.6, fontweight="bold", color=NAVY_ACCENT, va="center")

    ax2 = fig.add_axes([(c2 + 0.44) / 12.4, y_plot_bot / 6.85, (col_w - 0.54) / 12.4, y_plot_h / 6.85])
    _clean_ax(ax2, "both")
    t_grid = np.linspace(0.0, 6.0, 200)
    js_core = np.maximum(t_grid ** 2 - 1.0, 0.0) / (t_grid ** 2 + 2.0)
    for b_res, col_b, ls_b, lbl_b in [
        (0.0, NAVY_ACCENT, "-", r"$\beta_{\mathrm{res}}=0$"),
        (0.35, "#3B82F6", "--", r"$\beta_{\mathrm{res}}=0.35$"),
        (0.60, "#93C5FD", ":", r"$\beta_{\mathrm{res}}=0.60$"),
    ]:
        w_curve = (b_res ** 2) + (1.0 - b_res ** 2) * js_core
        ax2.plot(t_grid, w_curve, color=col_b, ls=ls_b, lw=1.65, label=lbl_b, zorder=4)
    ax2.axvspan(0.0, 1.0, color="#F1F5F9", zorder=1)
    ax2.axvline(1.0, color="#94A3B8", ls=":", lw=0.85, zorder=2)
    ax2.axhline(0.78, color=CYAN_DARK, ls="-.", lw=1.1, zorder=3)
    ax2.text(0.50, 0.50, r"$|t|\!\leq\!1$" + "\nzeroed", fontsize=5.9, color=MUTED, ha="center", va="center")
    ax2.text(1.18, 0.83, r"64d SVD $\beta_{\mathrm{sub}}$", fontsize=6.1, color=CYAN_DARK, fontweight="semibold")
    ax2.set_xlim(0.0, 6.0)
    ax2.set_ylim(-0.02, 1.06)
    ax2.set_xticks([0, 1, 3, 6])
    ax2.set_yticks([0.0, 0.5, 1.0])
    ax2.tick_params(labelsize=6.5)
    ax2.set_xlabel(r"Reference vs-rest Welch $|t|$", fontsize=6.9, color=SLATE, labelpad=2)
    ax2.set_ylabel("Keep weight", fontsize=6.9, color=SLATE, labelpad=2)
    ax2.legend(loc="lower right", frameon=False, fontsize=5.9, handlelength=1.2, labelspacing=0.18)

    # --- Panel c: Smooth shifts by basal expression ---
    c3 = col_x[2]
    ax.text(c3, y_hdr, "c  Smooth basal shifts", fontsize=8.6, fontweight="bold", color=AMBER_DARK, va="center")

    ax3 = fig.add_axes([(c3 + 0.44) / 12.4, y_plot_bot / 6.85, (col_w - 0.54) / 12.4, y_plot_h / 6.85])
    _clean_ax(ax3, "both")
    mu_q_g = np.linspace(0.0, 1.5, 200)
    gam_dn = np.minimum(1.20, (mu_q_g + 0.05) / (1.0 + 0.05))
    gam_up = (mu_q_g + 0.02) / (mu_q_g + 0.02 + 0.10 * np.maximum(1.0 - 5.0 * mu_q_g, 0.0))
    ax3.axhline(1.0, color="#CBD5E1", ls=":", lw=0.85, zorder=1)
    ax3.plot(mu_q_g, gam_dn, color=AMBER_DARK, lw=1.75, label=r"$\gamma^\downarrow$ (repression, cap 1.2)", zorder=4)
    ax3.plot(mu_q_g, gam_up, color=CYAN_DARK, lw=1.45, ls="--", label=r"$\gamma^\uparrow$ (induction)", zorder=3)
    ax3.annotate("Silent in $q$\ngated to 0", xy=(0.04, 0.09), xytext=(0.45, 0.23), fontsize=6.0, color=SLATE, arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.75), va="center")
    ax3.text(1.48, 0.08, r"CRISPRi $g^*$: $-0.88\,\mu_q$", fontsize=6.0, color=AMBER_DARK, fontweight="semibold", ha="right")
    ax3.set_xlim(0.0, 1.5)
    ax3.set_ylim(0.0, 1.38)
    ax3.set_xticks([0.0, 0.5, 1.0, 1.5])
    ax3.set_yticks([0.0, 0.5, 1.0])
    ax3.tick_params(labelsize=6.5)
    ax3.set_xlabel(r"Target / ref. baseline $\mu_q / \bar{\mu}_c$", fontsize=6.9, color=SLATE, labelpad=2)
    ax3.set_ylabel("Basal scale factor", fontsize=6.9, color=SLATE, labelpad=2)
    ax3.legend(loc="upper left", frameon=False, fontsize=5.85, handlelength=1.2, labelspacing=0.18)

    # --- Panel d: Map to manifold & exact mean realization ---
    c4 = col_x[3]
    ax.text(c4, y_hdr, "d  Map to manifold & scale", fontsize=8.6, fontweight="bold", color=TEAL_DARK, va="center")

    ax4 = fig.add_axes([(c4 + 0.44) / 12.4, y_plot_bot / 6.85, (col_w - 0.54) / 12.4, y_plot_h / 6.85])
    _clean_ax(ax4, "both")
    rng = np.random.default_rng(7)
    # Representative sparse zero-inflated log1p single-cell gene distribution (mean = 1.0)
    nz = rng.lognormal(mean=0.45, sigma=0.72, size=20000)
    x_sim = np.where(rng.random(20000) < 0.45, 0.0, nz)
    x_sim = x_sim / np.mean(x_sim)
    d_grid = np.linspace(-0.92, 0.0, 80)
    realized_clip = np.array([np.mean(np.maximum(0.0, x_sim + d)) - 1.0 for d in d_grid])
    realized_mult = d_grid.copy()  # exact analytical identity: mean(x * (1 + d/mu)) - mu = d
    ax4.fill_between(d_grid, realized_mult, realized_clip, color=AMBER_SOFT, alpha=0.70, zorder=2)
    ax4.plot(d_grid, realized_clip, color=AMBER_DARK, lw=1.65, ls="--", label=r"$\max(0, x+\hat{\delta})$ (+bias)", zorder=4)
    ax4.plot(d_grid, realized_mult, color=TEAL_DARK, lw=1.85, label="Multiplicative (exact)", zorder=5)
    ax4.text(-0.66, -0.49, "Clipping\nbias", fontsize=6.0, color=AMBER_DARK, fontweight="semibold", ha="center", va="center")
    ax4.text(-0.03, -0.87, r"32d $V_q$: $\lambda_q\!=\!0.35\!-\!0.20r_{\mathrm{ctrl}}^2$", fontsize=5.85, color=TEAL_DARK, ha="right")
    ax4.set_xlim(-0.95, 0.02)
    ax4.set_ylim(-0.95, 0.05)
    ax4.set_xticks([-0.9, -0.6, -0.3, 0.0])
    ax4.set_yticks([-0.9, -0.6, -0.3, 0.0])
    ax4.tick_params(labelsize=6.5)
    ax4.set_xlabel(r"Desired shift $\hat{\delta} / \mu_q$", fontsize=6.9, color=SLATE, labelpad=2)
    ax4.set_ylabel(r"Realized mean shift / $\mu_q$", fontsize=6.9, color=SLATE, labelpad=2)
    ax4.legend(loc="upper left", frameon=False, fontsize=5.85, handlelength=1.2, labelspacing=0.18)

    # --------------------------------------------------------------------------
    # BOTTOM ROW: PANELS e & f — REAL DATA ABLATION & 3 CONCRETE BENCHMARKS
    # --------------------------------------------------------------------------
    ax.plot([0.05, 12.35], [2.98, 2.98], color=HAIR, lw=1.0, zorder=1)
    ax.plot([5.88, 5.88], [0.16, 2.86], color=HAIR, lw=0.9, zorder=1)

    ax.text(0.08, 2.75, "e  Stepwise ablation on 111 held-out validation tasks", fontsize=8.6, fontweight="bold", color=INK, va="center")
    ax.text(0.08, 2.53, "Pre-test mv_report gate (disjoint from tuning & test splits)", fontsize=6.75, color=MUTED, va="center")

    ab_rows = doc["mv_report_ablation"]
    ab_labels = [
        "Pooled mean shift (unadapted)",
        "+ Weight similar cells & SVD shrink",
        "+ Smooth basal shifts & 32d manifold",
        "+ t-stat denoise & contrast (PerturbPrism)",
    ]
    y_ab = np.arange(len(ab_rows))[::-1]
    ab_cols = [LIGHT_BAR, CYAN, AMBER, TEAL]
    wr2_v = [float(r["weighted_r2_deltactrl"]) for r in ab_rows]
    tfm_v = [float(r["cci"]) for r in ab_rows]

    ax_e1 = fig.add_axes([0.205, 0.075, 0.118, 0.255])
    _clean_ax(ax_e1, "x")
    ax_e1.axvline(wr2_v[0], color=PALE_BAR, ls="--", lw=0.85, zorder=2)
    for i, yv in enumerate(y_ab):
        ax_e1.barh(yv, wr2_v[i], height=0.58, color=ab_cols[i], zorder=3)
        dv = wr2_v[i] - wr2_v[i - 1] if i > 0 else 0.0
        lbl_txt = f"{wr2_v[i]:.3f}" if i == 0 else f"{wr2_v[i]:.3f} (+{dv:.3f})"
        ax_e1.text(wr2_v[i] + 0.008, yv, lbl_txt, fontsize=6.15, fontweight="bold" if i == 3 else "normal", color=TEAL_DARK if i == 3 else INK, va="center")
    ax_e1.set_yticks(y_ab)
    ax_e1.set_yticklabels(ab_labels, fontsize=6.55, color=INK)
    ax_e1.get_yticklabels()[-1].set_fontweight("bold")
    ax_e1.get_yticklabels()[-1].set_color(TEAL_DARK)
    ax_e1.set_xlim(0.0, 0.58)
    ax_e1.set_xticks([0.0, 0.15, 0.30])
    ax_e1.tick_params(axis="x", labelsize=6.5)
    ax_e1.tick_params(axis="y", length=0, pad=5)
    ax_e1.set_xlabel("DEG-Weighted $R^2$ ↑", fontsize=6.9, color=SLATE, labelpad=2)

    ax_e2 = fig.add_axes([0.345, 0.075, 0.118, 0.255])
    _clean_ax(ax_e2, "x")
    ax_e2.axvline(tfm_v[0], color=PALE_BAR, ls="--", lw=0.85, zorder=2)
    for i, yv in enumerate(y_ab):
        ax_e2.barh(yv, tfm_v[i], height=0.58, color=ab_cols[i], zorder=3)
        dv = tfm_v[i] - tfm_v[i - 1] if i > 0 else 0.0
        lbl_txt = f"{tfm_v[i]:.3f}" if i == 0 else f"{tfm_v[i]:.3f} (+{dv:.3f})"
        ax_e2.text(tfm_v[i] + 0.012, yv, lbl_txt, fontsize=6.15, fontweight="bold" if i == 3 else "normal", color=TEAL_DARK if i == 3 else INK, va="center")
    ax_e2.set_yticks(y_ab)
    ax_e2.set_yticklabels([])
    ax_e2.set_xlim(0.0, 0.88)
    ax_e2.set_xticks([0.0, 0.25, 0.50])
    ax_e2.tick_params(axis="x", labelsize=6.5)
    ax_e2.tick_params(axis="y", length=0)
    ax_e2.set_xlabel("Mean Calibrated Score ↑", fontsize=6.9, color=SLATE, labelpad=2)

    # Panel f: 3 concrete benchmarks per model (±1 SEM, numbers on ALL bars)
    ax.text(6.04, 2.75, "f  Cross-cell-type accuracy across drug & CRISPRi benchmarks (±1 SEM)", fontsize=8.6, fontweight="bold", color=INK, va="center")
    ax.text(6.04, 2.53, "Mean Calibrated Score = mean of DEG $R^2$/skill, centered DEG $r$ & retrieval (Miller et al., 2026)", fontsize=6.7, color=MUTED, va="center")

    ax_f = fig.add_axes([0.525, 0.075, 0.458, 0.255])
    _clean_ax(ax_f, "y")

    lin_ids = ["linear_ridge_transfer", "pca_ridge", "perturb_mean", "nearest_celltype", "subspace"]
    lin_lbls = [
        "Cross-Context\nPC Ridge",
        "PCA + Ridge\n(Ahlmann-Eltze, 2025)",
        "Pooled Mean\nShift",
        "Nearest Cell-Type\nShift",
        "PerturbPrism\n(Ours)",
    ]
    v_mp = doc["views"]["s2_maxperturb"]["models"]
    bench_bars = [
        ("openproblems_full", "Human PBMC Drugs (Burkhardt et al., 2023; P=14)", CYAN, -0.26),
        ("replogle_hepg2_full", "Multi-Lineage CRISPRi (Replogle et al., 2022; P=250)", INDIGO_LIGHT, 0.0),
        ("tahoe_full", "Tahoe-100M Cancer Drugs (Zhang et al., 2025; P=250)", TEAL, +0.26),
    ]

    xf = np.arange(len(lin_ids))
    bw_f = 0.245
    for b_idx, (bkey, blbl, col_b, off) in enumerate(bench_bars):
        ms, sems = [], []
        for mid in lin_ids:
            mv, sv = _sem_err(v_mp[mid]["per_benchmark"][bkey]["cci"])
            ms.append(mv)
            sems.append(sv)
        bars_f = ax_f.bar(xf + off, ms, width=bw_f * 0.90, color=col_b, alpha=0.93, label=blbl, zorder=3)
        bars_f[-1].set_edgecolor(INK)
        bars_f[-1].set_linewidth(0.85)
        ax_f.errorbar(xf + off, ms, yerr=sems, fmt="none", ecolor="#1E293B", elinewidth=0.75, capsize=1.5, zorder=5)
        for xi, mv, sv in zip(xf, ms, sems):
            is_pp = (xi == len(lin_ids) - 1)
            ax_f.text(
                xi + off,
                mv + sv + 0.011,
                f"{mv:.2f}",
                ha="center",
                va="bottom",
                fontsize=5.65 if not is_pp else 5.95,
                fontweight="bold" if is_pp else "normal",
                color=(TEAL_DARK if b_idx == 2 else INK) if is_pp else SLATE,
            )

    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(lin_lbls, fontsize=6.4, color=INK, linespacing=1.06)
    ax_f.get_xticklabels()[-1].set_fontweight("bold")
    ax_f.get_xticklabels()[-1].set_color(TEAL_DARK)
    ax_f.set_ylim(0.18, 0.86)
    ax_f.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax_f.tick_params(axis="y", labelsize=6.5)
    ax_f.set_ylabel("Mean Calibrated Score ↑", fontsize=6.9, color=SLATE)
    ax_f.legend(loc="upper left", frameon=False, fontsize=5.95, handlelength=1.15, labelspacing=0.20)

    return _save_both(fig, "paper_fig1_perturbprism_method")


# ==============================================================================
# FIGURE 2: EXTERNAL BENCHMARK COMPARISON (13 MODELS) & 713-PERT SCALING
# ==============================================================================
EXTERNAL_MODEL_SPECS: List[Tuple[str, str, str]] = [
    ("subspace", "PerturbPrism (Ours, 0 weights)", "perturbprism"),
    ("nearest_celltype", "Nearest Cell-Type Shift", "linear"),
    ("cpa_scgen", "CPA / scGen (Lotfollahi et al., 2019, 2023)", "deep_gen"),
    ("scvi", "scVI (Lopez et al., 2018)", "deep_gen"),
    ("perturb_mean", "Pooled Mean Shift (unadapted)", "linear"),
    ("linear_ridge_transfer", "Cross-Context PC Ridge", "linear"),
    ("pca_ridge", "PCA + Ridge (Ahlmann-Eltze et al., 2025)", "linear"),
    ("cellgemma", "CellGemma-E4B* (Google DeepMind, 2026)", "cellgemma"),
    ("transcriptformer", "TranscriptFormer (Pearce et al., 2025)", "scfm_pub"),
    ("geneformer_v2", "Geneformer V2 (Theodoris et al., 2023)", "scfm_pub"),
    ("uce", "UCE (Rosen et al., 2024)", "scfm_pub"),
    ("scgpt", "scGPT (Cui et al., 2024)", "scfm_pub"),
    ("published_stack", "Stack (Dong et al., 2026)", "scfm_pub"),
    ("dataset_mean", "Mean Perturbed State (neg. control, μall)", "neg_ctrl"),
    ("zero_ctrl", "Unperturbed Target Cells (neg. control, μ0)", "neg_ctrl"),
]

CAT_COLOR: Dict[str, str] = {
    "perturbprism": TEAL,
    "scfm_pub": "#38BDF8",
    "cellgemma": VIOLET,
    "deep_gen": "#6366F1",
    "linear": LIGHT_BAR,
    "neg_ctrl": ROSE_SOFT,
}


def make_fig2_benchmark_comparison(doc: Mapping[str, Any]) -> List[Path]:
    v_dec = doc["views"]["cellgemma_decontam_3suite"]["models"]
    v_s1 = doc["views"]["s1_4suite"]["models"]
    v_mp = doc["views"]["s2_maxperturb"]["models"]

    ordered = list(reversed(EXTERNAL_MODEL_SPECS))

    fig = plt.figure(figsize=(13.6, 9.3), dpi=400)
    fig.patch.set_facecolor(BG)

    # Top legend
    ax_leg = fig.add_axes([0.02, 0.948, 0.96, 0.042])
    ax_leg.axis("off")
    leg_handles = [
        Patch(facecolor=TEAL, label="PerturbPrism (Ours, closed-form, 0 weights)"),
        Patch(facecolor="#6366F1", label="Deep Generative Autoencoders (scVI, CPA/scGen)"),
        Patch(facecolor=LIGHT_BAR, label="Linear Baselines"),
        Patch(facecolor="#38BDF8", label="Published Single-Cell FMs (52M–650M)"),
        Patch(facecolor=VIOLET, label="CellGemma-E4B (4.5B, Tahoe* in training)"),
        Patch(facecolor=ROSE_SOFT, edgecolor=ROSE, linewidth=0.8, label="Constant Negative Controls (μall, μ0)"),
        Line2D([0], [0], color=TEAL_DARK, ls="--", lw=1.2, label="50/50 Split-Half Pseudoreplicate (replicate-noise reference; Miller et al., 2026)"),
    ]
    ax_leg.legend(handles=leg_handles, loc="center", ncol=4, frameon=False, fontsize=7.1, columnspacing=1.05, handlelength=1.3)

    # --------------------------------------------------------------------------
    # TOP PANELS a-d: 4 SYNCHRONIZED METRIC COLUMNS
    # --------------------------------------------------------------------------
    panel_defs = [
        ("cci", "a  Mean Calibrated Score ↑", "Mean of DEG R²/skill, centered r & retrieval", (-0.06, 0.73), 0.0),
        ("weighted_r2_deltactrl", "b  DEG-Weighted R² ↑", "Variance explained in shift from control", (-0.12, 0.54), float(v_dec["dataset_mean"]["benchmark_macro"]["weighted_r2_deltactrl"]["mean"])),
        ("pearson_deltapert_degs", "c  Perturbation-Centered DEG r ↑", "Top-100 DEGs centered on mean pert. μall", (-0.10, 0.74), 0.0),
        ("nir", "d  Perturbation Retrieval (NIR) ↑", "Rank accuracy vs. candidates (0.5 = chance)", (0.45, 0.96), 0.50),
    ]

    left_x = 0.245
    col_w = 0.168
    col_gap = 0.021
    bot_top = 0.455
    h_top = 0.455
    y_pos = np.arange(len(ordered))

    for p_idx, (mk, ptitle, psub, (xlo, xhi), ref_val) in enumerate(panel_defs):
        ax_p = fig.add_axes([left_x + p_idx * (col_w + col_gap), bot_top, col_w, h_top])
        _clean_ax(ax_p, "x")
        ax_p.axvline(ref_val, color="#CBD5E1", ls=":", lw=0.9, zorder=2)

        td_st = v_dec["technical_duplicate"]["benchmark_macro"].get(mk)
        if td_st and td_st.get("mean") is not None:
            ax_p.axvline(float(td_st["mean"]), color=TEAL_DARK, ls="--", lw=1.1, alpha=0.85, zorder=2)

        span = xhi - xlo
        for yi, (mid, mlbl, mcat) in enumerate(ordered):
            st = v_dec[mid]["benchmark_macro"].get(mk)
            if not st or st.get("mean") is None or not math.isfinite(st["mean"]):
                ax_p.text(max(xlo + 0.02, 0.015), yi, "N/A (const.)", fontsize=6.2, color=ROSE, va="center", style="italic")
                continue
            mv, lo, hi = _asym_err(st)
            mv_plot = float(np.clip(mv, xlo + 0.01, xhi - 0.04))
            b = ax_p.barh(yi, mv_plot, height=0.66, color=CAT_COLOR[mcat], zorder=3)
            if mcat == "neg_ctrl":
                b[0].set_edgecolor(ROSE if mid == "dataset_mean" else "#94A3B8")
                b[0].set_linewidth(0.75)
            elif mid == "subspace":
                b[0].set_edgecolor(TEAL_DARK)
                b[0].set_linewidth(0.95)

            right_edge = mv_plot
            if xlo <= mv <= xhi and mcat != "neg_ctrl":
                lo_c = min(lo, max(0.0, mv - xlo - 0.005))
                hi_c = min(hi, max(0.0, xhi - mv - 0.14 * span))
                ax_p.errorbar([mv], [yi], xerr=[[lo_c], [hi_c]], fmt="none", ecolor="#1E293B", elinewidth=0.8, capsize=1.6, zorder=5)
                right_edge = max(mv + hi_c, 0.0 if xlo < 0 else mv)
            elif mv < 0:
                right_edge = 0.0

            txt_x = right_edge + 0.018 * span
            ax_p.text(
                min(txt_x, xhi - 0.13 * span),
                yi,
                f"{mv:.3f}",
                va="center",
                ha="left",
                fontsize=6.45,
                fontweight="bold" if mid == "subspace" else "normal",
                color=TEAL_DARK if mid == "subspace" else (ROSE if mid == "dataset_mean" else INK),
                bbox=dict(facecolor=BG, edgecolor="none", pad=0.55),
                zorder=6,
            )

        ax_p.axhline(1.5, color=HAIR, lw=0.9, zorder=2)
        ax_p.set_xlim(xlo, xhi)
        ax_p.set_ylim(-0.7, len(ordered) - 0.3)
        ax_p.set_yticks(y_pos)
        if p_idx == 0:
            ax_p.set_yticklabels([lbl for _, lbl, _ in ordered], fontsize=7.25)
            for tl, (mid, _, mcat) in zip(ax_p.get_yticklabels(), ordered):
                if mid == "subspace":
                    tl.set_fontweight("bold")
                    tl.set_color(TEAL_DARK)
                elif mcat == "neg_ctrl":
                    tl.set_color(ROSE if mid == "dataset_mean" else MUTED)
        else:
            ax_p.set_yticklabels([])
            ax_p.tick_params(axis="y", length=0)

        ax_p.tick_params(axis="x", labelsize=6.8)
        ax_p.set_title(ptitle, fontsize=8.45, fontweight="bold", loc="left", pad=15, color=INK)
        ax_p.text(0.0, 1.012, psub, transform=ax_p.transAxes, fontsize=6.55, color=MUTED, va="bottom")

    # --------------------------------------------------------------------------
    # BOTTOM PANELS e & f: PER-DATASET BREAKDOWN & 713-PERTURBATION SCALING
    # --------------------------------------------------------------------------
    ax_e = fig.add_axes([0.055, 0.068, 0.455, 0.310])
    _clean_ax(ax_e, "y")

    suite_defs = [
        ("openproblems_drug_pbmc", v_dec, "Human PBMC Drugs\n(Burkhardt et al., 2023; P=14)"),
        ("replogle_vcc_quarantined", v_dec, "Multi-Lineage CRISPRi\n(Replogle et al., 2022; P=20)"),
        ("tahoe_drug_benchmark", v_dec, "Tahoe-100M Cancer Drugs\n(Zhang et al., 2025; P=8)"),
        ("liver_donor_icl", v_s1, "Human Liver Donors\n(Andrews et al., 2022; P=4)"),
    ]
    rep_models = [
        ("uce", "UCE (2024)", "#38BDF8"),
        ("cellgemma", "CellGemma-E4B* (2026)", VIOLET),
        ("pca_ridge", "PCA+Ridge (2025)", PALE_BAR),
        ("perturb_mean", "Pooled Mean Shift", LIGHT_BAR),
        ("scvi", "scVI (2018)", "#818CF8"),
        ("cpa_scgen", "CPA/scGen (2023)", "#4F46E5"),
        ("subspace", "PerturbPrism (Ours)", TEAL),
    ]

    xs = np.arange(len(suite_defs))
    bw = 0.112
    offs = (np.arange(len(rep_models)) - (len(rep_models) - 1) / 2.0) * bw
    for m_i, (mid, mlbl, mcol) in enumerate(rep_models):
        ms, sems, valid_x = [], [], []
        for s_i, (bkey, src_m, _) in enumerate(suite_defs):
            if mid not in src_m or bkey not in src_m[mid]["per_benchmark"]:
                ax_e.text(xs[s_i] + offs[m_i], 0.02, "N/A", fontsize=5.6, color=MUTED, ha="center", va="bottom", rotation=90)
                continue
            mv, sv = _sem_err(src_m[mid]["per_benchmark"][bkey]["cci"])
            valid_x.append(xs[s_i] + offs[m_i])
            ms.append(mv)
            sems.append(sv)
        bars_e = ax_e.bar(valid_x, ms, width=bw * 0.90, color=mcol, label=mlbl, zorder=3)
        if mid == "subspace":
            for b in bars_e:
                b.set_edgecolor(TEAL_DARK)
                b.set_linewidth(0.8)
        ax_e.errorbar(valid_x, ms, yerr=sems, fmt="none", ecolor="#1E293B", elinewidth=0.65, capsize=1.3, zorder=5)

    ax_e.set_xticks(xs)
    ax_e.set_xticklabels([sl for _, _, sl in suite_defs], fontsize=6.7, color=INK, linespacing=1.08)
    ax_e.set_ylim(0.0, 0.82)
    ax_e.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_e.set_ylabel("Mean Calibrated Score ↑", fontsize=7.6, color=SLATE)
    ax_e.tick_params(axis="y", labelsize=7.0)
    ax_e.set_title("e  Per-dataset accuracy across drug, CRISPRi & donor benchmarks (±1 SEM)", fontsize=8.6, fontweight="bold", loc="left", pad=12)
    ax_e.legend(loc="upper right", ncol=4, frameon=False, fontsize=6.05, columnspacing=0.65, handlelength=1.05)

    ax_f = fig.add_axes([0.560, 0.068, 0.420, 0.310])
    _clean_ax(ax_f, "y")

    mp_metrics = [
        ("cci", "Mean Calibrated\nScore ↑"),
        ("weighted_r2_deltactrl", "DEG-Weighted\nR² ↑"),
        ("pearson_deltapert_degs", "Pert.-Centered\nDEG r ↑"),
        ("nir", "Perturbation\nRetrieval (NIR) ↑"),
    ]
    mp_models = [
        ("linear_ridge_transfer", "Cross-Context PC Ridge", "#CBD5E1"),
        ("pca_ridge", "PCA + Ridge (Ahlmann-Eltze, 2025)", LIGHT_BAR),
        ("perturb_mean", "Pooled Mean Shift", "#64748B"),
        ("nearest_celltype", "Nearest Cell-Type Shift", CYAN),
        ("subspace", "PerturbPrism (Ours, 0 weights)", TEAL),
    ]

    xm = np.arange(len(mp_metrics))
    bw_m = 0.15
    offs_m = (np.arange(len(mp_models)) - (len(mp_models) - 1) / 2.0) * bw_m
    for m_i, (mid, mlbl, mcol) in enumerate(mp_models):
        ms, elo, ehi = [], [], []
        for mk, _ in mp_metrics:
            mv, lo, hi = _asym_err(v_mp[mid]["perturbation_macro"][mk])
            ms.append(mv)
            elo.append(lo)
            ehi.append(hi)
        bars_m = ax_f.bar(xm + offs_m[m_i], ms, width=bw_m * 0.90, color=mcol, label=mlbl, zorder=3)
        if mid == "subspace":
            for xi, b, mv, hi in zip(xm, bars_m, ms, ehi):
                b.set_edgecolor(TEAL_DARK)
                b.set_linewidth(0.85)
                ax_f.text(xi + offs_m[m_i], mv + hi + 0.015, f"{mv:.3f}", ha="center", va="bottom", fontsize=6.35, fontweight="bold", color=TEAL_DARK)
        ax_f.errorbar(xm + offs_m[m_i], ms, yerr=[elo, ehi], fmt="none", ecolor="#1E293B", elinewidth=0.7, capsize=1.4, zorder=5)

    ax_f.set_xticks(xm)
    ax_f.set_xticklabels([ml for _, ml in mp_metrics], fontsize=7.0, color=INK)
    ax_f.set_ylim(0.0, 0.90)
    ax_f.set_ylabel("Mean Score across All 713 Perturbations ↑", fontsize=7.6, color=SLATE)
    ax_f.tick_params(axis="y", labelsize=7.0)
    ax_f.set_title("f  Scaling across seven screens (713 perturbations, 986 cell-type splits)", fontsize=8.6, fontweight="bold", loc="left", pad=12)
    ax_f.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.15, columnspacing=0.7, handlelength=1.1)

    return _save_both(fig, "paper_fig2_benchmark_comparison")


# ==============================================================================
# EXTENDED DATA FIG 1: SPLIT-HALF CONTROL CALIBRATION, OVERLAP AUDIT & PAIRED TESTS
# ==============================================================================
def make_ed_fig1_calibration_and_paired(doc: Mapping[str, Any]) -> List[Path]:
    v_dec = doc["views"]["cellgemma_decontam_3suite"]
    v_aud = doc["views"]["cellgemma_audit_replogle"]
    v_s1 = doc["views"]["s1_4suite"]
    v_mp = doc["views"]["s2_maxperturb"]

    fig = plt.figure(figsize=(13.5, 4.5), dpi=400)
    fig.patch.set_facecolor(BG)

    ax_a = fig.add_axes([0.168, 0.14, 0.188, 0.74])
    ax_b = fig.add_axes([0.420, 0.16, 0.224, 0.72])
    ax_c = fig.add_axes([0.812, 0.14, 0.174, 0.74])

    # --- Panel a: Split-half pseudoreplicate vs constant-mean bounds (Miller et al., 2026) ---
    _clean_ax(ax_a, "x")
    diag_models = [
        ("dataset_mean", "Mean Perturbed State (neg. ctrl)", ROSE_SOFT),
        ("cellgemma", "CellGemma-E4B* (2026)", VIOLET),
        ("pca_ridge", "PCA + Ridge (Ahlmann-Eltze, 2025)", LIGHT_BAR),
        ("perturb_mean", "Pooled Mean Shift", LIGHT_BAR),
        ("scvi", "scVI (Lopez et al., 2018)", "#818CF8"),
        ("cpa_scgen", "CPA / scGen (Lotfollahi, 2023)", "#4F46E5"),
        ("subspace", "PerturbPrism (Ours)", TEAL),
    ]
    ya = np.arange(len(diag_models))
    bh = 0.36
    uncal = [float(v_dec["models"][m]["benchmark_macro"]["d_hvg"]["mean"]) for m, _, _ in diag_models]
    cal_wr2 = [float(v_dec["models"][m]["benchmark_macro"]["weighted_r2_deltactrl"]["mean"]) for m, _, _ in diag_models]
    td_wr2 = float(v_dec["models"]["technical_duplicate"]["benchmark_macro"]["weighted_r2_deltactrl"]["mean"])

    ax_a.axvline(td_wr2, color=TEAL_DARK, ls="--", lw=1.0, alpha=0.85, zorder=2)
    b_u = ax_a.barh(ya + bh / 2.0, uncal, height=bh * 0.88, color=PALE_BAR, zorder=3)
    b_u[0].set_facecolor(ROSE_SOFT)
    b_u[0].set_edgecolor(ROSE)
    b_u[0].set_linewidth(0.85)
    b_c = ax_a.barh(ya - bh / 2.0, cal_wr2, height=bh * 0.88, color=[c for _, _, c in diag_models], zorder=3)
    b_c[0].set_edgecolor(ROSE)
    b_c[0].set_linewidth(0.85)
    for i, (u_v, c_v) in enumerate(zip(uncal, cal_wr2)):
        ax_a.text(u_v + 0.01, ya[i] + bh / 2.0, f"{u_v:.3f}", fontsize=5.95, color=ROSE if i == 0 else MUTED, va="center", fontweight="bold" if i == 0 else "normal")
        ax_a.text(max(c_v, 0.0) + 0.01, ya[i] - bh / 2.0, f"{c_v:.3f}", fontsize=6.05, color=TEAL_DARK if i == len(diag_models) - 1 else INK, va="center", fontweight="bold" if i == len(diag_models) - 1 else "normal", bbox=dict(facecolor=BG, edgecolor="none", pad=0.45))

    ax_a.axvline(0.0, color="#CBD5E1", lw=0.8)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([lbl for _, lbl, _ in diag_models], fontsize=6.65)
    ax_a.get_yticklabels()[0].set_color(ROSE)
    ax_a.get_yticklabels()[-1].set_fontweight("bold")
    ax_a.get_yticklabels()[-1].set_color(TEAL_DARK)
    ax_a.set_xlim(-0.04, 0.56)
    ax_a.set_ylim(-0.6, len(diag_models) + 0.78)
    ax_a.set_xlabel("Mean Score (PBMC, CRISPRi & Tahoe) ↑", fontsize=7.2, color=SLATE)
    ax_a.set_title("a  Raw correlation vs. calibrated R²", fontsize=8.4, fontweight="bold", loc="left", pad=10)
    ax_a.legend(
        handles=[
            Patch(facecolor=PALE_BAR, label="Raw shift Pearson (2,000 HVGs)"),
            Patch(facecolor=TEAL, label="DEG-Weighted R² (Miller et al., 2026)"),
            Line2D([0], [0], color=TEAL_DARK, ls="--", lw=1.0, label="50/50 Split-Half Pseudoreplicate R²"),
        ],
        loc="upper right",
        frameon=False,
        fontsize=5.75,
    )

    # --- Panel b: Training overlap audit on Replogle CRISPRi (8 in-corpus vs 20 held-out) ---
    _clean_ax(ax_b, "y")
    aud_models = [
        ("pca_ridge", "PCA+Ridge\n(2025)", LIGHT_BAR),
        ("perturb_mean", "Pooled\nMean Shift", "#64748B"),
        ("cellgemma", "CellGemma\n(2026)", VIOLET),
        ("scvi", "scVI\n(2018)", "#818CF8"),
        ("cpa_scgen", "CPA /\nscGen\n(2023)", "#4F46E5"),
        ("subspace", "PerturbPrism\n(Ours)", TEAL),
    ]
    xb = np.arange(len(aud_models))
    wb = 0.36
    in_cci = [float(v_aud["models"][m]["benchmark_macro"]["cci"]["mean"]) for m, _, _ in aud_models]
    oos_cci = [float(v_dec["models"][m]["per_benchmark"]["replogle_vcc_quarantined"]["cci"]["mean"]) for m, _, _ in aud_models]
    ax_b.bar(xb - wb / 2.0, in_cci, width=wb * 0.90, color=[c for _, _, c in aud_models], alpha=0.40, label="8 knockdowns in CellGemma training", zorder=3)
    bars_oos = ax_b.bar(xb + wb / 2.0, oos_cci, width=wb * 0.90, color=[c for _, _, c in aud_models], alpha=0.95, label="20 knockdowns excluded from training", zorder=3)
    bars_oos[-1].set_edgecolor(TEAL_DARK)
    bars_oos[-1].set_linewidth(0.85)
    for i, (vi, vo) in enumerate(zip(in_cci, oos_cci)):
        ax_b.text(xb[i] - wb / 2.0, vi + 0.012, f"{vi:.2f}", ha="center", va="bottom", fontsize=5.85, color=MUTED)
        ax_b.text(xb[i] + wb / 2.0, vo + 0.012, f"{vo:.2f}", ha="center", va="bottom", fontsize=5.95, fontweight="bold" if i in (2, 5) else "normal", color=VIOLET_DARK if i == 2 else (TEAL_DARK if i == 5 else INK))
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl, _ in aud_models], fontsize=6.25, linespacing=1.05)
    ax_b.get_xticklabels()[-1].set_fontweight("bold")
    ax_b.get_xticklabels()[-1].set_color(TEAL_DARK)
    ax_b.set_ylim(0.0, 0.89)
    ax_b.set_ylabel("CRISPRi Mean Calibrated Score ↑", fontsize=7.2, color=SLATE)
    ax_b.set_title("b  Pretraining overlap vs. unseen CRISPRi", fontsize=8.4, fontweight="bold", loc="left", pad=10)
    ax_b.legend(loc="upper left", frameon=False, fontsize=6.0)

    # --- Panel c: Paired perturbation-clustered bootstrap forest plot ---
    _clean_ax(ax_c, "x")
    p_dec_sub = v_dec["models"]["subspace"]["paired_tests"]
    p_s1_sub = v_s1["models"]["subspace"]["paired_tests"]
    p_mp_sub = v_mp["models"]["subspace"]["paired_tests"]

    def _from_sub_pt(pt_entry: Mapping[str, Any], mk: str = "cci", use_pert: bool = False) -> Tuple[float, float, float, str]:
        e = pt_entry[mk]
        if use_pert:
            d = float(e["delta_pert_macro"])
            lo, hi = float(e["delta_pert_macro_ci95_low"]), float(e["delta_pert_macro_ci95_high"])
        else:
            d = float(e["delta_bench_macro"])
            lo, hi = float(e["delta_bench_macro_ci95_low"]), float(e["delta_bench_macro_ci95_high"])
        p = float(e["wilcoxon_p"])
        w, n = int(e["wins"]), int(e["n_perturbations"])
        p_str = f"{w}/{n} (P={p:.1e})" if p < 1e-3 else f"{w}/{n} (P={p:.3f})"
        return d, lo, hi, p_str

    forest_rows = [
        ("PBMC+CRISPRi+Tahoe (Cal. Score): vs PCA+Ridge", *_from_sub_pt(p_dec_sub["vs_pca_ridge"], "cci"), TEAL),
        ("PBMC+CRISPRi+Tahoe (Cal. Score): vs Mean Shift", *_from_sub_pt(p_dec_sub["vs_perturb_mean"], "cci"), TEAL),
        ("PBMC+CRISPRi+Tahoe (DEG R²): vs PCA+Ridge", *_from_sub_pt(p_dec_sub["vs_pca_ridge"], "weighted_r2_deltactrl"), CYAN),
        ("PBMC+CRISPRi+Tahoe (DEG R²): vs Mean Shift", *_from_sub_pt(p_dec_sub["vs_perturb_mean"], "weighted_r2_deltactrl"), CYAN),
        ("+ Human Liver Donors (Cal. Score): vs PCA+Ridge", *_from_sub_pt(p_s1_sub["vs_pca_ridge"], "cci"), TEAL),
        ("+ Human Liver Donors (Cal. Score): vs Mean Shift", *_from_sub_pt(p_s1_sub["vs_perturb_mean"], "cci"), TEAL),
        ("All 7 Screens, P=713 (Cal. Score): vs PCA+Ridge", *_from_sub_pt(p_mp_sub["vs_pca_ridge"], "cci", use_pert=True), NAVY_ACCENT),
        ("All 7 Screens, P=713 (Cal. Score): vs Mean Shift", *_from_sub_pt(p_mp_sub["vs_perturb_mean"], "cci", use_pert=True), NAVY_ACCENT),
    ]
    forest_rows = list(reversed(forest_rows))
    yc = np.arange(len(forest_rows))
    ax_c.axvline(0.0, color=ROSE, ls="--", lw=1.0, zorder=2)
    for yi, (rlbl, dv, lo, hi, ptxt, rcol) in enumerate(forest_rows):
        ax_c.errorbar([dv], [yi], xerr=[[max(0.0, dv - lo)], [max(0.0, hi - dv)]], fmt="o", color=rcol, markersize=4.6, elinewidth=1.35, capsize=2.4, zorder=4)
        ax_c.text(0.240, yi, ptxt, fontsize=5.8, color=SLATE, va="center", ha="left")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r[0] for r in forest_rows], fontsize=6.35, color=INK)
    ax_c.set_xlim(-0.02, 0.44)
    ax_c.set_xticks([0.0, 0.1, 0.2])
    ax_c.set_xlabel("Paired Gain (PerturbPrism − Baseline) ↑", fontsize=7.2, color=SLATE)
    ax_c.set_title("c  Paired bootstrap gains & Wilcoxon tests", fontsize=8.4, fontweight="bold", loc="left", pad=10)

    return _save_both(fig, "paper_ed_fig1_calibration_and_paired")


# ==============================================================================
# EXTENDED DATA FIG 2: PARAMETER PARETO FRONTIER & PER-SCREEN SCALING
# ==============================================================================
def make_ed_fig2_pareto_and_screens(doc: Mapping[str, Any]) -> List[Path]:
    v_dec = doc["views"]["cellgemma_decontam_3suite"]["models"]
    v_mp = doc["views"]["s2_maxperturb"]["models"]

    fig = plt.figure(figsize=(12.8, 4.55), dpi=400)
    fig.patch.set_facecolor(BG)
    ax_a = fig.add_axes([0.065, 0.14, 0.445, 0.75])
    ax_b = fig.add_axes([0.565, 0.16, 0.415, 0.73])

    # --- Panel a: Parameter count vs Mean Calibrated Score ---
    _clean_ax(ax_a, "both")

    pareto_specs = [
        ("subspace", "PerturbPrism (Ours, 0 weights)", 0.0, TEAL, (12, 5), False),
        ("nearest_celltype", "Nearest Cell-Type Shift", 0.0, LIGHT_BAR, (10, 5), False),
        ("perturb_mean", "Pooled Mean Shift", 0.0, LIGHT_BAR, (10, -11), False),
        ("pca_ridge", "PCA + Ridge (2025; 30K)", 3e4, LIGHT_BAR, (-78, -20), False),
        ("linear_ridge_transfer", "Cross-Context PC Ridge (0.97M)", 9.7e5, LIGHT_BAR, (-64, 12), False),
        ("cpa_scgen", "CPA / scGen (2023; 15.8M)", 1.58e7, "#4F46E5", (-102, 16), True),
        ("scvi", "scVI (2018; 19.4M)", 1.94e7, "#818CF8", (10, 4), True),
        ("scgpt", "scGPT (2024; 52M)", 5.19e7, "#38BDF8", (-84, -6), True),
        ("published_stack", "Stack (2026; 218M)", 2.178e8, "#38BDF8", (-84, -12), True),
        ("geneformer_v2", "Geneformer V2 (2023; 316M)", 3.164e8, "#38BDF8", (-128, -6), True),
        ("transcriptformer", "TranscriptFormer (2025; 430M)", 4.299e8, "#38BDF8", (-144, 12), True),
        ("uce", "UCE (2024; 650M)", 6.748e8, "#38BDF8", (8, -16), True),
        ("cellgemma", "CellGemma-E4B* (2026; 4.5B)", 4.5e9, VIOLET, (-54, 28), True),
    ]

    pp_tfm = float(v_dec["subspace"]["benchmark_macro"]["cci"]["mean"])
    ax_a.axhline(pp_tfm, color=TEAL, ls="--", lw=1.1, alpha=0.75, zorder=2)

    for mid, mlbl, n_par, col, (dx, dy), use_arrow in pareto_specs:
        xv = math.log10(1.0 + n_par)
        mv, lo, hi = _asym_err(v_dec[mid]["benchmark_macro"]["cci"])
        sz = 82 if mid == "subspace" else 42
        ax_a.errorbar([xv], [mv], yerr=[[lo], [hi]], fmt="none", ecolor="#E2E8F0", elinewidth=0.9, capsize=2.0, zorder=3)
        ax_a.scatter([xv], [mv], s=sz, color=col, edgecolors=INK if mid == "subspace" else "white", linewidths=1.0 if mid == "subspace" else 0.5, zorder=5)
        ax_a.annotate(
            mlbl,
            (xv, mv),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.1,
            fontweight="bold" if mid == "subspace" else "normal",
            color=TEAL_DARK if mid == "subspace" else SLATE,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55) if use_arrow else None,
        )

    ax_a.set_xlim(-0.45, 10.75)
    ax_a.set_xticks([0, 4, 6, 7, 8, 9, 10])
    ax_a.set_xticklabels(["0\n(closed-form)", "$10^4$", "$10^6$", "$10^7$", "$10^8$", "$10^9$", "$10^{10}$"], fontsize=6.9)
    ax_a.set_ylim(0.12, 0.63)
    ax_a.set_xlabel("Model Parameter Scale, $\\log_{10}(1 + \\mathrm{parameters})$", fontsize=7.8, color=SLATE)
    ax_a.set_ylabel("Mean Calibrated Score (PBMC, CRISPRi & Tahoe) ↑", fontsize=7.4, color=SLATE)
    ax_a.set_title("a  Accuracy vs. parameter scale across all 13 evaluated models", fontsize=8.6, fontweight="bold", loc="left", pad=10)

    # --- Panel b: Per-screen breakdown across 5 large-cohort screens (±1 SEM) ---
    _clean_ax(ax_b, "y")

    screens = [
        ("openproblems_full", "PBMC\nDrugs\n(P=14)"),
        ("replogle_hepg2_full", "HepG2\nCRISPRi\n(P=250)"),
        ("replogle_rpe1_full", "RPE1\nCRISPRi\n(P=180)"),
        ("tahoe_full", "Tahoe-100M\nDrugs\n(P=250)"),
        ("liver_full", "Human\nLiver\n(P=13)"),
    ]
    scr_models = [
        ("pca_ridge", "PCA + Ridge (Ahlmann-Eltze, 2025)", PALE_BAR),
        ("perturb_mean", "Pooled Mean Shift", LIGHT_BAR),
        ("nearest_celltype", "Nearest Cell-Type Shift", CYAN),
        ("subspace", "PerturbPrism (Ours)", TEAL),
    ]

    xs_b = np.arange(len(screens))
    bw_s = 0.19
    offs_s = (np.arange(len(scr_models)) - (len(scr_models) - 1) / 2.0) * bw_s
    for m_i, (mid, mlbl, mcol) in enumerate(scr_models):
        ms, sems = [], []
        for skey, _ in screens:
            mv, sv = _sem_err(v_mp[mid]["per_benchmark"][skey]["cci"])
            ms.append(mv)
            sems.append(sv)
        bars_s = ax_b.bar(xs_b + offs_s[m_i], ms, width=bw_s * 0.90, color=mcol, label=mlbl, zorder=3)
        if mid == "subspace":
            for xi, b, mv, sv in zip(xs_b, bars_s, ms, sems):
                b.set_edgecolor(TEAL_DARK)
                b.set_linewidth(0.8)
                ax_b.text(xi + offs_s[m_i], mv + sv + 0.012, f"{mv:.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=TEAL_DARK)
        ax_b.errorbar(xs_b + offs_s[m_i], ms, yerr=sems, fmt="none", ecolor="#1E293B", elinewidth=0.7, capsize=1.3, zorder=5)

    ax_b.set_xticks(xs_b)
    ax_b.set_xticklabels([sl for _, sl in screens], fontsize=6.6, color=INK, linespacing=1.06)
    ax_b.set_ylim(0.0, 0.84)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_b.set_ylabel("Per-Screen Mean Calibrated Score (±1 SEM) ↑", fontsize=7.4, color=SLATE)
    ax_b.set_title("b  Per-screen accuracy across large-cohort screens (±1 SEM)", fontsize=8.5, fontweight="bold", loc="left", pad=10)
    ax_b.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.15, columnspacing=0.75, handlelength=1.1)

    return _save_both(fig, "paper_ed_fig2_pareto_and_screens")


def main() -> int:
    doc = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    written: List[Path] = []
    written.extend(make_fig1_perturbprism_method(doc))
    written.extend(make_fig2_benchmark_comparison(doc))
    written.extend(make_ed_fig1_calibration_and_paired(doc))
    written.extend(make_ed_fig2_pareto_and_screens(doc))
    for p in written:
        print(f"Wrote {p.relative_to(REPO_ROOT)} ({p.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
