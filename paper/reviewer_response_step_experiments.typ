// =============================================================================
// PerturbPrism Review Experiments (Plain Academic Layout)
// =============================================================================

#let ink = rgb("#111827")
#let muted = rgb("#4B5563")
#let rule-dark = rgb("#1F2937")
#let rule-light = rgb("#D1D5DB")
#let row-tint = rgb("#F9FAFB")

#set document(
  title: "PerturbPrism Review Experiments",
  author: ("Chris Probert",),
)

#set page(
  paper: "us-letter",
  margin: (top: 0.60in, bottom: 0.60in, left: 0.72in, right: 0.72in),
  footer: context [
    #set text(font: "Liberation Serif", size: 8.5pt, fill: muted)
    #align(center)[#counter(page).display("1 / 1", both: true)]
  ],
)

#set text(
  font: ("Liberation Serif", "New Computer Modern"),
  size: 9.3pt,
  fill: ink,
  lang: "en",
)

#set par(
  justify: true,
  leading: 0.54em,
  spacing: 0.65em,
)

#show table.cell: set par(justify: false)
#show math.equation: set text(font: "New Computer Modern Math", size: 9.3pt)

#show heading.where(level: 1): it => {
  v(0.8em)
  block(
    below: 0.35em,
    breakable: false,
    text(size: 11.2pt, weight: "bold", fill: ink, it.body),
  )
}

#show heading.where(level: 2): it => {
  v(0.5em)
  block(
    below: 0.28em,
    breakable: false,
    text(size: 9.8pt, weight: "bold", fill: ink, it.body),
  )
}

#let quote-line(body) = block(
  width: 100%,
  inset: (left: 10pt, right: 6pt, top: 2pt, bottom: 2pt),
  stroke: (left: 1.2pt + rule-light),
  breakable: false,
  text(size: 9pt, style: "italic", fill: muted, body),
)

#let plain-table(columns: auto, align: auto, header: (), ..rows) = table(
  columns: columns,
  align: align,
  inset: (x: 5pt, y: 3.5pt),
  stroke: (x, y) => (
    top: if y == 0 { 1pt + rule-dark } else if y == 1 { 0.6pt + rule-dark } else { 0pt },
    bottom: 0.4pt + rule-light,
    left: 0pt,
    right: 0pt,
  ),
  fill: (_, y) => if y == 0 { row-tint } else { none },
  table.header(..header.map(h => text(size: 8.4pt, weight: "bold", h))),
  ..rows,
)

// =============================================================================
// TITLE
// =============================================================================

#text(size: 14.5pt, weight: "bold")[PerturbPrism Review Experiments]

#v(4pt)

== Summary of Planned Method & Manuscript Changes

#plain-table(
  columns: (0.65fr, 2.15fr, 1.3fr, 1.9fr),
  align: (left, left, left, left),
  header: ([Step], [Reviewer Suggestion Tested], [Decision], [Empirical Rationale (CCI)]),
  [*Step 1*],
  [Compare $sqrt(n) dot cos^2$ vs. $sqrt(n)$ alone, $cos^2$ alone, and inverse-SE weighting],
  [*Adopt* ($cos^2$ alone)],
  [Improves multi-CT CCI by *+0.0064* (`0.5915 → 0.5978`) and 3-suite / 7-screen by *+0.0036* / *+0.0028*; simpler rule.],
  [*Step 2*],
  [Build 64d SVD basis strictly from reference cells (`V_ref_64`, no target-time recomputation)],
  [*Report* (keep `V_joint_64`)],
  [Useful caching option (`−0.0037` to `−0.0044` CCI), but `V_joint_64` wins 11/12 screens, adds robustness on divergent targets, and Step 4a already runs a query SVD.],
  [*Step 3*],
  [Test downregulation damping ($gamma^arrow.b$) and upregulation damping ($gamma^arrow.t$) separately],
  [*Adopt* (drop $gamma^arrow.t$)],
  [100% of Step 3 gain comes from $gamma^arrow.b$; dropping $gamma^arrow.t$ removes 3 hyperparameters for `<= 0.0006` CCI change.],
  [*Step 4a*],
  [Estimate smoothing basis from reference perturbation shifts (`V_delta_lopo`) vs. target controls (`V_q`)],
  [*Adopt* (hybrid `V_q + V_delta`)],
  [Orthonormal union of 16d `V_q` + 16d LOPO `V_delta` improves *all three suites* (`+0.0018`, `+0.0060`, `+0.0050`).],
  [*Step 4b*],
  [Test whether contrast restoration is still needed under weaker preceding shrinkage],
  [*Report* (keep gated)],
  [Weaker Step 2 hurts CCI; weaker `V_q` cuts decol lift (`+0.0167 → +0.0011` on 7-screen). Keep gated + report tradeoff.],
)

// =============================================================================
// STEP 1
// =============================================================================

= Step 1: Reference Cell-Type Weighting Rules

#quote-line[
  "Could you compare the combined weighting rule with weighting by the square root of the treated-cell count alone and by squared cosine similarity alone? You could also consider replacing the square-root treated-cell count with the inverse standard error of the estimated mean shift."
]

Six of the 12 benchmarks contain multiple reference cell types ($C >= 2$) where Step 1 weighting is active (`replogle_perturbseq`, `replogle_vcc_quarantined`, `replogle_hepg2_full`, `replogle_rpe1_full`, `perturb_sapiens_cytokine_full`, and `perturb_sapiens_drug_full`); the other six have $C = 1$ (identical weights under all rules). Alongside $sqrt(n)$ alone, $cos^2$ alone, and uniform weighting ($n_(p,c) >= 2$), we evaluated three inverse-SE formulations: (i) scalar cell-type inverse HVG-RMS SE, $"SE"_(p,c)^"rms" = sqrt(|H|^(-1) sum_(g in H) "SE"_(p,c,g)^2)$; (ii) gene-wise inverse SE, $max("SE"_(p,c,g), 10^(-2))^(-1)$ (floored to prevent unexpressed zero-variance genes from dominating); and (iii) gene-wise inverse variance, $max("SE"_(p,c,g), 10^(-2))^(-2)$.

#plain-table(
  columns: (2.3fr, 1.15fr, 0.95fr, 0.95fr, 0.95fr, 0.95fr),
  align: (left, right, right, right, right, right),
  header: ([Step 1 Weighting Rule], [Multi-CT (6) CCI], [3-Suite CCI], [7-Screen CCI], [Replogle VCC], [Replogle HepG2]),
  [Combined $sqrt(n) dot cos^2$ (current default)], [0.5915 (`0.0000`)], [0.5369], [0.5581], [0.5349], [0.6285],
  [*$cos^2$ alone (adopted)*], [*0.5978 (`+0.0064`)*], [*0.5404*], [*0.5609*], [*0.5456*], [*0.6488*],
  [Uniform ($n_(p,c) >= 2$)], [0.5976 (`+0.0061`)], [0.5403], [0.5607], [0.5453], [0.6477],
  [$sqrt(n)$ alone], [0.5911 (`-0.0003`)], [0.5364], [0.5580], [0.5337], [0.6277],
  [Scalar inv-SE ($"SE"_"rms"^(-1)$) $dot cos^2$], [0.5936 (`+0.0022`)], [0.5373], [0.5588], [0.5363], [0.6333],
  [Scalar inv-SE ($"SE"_"rms"^(-1)$) alone], [0.5934 (`+0.0020`)], [0.5372], [0.5586], [0.5360], [0.6324],
  [Gene-wise inv-SE ($"SE"_g^(-1)$) $dot cos^2$], [0.5925 (`+0.0011`)], [0.5373], [0.5590], [0.5363], [0.6372],
  [Gene-wise inv-SE ($"SE"_g^(-1)$) alone], [0.5923 (`+0.0009`)], [0.5372], [0.5589], [0.5359], [0.6364],
  [Gene-wise inv-variance ($"SE"_g^(-2)$) $dot cos^2$], [0.5865 (`-0.0050`)], [0.5322], [0.5566], [0.5209], [0.6230],
)

*Findings & Plan:* Both inverse-SE variants consistently outperform $sqrt(n) dot cos^2$ (`+0.0011` to `+0.0022` on multi-CT), whereas aggressive inverse-variance weighting ($"SE"_g^(-2)$) over-concentrates on low-variance strata and degrades CCI (`-0.0050`). Most notably, **$cos^2$ alone** is the top performer across every suite (`+0.0064` over default on multi-CT; `+0.0203` on `replogle_hepg2_full`), because $sqrt(n)$ over-weights the single largest reference line when all valid strata already pass the minimum cell-count threshold. We will simplify Step 1 to $cos^2$ weighting alone (with the $n_(p,c) >= 2$ filter) and report the full precision-weighting comparison in Extended Data.

// =============================================================================
// STEP 2
// =============================================================================

#pagebreak()

= Step 2: Reference-Only 64d Basis (`V_ref_64`) vs. Joint Basis (`V_joint_64`)

#quote-line[
  "Evaluate constructing the 64d basis just using reference cells such that the basis does not need to be recomputed each time a new target cell type is added."
]

We extracted the exact canonical reference cells (`ctx_norm`) for all 12 benchmarks and computed a 64d truncated SVD basis strictly on reference cells (`V_ref_64`, subsampled to $lt.eq 16,384$ cells with the same seed), replacing `V_joint_64` in Step 2 so the basis is computed once during `.fit()` and never recomputed for new target cell types.

#plain-table(
  columns: (1.85fr, 0.95fr, 0.95fr, 0.85fr, 1.15fr, 1.15fr, 1.1fr),
  align: (left, right, right, right, right, right, right),
  header: ([Benchmark Suite], [`V_joint_64`], [`V_ref_64`], [$Delta$ CCI], [w$R^2$ (`J → R`)], [rDEG (`J → R`)], [NIR (`J → R`)]),
  [`decontam_3suite` (42 perts)], [0.5369], [0.5326], [`-0.0043`], [0.333 → 0.329], [0.531 → 0.522], [0.773 → 0.773],
  [`s2_maxperturb` (713 perts)], [0.5581], [0.5543], [`-0.0037`], [0.330 → 0.328], [0.561 → 0.557], [0.790 → 0.787],
  [`s1_4suite` (34 perts)], [0.5617], [0.5574], [`-0.0044`], [0.451 → 0.446], [0.534 → 0.526], [0.788 → 0.788],
)

*Findings & Plan:* Across the 12 benchmarks, the mean principal-angle cosine overlap between `V_ref_64` and `V_joint_64` ranges from `0.526` to `0.773`, yet downstream performance shifts by only `-0.0037` to `-0.0044` CCI (`>99%` retained; `+0.0005` on `replogle_vcc_quarantined`). This is a very interesting finding and suggests an easy caching optimization when amortizing across many target cell types. However, `V_joint_64` consistently outperforms `V_ref_64` on 11 of 12 benchmarks—with the largest gains on the most transcriptionally divergent target lineages (`+0.0119` on `perturb_sapiens_cytokine_full`, `+0.0075` on `openproblems_full`)—and PerturbPrism already computes a target-control SVD in Step 4a (`<0.5s` on CPU). We therefore opt to retain `V_joint_64` as the default for added robustness on divergent target cell types, while reporting `V_ref_64` in the paper as a viable reference-only option.

// =============================================================================
// STEP 3
// =============================================================================

= Step 3: Separate Basal Damping for Decreases vs. Increases

#quote-line[
  "Damping predicted decreases when baseline expression is low makes sense to me. The rationale for damping increases is less clear. Could you test the added value of the two adjustments separately?"
]

We ran a $2 times 2$ factorial ablation isolating downregulation damping ($gamma^arrow.b$) and upregulation damping ($gamma^arrow.t$) while holding direct CRISPRi knockdown constant:

#plain-table(
  columns: (2.1fr, 1.25fr, 1.25fr, 1.25fr, 1.15fr),
  align: (left, right, right, right, right),
  header: ([Step 3 Basal Gate Variant], [`decontam_3suite`], [`s2_maxperturb`], [`s1_4suite`], [7-Screen WMSE]),
  [Both $gamma^arrow.b$ and $gamma^arrow.t$ (current default)], [0.5369 (`0.0000`)], [0.5581 (`0.0000`)], [0.5617 (`0.0000`)], [0.3175],
  [*Downregulation $gamma^arrow.b$ only (adopted)*], [*0.5369 (`+0.0001`)*], [*0.5577 (`-0.0004`)*], [*0.5612 (`-0.0006`)*], [0.3165],
  [Upregulation $gamma^arrow.t$ only], [0.5326 (`-0.0043`)], [0.5444 (`-0.0137`)], [0.5544 (`-0.0073`)], [0.2736],
  [Neither (no basal gate)], [0.5326 (`-0.0042`)], [0.5447 (`-0.0134`)], [0.5545 (`-0.0073`)], [0.2727],
)

*Findings & Plan:* The reviewer's intuition is completely borne out: nearly 100% of Step 3's gain comes from downregulation damping ($gamma^arrow.b$) (`+0.0043` on 3-suite, `+0.0130` on 7-screen, `+0.044` WMSE), whereas upregulation damping ($gamma^arrow.t$) adds effectively zero (`-0.0001` to `+0.0006` CCI). We will remove $gamma^arrow.t$ from PerturbPrism, eliminating 3 of the 5 basal-gate hyperparameters (`upreg_pseudo`, `upreg_alpha`, `upreg_ratio`) with virtually zero change in accuracy.

// =============================================================================
// STEP 4A & 4B
// =============================================================================

#pagebreak()

= Step 4: Perturbation-Response Smoothing Basis & Contrast Restoration

== 4a. Reference Perturbation-Response Basis (`V_delta_lopo`) vs. Target Control Covariance (`V_q`)

#quote-line[
  "Smoothing the predicted shifts using cross-sectional gene covariance in untreated target cells makes sense. I'd also consider estimating a basis from the treated-minus-control mean shifts across perturbations in the reference cells, so the smoothing can reflect which genes tend to respond to the perturbation together."
]

To avoid self-projection leakage when $P <= 32$, we constructed a leave-one-perturbation-out (LOPO) SVD basis from the other $P - 1$ perturbations' reference shifts (`V_delta_lopo` on pooled `delta_c[p' != p]`, and `V_delta_lopo_ct` on all valid `(p' != p, c)` pairs), plus an orthonormal hybrid union of top-16 `V_q` and top-16 LOPO `V_delta`, all blended with the same $lambda_q$:

#plain-table(
  columns: (2.2fr, 1.6fr, 1.6fr, 1.05fr),
  align: (left, right, right, right),
  header: ([Step 4a Smoothing Basis], [3-Suite CCI (w$R^2$/rDEG/NIR)], [7-Screen CCI (w$R^2$/rDEG/NIR)], [4-Suite CCI]),
  [`V_q` (32d target ctrl, default)], [0.5369 (`0.333`/`0.531`/`0.773`)], [0.5581 (`0.330`/`0.561`/`0.790`)], [0.5617],
  [LOPO `V_delta` (pooled shifts)], [0.5336 (`0.324`/`0.527`/`0.776`)], [0.5573 (`0.301`/`0.573`/`0.802`)], [0.5602],
  [LOPO `V_delta` (all `(p', c)` shifts)], [0.5332 (`0.324`/`0.526`/`0.776`)], [0.5573 (`0.302`/`0.573`/`0.801`)], [0.5605],
  [*Hybrid 16d `V_q` + 16d LOPO `V_delta` (adopted)*], [*0.5387 (`+0.0018`)* (`0.329`/`0.534`/`0.778`)], [*0.5641 (`+0.0060`)* (`0.308`/`0.580`/`0.807`)], [*0.5668 (`+0.0050`)*],
  [No smoothing ($lambda_q = 0$)], [0.5350 (`0.321`/`0.529`/`0.781`)], [0.5681 (`0.312`/`0.582`/`0.817`)], [0.5660],
)

*Findings & Plan:* Replacing `V_q` outright with LOPO `V_delta` trades lower w$R^2$ for higher rDEG and NIR, ending slightly below default on 3-suite (`-0.0033`). However, combining both bases (`16d V_q + 16d LOPO V_delta`) outperforms `V_q` alone across all three suites (`+0.0018`, `+0.0060`, `+0.0050` CCI), capturing both target-cell-type expression geometry and perturbation co-response modules. We will adopt the hybrid `V_q + LOPO V_delta` basis in Step 4a (falling back cleanly to `V_q` when $P = 1$).

== 4b. Contrast Restoration (`restore_contrast`) Under Weaker Preceding Shrinkage

#quote-line[
  "Could you test whether contrast restoration is still necessary if the preceding steps apply less shrinkage? Weaker shrinkage may preserve more of the differences between perturbations in the first place."
]

We swept seven preceding-shrinkage regimes—relaxing Step 2 denoising and/or Step 4a `V_q` blending by 50% or 100%—each with `restore_contrast` ON (`+decol`) vs. OFF (`-decol`), while logging pre-restoration max off-diagonal cosine collinearity (`max_cos`) and how many benchmarks crossed the `0.72` trigger threshold:

#plain-table(
  columns: (1.75fr, 1.35fr, 0.85fr, 1.35fr, 0.85fr),
  align: (left, right, right, right, right),
  header: ([Preceding Shrinkage Regime], [3-Suite `+` / `−` (Lift)], [3-S `max_cos`], [7-Screen `+` / `−` (Lift)], [7-S `max_cos`]),
  [*Standard (`full`)*], [*0.5369* / 0.5236 (*`+0.0133`*)], [0.788 (3/3)], [0.5581 / 0.5414 (*`+0.0167`*)], [0.866 (7/7)],
  [Half Step 2 (`weak_s2`)], [0.5281 / 0.5222 (`+0.0059`)], [0.718 (2/3)], [0.5553 / 0.5422 (`+0.0131`)], [0.832 (7/7)],
  [No Step 2 (`no_s2`)], [0.5116 / 0.5116 (`+0.0000`)], [0.640 (0/3)], [0.5467 / 0.5368 (`+0.0099`)], [0.792 (5/7)],
  [Half Step 4a (`weak_vq`)], [0.5367 / 0.5266 (`+0.0101`)], [0.773 (3/3)], [0.5661 / 0.5572 (`+0.0089`)], [0.853 (7/7)],
  [No Step 4a (`no_vq`)], [0.5350 / 0.5292 (`+0.0058`)], [0.759 (3/3)], [*0.5681* / *0.5671* (*`+0.0011`*)], [0.845 (7/7)],
  [Half both (`weak_both`)], [0.5269 / 0.5238 (`+0.0031`)], [0.700 (2/3)], [0.5627 / 0.5577 (`+0.0050`)], [0.818 (6/7)],
  [No both (`no_both`)], [0.5083 / 0.5083 (`+0.0000`)], [0.597 (0/3)], [0.5520 / 0.5555 (`-0.0035`)], [0.761 (5/7)],
)

*Findings & Plan:* The reviewer's hypothesis is directly confirmed: weaker preceding shrinkage monotonically lowers pre-restoration collinearity (`0.788 → 0.597` on 3-suite; `0.866 → 0.761` on 7-screen) and shrinks the incremental lift of `restore_contrast`. Crucially, however, *which* step is weakened matters:
- Weakening **Step 2 denoising** eliminates the need for contrast restoration on 3-suite (`0/3` triggered), but causes a large net CCI loss (`0.5369 → 0.5281 / 0.5116`) because Step 2 noise suppression is essential for w$R^2$ and WMSE.
- Weakening or removing **Step 4a (`V_q` projection)** cuts contrast-restoration lift nearly to zero on 7-screen (`+0.0167 → +0.0011`) while raising 7-screen CCI (`0.5671` without contrast restoration vs. `0.5581` full), though full `V_q` + `restore_contrast` still leads on 3-suite (`0.5369` vs. `0.5292`).

*Net Revision Summary:* Adopting (1) $cos^2$-only context weighting, (2) downregulation-only basal gating ($gamma^arrow.b$), and (3) the hybrid `16d V_q + 16d LOPO V_delta` smoothing basis simplifies PerturbPrism (removing 3 hyperparameters) while improving accuracy across all three benchmark suites. We will retain `V_joint_64` (reporting `V_ref_64` as a fast reference-only caching option), Step 2 denoising, and the threshold-gated `restore_contrast` safeguard, explicitly documenting its transductive scope and shrinkage–collinearity tradeoff via the Step 4b diagnostic table above.

// =============================================================================
// COMBINED EVALUATION OF ACCEPTED SIMPLIFICATIONS (STEPS 1 + 3 + 4A)
// =============================================================================

#pagebreak()

= Combined Evaluation: Current PerturbPrism vs. Accepted Simplifications (1 + 3 + 4a)

To verify that the three accepted simplifications compose cleanly without negative interactions, we evaluated the cumulative progression from current PerturbPrism (21 hyperparameters) to the combined revised model (18 hyperparameters: Step 1 $cos^2$-only weighting + Step 3 downregulation-only $gamma^arrow.b$ + Step 4a hybrid `16d V_q + 16d LOPO V_delta`, keeping `V_joint_64` and gated `restore_contrast`) across all 12 held-out benchmarks.

== Cumulative Suite-Level Comparison (Equal-Weighted Benchmark Macro)

#plain-table(
  columns: (2.15fr, 1.35fr, 1.35fr, 1.35fr, 1.2fr),
  align: (left, right, right, right, right),
  header: ([Model Variant (Params)], [3-Suite CCI ($Delta$)], [7-Screen CCI ($Delta$)], [4-Suite CCI ($Delta$)], [Multi-CT (6) CCI]),
  [Current PerturbPrism (`full`, 21)], [0.5369 (`0.0000`)], [0.5581 (`0.0000`)], [0.5617 (`0.0000`)], [0.5915 (`0.0000`)],
  [\+ Step 1: $cos^2$ alone (21)], [0.5404 (`+0.0036`)], [0.5609 (`+0.0028`)], [0.5637 (`+0.0020`)], [0.5978 (`+0.0064`)],
  [\+ Step 3: drop $gamma^arrow.t$ (18)], [0.5405 (`+0.0036`)], [0.5605 (`+0.0024`)], [0.5632 (`+0.0014`)], [0.5977 (`+0.0062`)],
  [*+ Step 4a: hybrid basis (Combined, 18)*], [*0.5421 (`+0.0052`)*], [*0.5663 (`+0.0082`)*], [*0.5683 (`+0.0065`)*], [*0.6029 (`+0.0114`)*],
  [Combined without `restore_contrast` (18)], [0.5249 (`-0.0119`)], [0.5563 (`-0.0018`)], [0.5447 (`-0.0170`)], [0.5955 (`+0.0040`)],
)

On the 3-suite headline, the combined model improves CCI from `0.5369` to *`0.5421`* (`+0.0052`; within `0.002` of the 50/50 split-half pseudoreplicate at `0.544`), raising WMSE (`0.2804 → 0.2811`), rDEG (`0.5312 → 0.5371`), and NIR (`0.7728 → 0.7825`, `+0.0097`) while holding w$R^2$ steady (`0.3328 → 0.3323`). On the 7-screen MaxPerturb-Bench (713 perturbations), CCI increases by *`+0.0082`* (`0.5581 → 0.5663`), driven by gains in rDEG (`0.5610 → 0.5833`) and NIR (`0.7896 → 0.8093`).

== Per-Benchmark Breakdown: Current (`full`) vs. Combined (`1 + 3 + 4a`)

#plain-table(
  columns: (2.05fr, 0.75fr, 0.75fr, 0.8fr, 1.15fr, 1.15fr, 1.15fr),
  align: (left, right, right, right, right, right, right),
  header: ([Benchmark], [`full` CCI], [Comb. CCI], [$Delta$ CCI], [w$R^2$ (`F → C`)], [rDEG (`F → C`)], [NIR (`F → C`)]),
  [`openproblems_drug_pbmc`], [0.5842], [0.5828], [`-0.0014`], [0.392 → 0.385], [0.605 → 0.602], [0.753 → 0.758],
  [`replogle_vcc_quarantined`], [0.5349], [*0.5470*], [*`+0.0121`*], [0.368 → 0.370], [0.513 → 0.523], [0.726 → 0.750],
  [`tahoe_drug_benchmark`], [0.4914], [*0.4964*], [*`+0.0050`*], [0.238 → 0.242], [0.475 → 0.486], [0.839 → 0.839],
  [`replogle_perturbseq`], [0.7055], [*0.7227*], [*`+0.0172`*], [0.740 → 0.739], [0.638 → 0.655], [0.768 → 0.804],
  [`liver_donor_icl`], [0.4658], [*0.4711*], [*`+0.0053`*], [0.431 → 0.426], [0.417 → 0.441], [0.793 → 0.791],
  [`openproblems_full`], [0.5923], [*0.5929*], [`+0.0006`], [0.390 → 0.382], [0.619 → 0.616], [0.758 → 0.769],
  [`replogle_hepg2_full`], [0.6285], [*0.6474*], [*`+0.0189`*], [0.393 → 0.372], [0.657 → 0.687], [0.802 → 0.844],
  [`replogle_rpe1_full`], [0.5460], [*0.5484*], [`+0.0024`], [0.390 → 0.387], [0.568 → 0.563], [0.640 → 0.654],
  [`tahoe_full`], [0.4259], [*0.4364*], [*`+0.0105`*], [0.139 → 0.144], [0.429 → 0.444], [0.732 → 0.745],
  [`perturb_sapiens_cytokine_full`], [0.5446], [0.5380], [`-0.0066`], [0.316 → 0.223], [0.549 → 0.566], [0.869 → 0.905],
  [`perturb_sapiens_drug_full`], [0.5894], [*0.6137*], [*`+0.0243`*], [0.263 → 0.262], [0.523 → 0.596], [0.929 → 0.929],
  [`liver_full`], [0.5798], [*0.5874*], [*`+0.0075`*], [0.417 → 0.384], [0.582 → 0.611], [0.797 → 0.820],
)

*Takeaway:* The combined 18-hyperparameter model outperforms current PerturbPrism on *10 of 12 held-out benchmarks* and on *all four suite aggregates* (`+0.0052` on 3-suite, `+0.0082` on 7-screen, `+0.0065` on 4-suite, `+0.0114` on multi-CT screens), confirming that the accepted simplifications both streamline the method and measurably improve cross-cell-type generalization.

