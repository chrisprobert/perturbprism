// =============================================================================
// Nature Methods Brief Communication & bioRxiv Preprint Draft (PerturbPrism)
// Compile via:
//   uv run --with typst python3 subspace_baseline_reproduction/paper/compile_paper.py
// =============================================================================

#let accent = rgb("#0F4C81")
#let teal-accent = rgb("#0F766E")
#let accent-soft = rgb("#EEF4FA")
#let teal-soft = rgb("#ECFDF5")
#let rose-soft = rgb("#FFF1F2")
#let slate = rgb("#334155")
#let muted = rgb("#64748B")
#let border-gray = rgb("#CBD5E1")
#let row-alt = rgb("#F8FAFC")

#set document(
  title: "PerturbPrism: Perturbation prediction via closed-form shrinkage",
  author: ("Chris Probert",),
)

#set page(
  paper: "us-letter",
  margin: (top: 0.76in, bottom: 0.76in, left: 0.76in, right: 0.76in),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(font: "Inter", size: 7.5pt, fill: muted)
      #grid(
        columns: (1fr, auto),
        [*PerturbPrism* | Perturbation prediction via closed-form shrinkage],
        [],
      )
      #v(-4pt)
      #line(length: 100%, stroke: 0.4pt + border-gray)
    ]
  },
  footer: context [
    #line(length: 100%, stroke: 0.4pt + border-gray)
    #v(2pt)
    #set text(font: "Inter", size: 7.5pt, fill: muted)
    #align(right)[Page #counter(page).display("1 of 1", both: true)]
  ],
)

#set text(
  font: ("Liberation Serif", "New Computer Modern"),
  size: 9.8pt,
  fill: rgb("#111827"),
  lang: "en",
)

#set par(
  justify: true,
  leading: 0.56em,
  spacing: 0.78em,
)

#show math.equation: set text(font: "New Computer Modern Math", size: 9.5pt)

#show heading.where(level: 1): it => {
  v(0.85em)
  block(
    width: 100%,
    below: 0.50em,
    [
      #set text(font: "Inter", size: 11.4pt, weight: "bold", fill: accent)
      #it.body
      #v(2pt)
      #line(length: 100%, stroke: 0.7pt + accent)
    ],
  )
}

#show heading.where(level: 2): it => {
  v(0.55em)
  block(
    below: 0.36em,
    text(font: "Inter", size: 9.6pt, weight: "bold", fill: slate, it.body),
  )
}

#show raw.where(block: false): it => text(
  font: "DejaVu Sans Mono",
  size: 8.1pt,
  fill: rgb("#1E293B"),
  it,
)

#let citep(nums) = super(text(font: "Inter", size: 6.8pt, weight: "semibold", fill: accent, nums))

// =============================================================================
// TITLE & ABSTRACT BLOCK
// =============================================================================

#block(width: 100%)[
  #set par(justify: false, leading: 0.38em)
  #text(font: "Inter", size: 15.8pt, weight: "bold", fill: rgb("#0F172A"))[
    PerturbPrism: Perturbation prediction via closed-form shrinkage
  ]
]

#v(4pt)

#block(width: 100%)[
  #set text(font: "Inter", size: 9.1pt, fill: slate)
  *Chris Probert* #text(size: 8.4pt, fill: muted)[(#link("mailto:csprobert@gmail.com")[csprobert\@gmail.com])]
]

#v(6pt)

#block(
  width: 100%,
  fill: rgb("#F8FAFC"),
  stroke: 0.6pt + border-gray,
  inset: 10pt,
  radius: 4pt,
)[
  #set par(justify: true, leading: 0.52em)
  #set text(font: "Inter", size: 8.9pt, weight: "medium", fill: rgb("#0F172A"))
  // ABSTRACT_PROSE_START
  Virtual cell models aim to predict perturbation responses in unmeasured cell types. Benchmarking twelve published models across chemical, CRISPRi, cytokine, and donor screens using calibrated metrics showed neural models rarely surpass linear baselines. PerturbPrism, a closed-form statistical estimator with no gradient-trained parameters, exceeds all twelve comparator methods and runs on CPU in under one second.
  // ABSTRACT_PROSE_END
]

#v(8pt)

// =============================================================================
// MAIN TEXT (Self-contained 6-paragraph narrative, no headings per Brief Comm.)
// MAIN_TEXT_START
// =============================================================================

Single-cell foundation models pretrained on tens to hundreds of millions of transcriptomes (including Geneformer#citep("1"), scGPT#citep("2"), UCE#citep("3"), TranscriptFormer#citep("4"), tabular in-context transformers such as Stack#citep("5"), and multimodal gene-language models such as CellGemma#citep("6")), alongside conditional deep generative autoencoders (scVI#citep("7"), scGen#citep("8"), and CPA#citep("9")), aim to encode cell state and predict transcriptional perturbation response. Recently, Ahlmann-Eltze, Huber, and Anders#citep("10") showed that bilinear principal-component ridge regression (PCA + Ridge) outperforms foundation models when predicting unseen genetic perturbations _within_ a single cell line. Translational discovery, however, requires *cross-cell-type zero-shot transfer*: observing a drug, cytokine, or CRISPRi knockdown in accessible reference cell types ($c in cal(C)_"ref"$) and predicting single-cell expression in an unmeasured target cell type ($q$) given only unperturbed target controls ($X_(q,0)$). Furthermore, Miller et al.#citep("11") recently showed that conventional Pearson correlations of expression shifts from control across highly variable genes (HVGs) are confounded by shared control-to-treated assay drift ($mu_"all" - mu_0$): using the mean perturbed state $mu_"all"$ achieves $0.435$–$0.552$ raw shift correlation despite zero perturbation specificity, collapsing the dynamic range between constant negative controls and synthetic pseudoreplicate pairs constructed by randomly partitioning ground-truth perturbed cells. Following Miller et al.#citep("11"), we therefore evaluate models on metrics calibrated between negative-control floors ($mu_0$, $mu_"all"$) and pseudoreplicates across three complementary families: differentially expressed gene (DEG)-weighted error and variance explained ($"WMSE"$, $"WMSE Skill"$, and $"DEG-Weighted" R^2$), perturbation-centered correlation ($r(Delta_"pert" "DEGs")$, computed after subtracting $mu_"all"$), and nearest-instance retrieval accuracy ($"NIR"$, ranking the true target state against candidate perturbations; $0.5 =$ chance, $1.0 =$ exact). We summarize overall performance by the *Mean Calibrated Score*, defined as the equal-weight mean of DEG-weighted accuracy ($frac(1, 2)["DEG-Weighted" R^2 + "WMSE Skill"]$), perturbation-centered $r(Delta_"pert" "DEGs")$, and $"NIR"$.

Analyzing cross-cell-type transfer across human protein-coding genes reveals three distinct errors that degrade linear mean shifts (Pooled Mean Shift), single-donor/lineage lookup (Nearest Cell-Type Shift), cross-context principal-component ridge regression (Cross-Context PC Ridge), and PCA + Ridge#citep("10"). First, reference cell-type strata typically contain only dozens to a few hundred perturbed cells, so empirical difference-in-means vectors $Delta_(p,c) in RR^G$ accumulate $cal(O)(G \/ n_(p,c))$ sampling noise across unperturbed background genes. Second, basal gene expression and co-variation differ sharply across cell types: adding a T-cell or K562 shift directly to myeloid cells or hepatocytes predicts downregulation of silent genes, which is typically addressed post-hoc by clamping sums to zero. Third, realizing non-negative log-normalized single-cell matrices via $hat(x)_(i,g) = max(0, x_(i,g) + delta_(p,q,g))$ clips cells near zero whenever $x_(i,g) + delta_(p,q,g) < 0$, systematically biasing repressed gene means upward.

*PerturbPrism* resolves all three failure modes analytically in closed form, requiring no gradient training or learned gene-level weights and using only 18 frozen scalar constants across four components (*Fig. 1a–d*; *Online Methods*):
- *(1) Cell-type similarity weighting:* Valid reference cell types ($n_(p,c) >= 2$) are pooled with weights $w_(p,q,c) prop max(cos(mu_q, mu_c), 0)^2$ over 2,000 HVGs, weighting by unperturbed baseline similarity (target response similarity is unobserved).
- *(2) Denoise background genes:* The pooled shift is factorized with 64-dimensional SVD $V_J$. Subspace coordinates are shrunk by split-half reliability $beta_"sub" = 2 r_+ \/ (1 + r_+)$, while residuals pass through a positive-part empirical-Bayes gate driven by the leave-one-perturbation-out (vs-rest) Welch $t$-statistic, $(t^2 - 1)_+ \/ (t^2 + 2)$ (reducing to vs-control $t$ at $P = 1$). Because $EE[t^2] = 1$ under the null, this zeros \~70% of null background genes while passing perturbation-specific DEGs unshrunk.
- *(3) Smooth basal decreases:* Motivated by conserved fractional repression on sparse log-normalized expression, negative shifts are scaled by $min(1.2, (mu_q + 0.05) \/ (overline(mu)_c + 0.05))$ (leaving positive shifts unattenuated), and expressed CRISPRi targets are set directly to $-0.88 mu_(q,g^star)$.
- *(4) Map to hybrid manifold & realize cells:* Gated shifts map onto a 32-dimensional hybrid basis combining 16 target-control PCs ($V_q$) and 16 leave-one-perturbation-out reference-shift PCs ($V_delta$; falling back to $V_q$ at $P = 1$), and realize single cells additively for induced genes ($hat(x)_(i,g) = x_(i,g) + hat(delta)_(p,q,g)$) and multiplicatively for repressed genes, $hat(x)_(i,g) = x_(i,g)(1 + hat(delta)_(p,q,g) \/ mu_(q,g)) >= 0.08 x_(i,g) >= 0$. This guarantees non-negativity and exact target pseudobulk preservation ($overline(hat(x))_(dot,g) - mu_(q,g) equiv hat(delta)_(p,q,g)$) without clipping.

With all 18 constants tuned once on development splits (`mirror_train_dev` and `mv_select`; *Online Methods*) and frozen, stepwise ablation on 111 held-out pre-test validation tasks (`mv_report`) shows monotonic gains (*Fig. 1e*), increasing $"DEG-Weighted" R^2$ from $0.227$ (Pooled Mean Shift) to $0.272$ (+ reference weights and split-half SVD shrinkage), $0.308$ (+ basal gate, target PCs, and multiplicative scaling), and $0.326$ (+ vs-rest $t$-statistic denoising and zero-bias contrast; Mean Calibrated Score $0.453 -> 0.456 -> 0.490 -> 0.521$). Leave-one-component-out ablation (*Extended Data Table 4*) attributes the largest single gain to non-negative multiplicative realization ($-0.053$ to $-0.072$ if reverted to $max(0, x + hat(delta))$ clipping), followed by empirical-Bayes denoising ($-0.011$ to $-0.025$), contrast restoration ($-0.013$ to $-0.017$), and basal downregulation gating ($-0.004$ to $-0.013$). PerturbPrism outperformed every linear baseline individually across human PBMC drugs#citep("14") ($0.593$ vs. $0.504$–$0.511$), multi-lineage CRISPRi knockdowns#citep("15") ($0.647$ vs. $0.388$–$0.539$), and Tahoe-100M cancer drugs#citep("16") ($0.436$ vs. $0.281$–$0.368$; *Fig. 1f*).

We next compared PerturbPrism on held-out cell-type splits against 12 published foundation, generative, and linear comparators: six single-cell foundation models evaluated as released (CellGemma-E4B#citep("6") [4.5B], UCE#citep("3") [650M], TranscriptFormer#citep("4") [430M], Geneformer V2#citep("1") [316M], Stack#citep("5") [218M], and scGPT#citep("2") [52M]), two deep generative autoencoders trained per benchmark on reference and target-control cells (CPA/scGen#citep("8,9") [15.8M] and scVI#citep("7") [19.4M]), and four linear baselines (Pooled Mean Shift, Nearest Cell-Type Shift, Cross-Context PC Ridge, and PCA + Ridge#citep("10")), anchored between null controls and pseudoreplicates (*Fig. 2a–d*; *Extended Data Table 1*). Across three cross-cell-type perturbation benchmarks—human PBMC drugs#citep("14") (14 drugs), multi-lineage CRISPRi#citep("15") (20 knockdowns), and Tahoe-100M oncology drugs#citep("16") (8 drugs)—PerturbPrism ranked *first across every evaluation family*: Mean Calibrated Score $= 0.542$, $"DEG-Weighted" R^2 = 0.332$, $"WMSE Skill" = 0.281$, $r(Delta_"pert" "DEGs") = 0.537$, and $"NIR" = 0.783$ ($+0.102$ over Pooled Mean Shift, $+0.146$ over default PCA + Ridge; *Extended Data Fig. 1*). Giving PCA + Ridge an equal development-set tuning budget ($K = 256, lambda = 0.1$) raised its score ($0.396 -> 0.466$), yet PerturbPrism retained a $+0.076$ margin (*Extended Data Table 4*). All six published foundation models evaluated as released (CellGemma-E4B [$0.350$], TranscriptFormer [$0.347$], Geneformer V2 [$0.345$], UCE [$0.334$], scGPT [$0.263$], and Stack [$0.225$]) trailed Pooled Mean Shift ($0.440$) and conditional autoencoders (scVI $0.441$, CPA/scGen $0.451$). Adding primary human liver cross-donor transfer#citep("17") (4 unseen donors across 17 cell types, 68 splits; *Fig. 2e*), PerturbPrism again led every comparator ($0.568$ Mean Calibrated Score, $0.448$ $"DEG-Weighted" R^2$, vs. $0.474$ for CPA/scGen and $0.480$ for dev-tuned PCA + Ridge; *Extended Data Table 2*).

To test genome-scale generalization, we evaluated *seven large-scale screens comprising 713 perturbations and 986 cell-type splits*: human PBMC drugs (14 drugs), multi-lineage CRISPRi in HepG2 (250 knockdowns) and non-cancerous RPE1 (180 knockdowns), Tahoe-100M oncology drugs (250 drugs), _ex vivo_ primary human tissue cytokine and drug panels across 14 lineages (Perturb-Sapiens#citep("18")), and primary human liver donors (13 donors; *Fig. 2f*; *Extended Data Fig. 2*; *Extended Data Table 3*). PerturbPrism ranked first on all seven screens, achieving $0.566$ equal-weighted screen mean and $0.546$ across all 713 perturbations ($0.295$ $"DEG-Weighted" R^2$, $0.567$ $r(Delta_"pert" "DEGs")$, $0.760$ $"NIR"$), outperforming dev-tuned PCA + Ridge ($0.489$ screen-weighted; $0.482$ per perturbation), Nearest Cell-Type Shift ($0.467$), Pooled Mean Shift ($0.412$), default PCA + Ridge ($0.366$), and Cross-Context PC Ridge ($0.338$).

Sensitivity and failure-mode analyses clarify the mechanism and limits of closed-form shrinkage (*Extended Data Table 4*). Substituting simple vs-control $t$ ($0.534$ on 3-suite; $0.559$ across 7 screens) or pure split-half residual reliability shrinkage with no $t$-gate ($0.525$; $0.545$) confirms gains are not artifacts of metric alignment. Strictly inductive single-perturbation ($P = 1$) inference ($0.521$; $0.541$), removing the CRISPRi knockdown prior ($0.532$; $0.557$), or building the 64d SVD basis strictly from reference cells without target-time recomputation (`V_ref_64`: $0.533$; $0.554$, retaining $> 99\%$ of CCI) all preserve wide margins over baselines; we retain $V_J$ as default for added robustness on divergent target lineages. Conversely, the perturbations where Pooled Mean Shift outperformed PerturbPrism—concentrated in weak-effect Tahoe drugs, lineage-divergent CRISPRi knockdowns with low cross-lineage shift cosine $< 0.10$ (e.g., `ACTB`, `ZRSR2`), and `Dabrafenib` across 14 primary tissues—define a clear boundary: shrinkage on borrowed reference shifts cannot synthesize cell-type-specific pathways absent from reference contexts. High-dimensional sampling noise, basal mismatch, and boundary geometry nonetheless dominate average cross-context error today, positioning PerturbPrism as a fast, transparent baseline for future virtual cell models to beat on context-divergent biology.

// =============================================================================
// MAIN_TEXT_END
// =============================================================================

#pagebreak()

// =============================================================================
// MAIN DISPLAY ITEMS (2 Main Figures per Nature Methods Brief Communication)
// =============================================================================

#block(
  width: 100%,
  stroke: 0.6pt + border-gray,
  inset: 8pt,
  radius: 4pt,
  breakable: false,
)[
  #image("../figures/paper_fig1_perturbprism_method.png", width: 100%)
  #v(4pt)
  #set par(justify: true, leading: 0.47em)
  #set text(font: "Inter", size: 7.75pt, fill: rgb("#1E293B"))
  *Fig. 1 | Architecture, response formulation, and cross-cell-type benchmark accuracy of PerturbPrism.*
  *Top*, Closed-form pseudobulk transfer equation and non-negative single-cell realization (18 frozen scalar constants, no gradient training, $< 1$ s CPU runtime).
  *a–d*, Analytical response curves of the four closed-form operations: (*a*) weighting valid reference cell types $c$ ($n_(p,c) >= 2$) by squared HVG control cosine similarity to target cell type $q$; (*b*) denoising null background genes via the positive-part $t$-statistic noise gate $(t^2 - 1)_+ \/ (t^2 + 2)$ across residual reliabilities $beta_"res"$, paired with 64-dimensional SVD split-half reliability shrinkage ($beta_"sub"$); (*c*) scaling predicted decreases by target-to-reference basal expression ($gamma^arrow.b$, plus direct $-0.88 mu_(q,g^star)$ CRISPRi target knockdown); and (*d*) mapping shifts to the 32-dimensional hybrid target-control and reference-shift manifold ($V_q^"hyb"$) and realizing repressed single cells multiplicatively ($x_(i,g)(1 + hat(delta) \/ mu_q)$), preserving the exact target mean ($y = x$) without $max(0, x + delta)$ clipping bias.
  *e*, Stepwise component ablation across 111 held-out pre-test validation tasks (`mv_report`, disjoint from the `mirror_train_dev + mv_select` tuning splits and all test benchmarks) on $"DEG-Weighted" R^2$ and Mean Calibrated Score (defined as the equal-weight mean of DEG-weighted $R^2$/skill, perturbation-centered DEG Pearson $r$, and retrieval accuracy, anchored between constant negative controls and 50/50 split-half pseudoreplicates per Miller et al., 2026).
  *f*, Held-out cross-cell-type Mean Calibrated Score ($plus.minus 1$ SEM across perturbations) broken down across primary human immune PBMC drugs (Burkhardt et al., 2023; $P = 14$), multi-lineage CRISPRi knockdowns (Replogle et al., 2022; $P = 250$), and Tahoe-100M cancer cell-line drugs (Zhang et al., 2025; $P = 250$).
]

#pagebreak()

#block(
  width: 100%,
  stroke: 0.6pt + border-gray,
  inset: 8pt,
  radius: 4pt,
  breakable: false,
)[
  #image("../figures/paper_fig2_benchmark_comparison.png", width: 100%)
  #v(4pt)
  #set par(justify: true, leading: 0.47em)
  #set text(font: "Inter", size: 7.75pt, fill: rgb("#1E293B"))
  *Fig. 2 | Zero-shot cross-cell-type perturbation prediction across model families.*
  *a–d*, Synchronized comparison of PerturbPrism against 12 published foundation, deep generative, and linear comparators, anchored between constant negative controls (Unperturbed Target Cells $mu_0$, Mean Perturbed State $mu_"all"$) and 50/50 split-half pseudoreplicates (replicate-noise reference, dashed vertical line; Miller et al., 2026), averaged with equal weight across three held-out cross-cell-type perturbation benchmarks (human PBMC drugs [Burkhardt et al., 2023; $P = 14$], unseen multi-lineage CRISPRi knockdowns [Replogle et al., 2022; $P = 20$], and Tahoe-100M cancer cell-line drugs [Zhang et al., 2025; $P = 8$; note $1 \/ 7$ NIR rank step at $P = 8$, complemented by $P = 250$ in *f*]; $P = 42$ perturbations, $S = 56$ cell-type splits; \*Tahoe-100M is included in CellGemma-E4B training): (*a*) Mean Calibrated Score (equal-weight mean of DEG $R^2$/skill, centered DEG $r$, and retrieval), (*b*) $"DEG-Weighted" R^2$, (*c*) perturbation-centered $r(Delta_"pert" "DEGs")$, and (*d*) Euclidean nearest-instance retrieval ($"NIR"$). Error bars show two-sided 95% perturbation-clustered bootstrap CIs ($B = 10,000$).
  *e*, Per-dataset Mean Calibrated Score ($plus.minus 1$ SEM) across human PBMC drugs, multi-lineage CRISPRi, Tahoe-100M cancer drugs, and primary human liver cross-donor transfer (Andrews et al., 2022; $P = 4$ donors across 17 cell types, $S = 68$ splits; CellGemma-E4B is N/A on unperturbed donor transfer).
  *f*, Scaling across seven screens ($P = 713$ perturbations, $S = 986$ cell-type splits): mean scores across all 713 perturbations ($plus.minus$95% bootstrap CIs).
]

#pagebreak()

// =============================================================================
// REFERENCES (18 numbered references, <= 20 limit for Nature Methods Brief Comm.)
// =============================================================================

= References

#block[
  #set text(size: 8.5pt, fill: rgb("#1E293B"))
  #set par(leading: 0.49em, spacing: 0.48em)
  + Theodoris, C. V. et al. Transfer learning enables predictions in network biology. _Nature_ *618*, 616–624 (2023).
  + Cui, H. et al. scGPT: toward building a foundation model for single-cell multi-omics using generative AI. _Nat. Methods_ *21*, 1470–1480 (2024).
  + Rosen, Y. et al. Universal Cell Embeddings: a foundation model for cell biology. Preprint at _bioRxiv_ https://doi.org/10.1101/2023.11.28.568918 (2024).
  + Pearce, J. D. et al. TranscriptFormer: a generative cross-species cell atlas across 1.5 billion years of evolution. Preprint at _bioRxiv_ https://doi.org/10.1101/2025.04.25.650731 (2025).
  + Dong, M. et al. Stack: tabular in-context foundation modeling of single-cell transcriptomics. Preprint at _bioRxiv_ https://doi.org/10.64898/2026.01.09.698608v1 (2026).
  + Google DeepMind. CellGemma: gene-native multimodal language models for cellular perturbation prediction. HuggingFace `google/cellgemma-e4b` (2026).
  + Lopez, R., Regier, J., Cole, M. B., Jordan, M. I. & Yosef, N. Deep generative modeling for single-cell transcriptomics. _Nat. Methods_ *15*, 1053–1058 (2018).
  + Lotfollahi, M., Wolf, F. A. & Theis, F. J. scGen predicts single-cell perturbation responses. _Nat. Methods_ *16*, 715–721 (2019).
  + Lotfollahi, M. et al. Predicting cellular responses to complex perturbations in high-throughput screens. _Mol. Syst. Biol._ *19*, e11517 (2023).
  + Ahlmann-Eltze, C., Huber, W. & Anders, S. Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines. _Nat. Methods_ *22*, 1657–1661 (2025).
  + Miller, H. E. et al. Deep learning perturbation models can outperform baselines on calibrated metrics. _Nat. Biotechnol._ https://doi.org/10.1038/s41587-026-03307-w (2026).
  + Spearman, C. Correlation calculated from faulty data. _Br. J. Psychol._ *3*, 271–295 (1910).
  + James, W. & Stein, C. Estimation with quadratic loss. In _Proc. Fourth Berkeley Symp. Math. Stat. Probab._ *1*, 361–379 (1961).
  + Burkhardt, D. B. et al. NeurIPS 2023 competition: single-cell perturbation prediction in primary human PBMCs. In _Proc. NeurIPS Competitions Track_ (OpenProblems in Single-Cell Analysis, 2023).
  + Replogle, J. M. et al. Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. _Cell_ *185*, 2559–2575 (2022).
  + Zhang, J. et al. Tahoe-100M: a giga-scale single-cell perturbation atlas for context-dependent gene regulation and drug discovery. Preprint at _bioRxiv_ https://doi.org/10.1101/2025.02.20.639398 (2025).
  + Andrews, T. S. et al. Single-cell, single-nucleus, and spatial RNA sequencing of the human liver identifies cholangiocyte and mesenchymal heterogeneity. _Hepatol. Commun._ *6*, 821–840 (2022).
  + Arc Institute. Perturb-Sapiens: _ex vivo_ cytokine and small-molecule single-cell perturbation atlas across primary human tissues. HuggingFace `arcinstitute/Perturb-Sapiens` (2025).
]

#pagebreak()

// =============================================================================
// ONLINE METHODS (Self-contained exposition of datasets, components, & metrics)
// =============================================================================

= Online Methods

== Cross-cell-type problem formulation and benchmark datasets

Each benchmark partitions biological contexts (cell lines, immune lineages, or primary tissue cell types) into strictly disjoint observed reference cell types $cal(C)_"ref" = {1, dots, C}$ and held-out target cell types $cal(C)_"target" = {1, dots, Q}$ ($cal(C)_"ref" inter cal(C)_"target" = emptyset$). For each perturbation $p in {1, dots, P}$, models receive only:
1. Unperturbed control cells $X_(c,0) in RR_(>= 0)^(n_(c,0) times G)$ and perturbed cells $X_(c,p) in RR_(>= 0)^(n_(p,c) times G)$ in observed reference cell types $c in cal(C)_"ref"$; and
2. Unperturbed control cells $X_(q,0) in RR_(>= 0)^(n_(q,0) times G)$ in held-out target cell types $q in cal(C)_"target"$.

Each method must output a predicted single-cell log-normalized expression matrix $hat(X)_(q,p) in RR_(>= 0)^(n_(q,0) times G)$ across a shared vocabulary of $G = 15,012$ human HGNC protein-coding genes (`stack_15012_genes.txt`). Ground-truth perturbed target cells $X_(q,p)^"true"$ are isolated in separate evaluation files prior to feature selection, basis construction, or model fitting, with automated assertions verifying zero cell-type overlap and 100% control-cell purity in $X_(q,0)$. For datasets distributed as normalized matrices (CRISPRi and Tahoe-100M), exact per-cell integer UMI counts $c_(i,g) in NN_0$ are recovered prior to vocabulary alignment via minimum positive quantum inversion, after which all datasets are library-size normalized to $10,000$ counts per cell and transformed as $X_(i,g) = log(1 + 10,000 dot c_(i,g) \/ max(sum_(g') c_(i,g'), 1))$.

We evaluate three complementary groups of zero-shot cross-context benchmarks:
- *Three cross-cell-type perturbation benchmarks for foundation-model comparison ($P = 42$ perturbations, $S = 56$ splits)*: (i) *Human PBMC Drugs* (Burkhardt et al.#citep("14")\; 14 small-molecule compounds transferred from T cells to myeloid and B cells in primary human peripheral blood mononuclear cells, 28 splits); (ii) *Multi-Lineage CRISPRi* (Replogle et al.#citep("15")\; 20 CRISPRi gene knockdowns transferred from Jurkat, K562, and RPE1 to unseen HepG2 cells, restricted to knockdowns absent from both CellGemma-E4B and Stack pretraining corpora to prevent memorization leakage, 20 splits); and (iii) *Tahoe-100M Cancer Cell-Line Drugs* (Zhang et al.#citep("16")\; 8 oncology drugs transferred from NCI-H2122 lung adenocarcinoma [`CVCL_1531`] to unseen NCI-H596 lung adenosquamous carcinoma [`CVCL_1571`], 8 splits).
- *Primary human liver cross-donor transfer ($P = 4$ donors, $S = 68$ splits)*: Healthy Human Liver Atlas#citep("17"), observing T cells across 4 unseen human donors and predicting donor-specific transcriptional states across 17 hepatic, endothelial, mesenchymal, and immune cell types (evaluated alongside the three perturbation benchmarks above in *Fig. 2e* and *Extended Data Table 2*; $P = 34$, $S = 112$).
- *Seven large-scale perturbation and donor screens ($P = 713$ perturbations, $S = 986$ splits)*: Full-cohort evaluations spanning Human PBMC Drugs ($P = 14$, $S = 28$), Multi-Lineage CRISPRi in HepG2 ($P = 250$, $S = 250$) and non-cancerous RPE1 ($P = 180$ knockdowns transferred from Jurkat and K562, $S = 180$), Tahoe-100M Cancer Cell-Line Drugs ($P = 250$ drugs transferred from NCI-H2122 to NCI-H596, $S = 250$), _ex vivo_ primary human tissue cytokine ($P = 3$, $S = 42$) and small-molecule drug ($P = 3$, $S = 42$) screens transferred from CD4/CD8 T cells to 14 primary lineages in Perturb-Sapiens#citep("18"), and Primary Human Liver Donors ($P = 13$, $S = 194$).

== Components and mathematical specification of PerturbPrism

For reference cell type $c in cal(C)_"ref"$ and perturbation $p$, let $mu_c in RR_(>= 0)^G$ denote the reference control mean, $Delta_(p,c) = mu_(p,c)^"pert" - mu_c$ the empirical shift, $s_(p,c) in RR_(>= 0)^G$ its standard error, and $(Delta_(p,c)^((1)), Delta_(p,c)^((2)))$ two independent 50/50 random cell split-half shift estimates. From pooled centered reference cells and unperturbed target controls (without accessing $X_(q,p)^"true"$), we compute the top-2,000 control-only HVG index set $H$, a 64-dimensional column-orthonormal joint singular-value basis $V_J in RR^(G times 64)$, and, when target cell type $q$ has sufficient control cells for dedicated covariance estimation, a target control basis $V_q in RR^(G times 32)$. Given target control mean $mu_q in RR_(>= 0)^G$, PerturbPrism maps $\{Delta_(p,c)\}$ to single-cell predictions $hat(X)_(q,p)$ via four closed-form components and multiplicative realization, governed by 18 fixed scalar constants (*Table M1*):

*Component 1: Weight similar reference cell types.* Over valid reference strata ($n_(p,c) >= 2$), weights use squared control cosine similarity over HVGs $H$:
$ tilde(w)_(p,q,c) = II(n_(p,c) >= 2) dot max(cos(mu_(q,H), mu_(c,H)), 0)^2, quad w_(p,q,c) = tilde(w)_(p,q,c) / (sum_(c') tilde(w)_(p,q,c')) . $
This yields pooled shift $overline(Delta)_(p,q) = sum_c w_(p,q,c) Delta_(p,c)$, reference baseline $overline(mu)_(p,q) = sum_c w_(p,q,c) mu_c$, split-half shifts $overline(Delta)_(p,q)^((1)), overline(Delta)_(p,q)^((2))$, and variance $v_(p,q) = sum_c w_(p,q,c)^2 s_(p,c)^2$. Ablations across multi-reference screens confirmed that $cos^2$ alone outperforms $sqrt(n_(p,c)) dot cos^2$ and inverse-SE weighting by avoiding over-concentration on the single largest reference stratum once $n_(p,c) >= 2$. Because zero-shot transfer provides only unperturbed target controls $X_(q,0)$, similarity is measured on baseline transcriptomes rather than perturbation responses.

*Component 2: Denoise background genes and shrink noisy shifts.* Decomposing $overline(Delta)_(p,q) = Delta_"sub" + Delta_"res"$ with $Delta_"sub" = (overline(Delta)_(p,q) V_J) V_J^top$ (and analogously for split-halves $h in {1, 2}$), we estimate split-half correlation $r_"sub" = "clip"((u^((1)) dot u^((2))) \/ [0.5(norm(u^((1)))_2^2 + norm(u^((2)))_2^2)], 0, 1)$ where $u^((h)) = overline(Delta)_(p,q)^((h)) V_J$, and full-sample Spearman–Brown#citep("12") reliability $beta_"sub" = 2 r_"sub" \/ (1 + r_"sub") in [0, 1]$ (with $beta_"res"$ defined identically on $Delta_"res"^((1)), Delta_"res"^((2))$). To separate perturbation-specific gene residuals from shared assay drift and sampling noise using only observed reference data, we compute the leave-one-perturbation-out (vs-rest) Welch $t$-statistic across the $P$ reference shifts:
$ t_(p,q,g)^"vr" = frac(overline(Delta)_(p,q,g) - frac(1, P - 1) sum_(j != p) overline(Delta)_(j,q,g), sqrt(v_(p,q,g) + frac(1, (P - 1)^2) sum_(j != p) v_(j,q,g))) $
(reducing to $t_(p,q,g) = overline(Delta)_(p,q,g) \/ sqrt(v_(p,q,g))$ if $P = 1$). Low-rank coordinates are shrunk by $beta_"sub"$, while orthogonal gene residuals pass through a unit-variance positive-part James–Stein#citep("13") gate ($t_"null"^2 = 1$, $tau_0^2 = 2$):
$ Delta_(p,q)^"den" = beta_"sub" Delta_"sub" + ( beta_"res"^2 + (1 - beta_"res"^2) frac(max((t_(p,q)^"vr")^2 - 1, 0), (t_(p,q)^"vr")^2 + 2) ) circle.small Delta_"res" . $
Constructing the 64-dimensional basis strictly from reference cells (`V_ref_64`, avoiding target-time recomputation) retains $> 99\%$ of accuracy ($-0.004$ Mean Calibrated Score; *Extended Data Table 4*), but we retain $V_J$ as default for added robustness on divergent target lineages since Component 4 already computes a target-control SVD. *Extended Data Table 4* also reports ablations substituting vs-control $t_(p,q,g)$ or pure split-half residual shrinkage ($beta_"res" Delta_"res"$).

*Component 3: Smooth basal decreases and direct target knockdown.* Under a conserved fractional-repression model ($Delta_(q,g) \/ mu_(q,g) approx Delta_(c,g) \/ mu_(c,g)$ in the low-expression linear regime of $log(1 + dot)$), transferring a negative shift from reference mean $overline(mu)_(p,q,g)$ to target mean $mu_(q,g)$ scales by $mu_(q,g) \/ overline(mu)_(p,q,g)$. Regularizing small denominators with a pseudocount ($0.05$) and capping amplification at $1.20$ prevents noise blow-up when $mu_(q,g) >> overline(mu)_(p,q,g)$:
$ gamma_(p,q,g)^arrow.b = min(1.20, frac(mu_(q,g) + 0.05, overline(mu)_(p,q,g) + 0.05)), quad Delta_(p,q,g)^"basal" = cases(gamma_(p,q,g)^arrow.b Delta_(p,q,g)^"den" & "if" Delta_(p,q,g)^"den" < 0, Delta_(p,q,g)^"den" & "otherwise.") $
Positive shifts are left unattenuated (a $2 times 2$ factorial ablation confirmed that damping predicted increases adds $<= 0.0006$ CCI while costing 3 extra constants). When perturbation $p$ is a genetic knockdown of vocabulary gene $g^star$ expressed in target controls ($mu_(q,g^star) > 0.04$) with reference knockdown evidence ($t_(p,q,g^star) <= -1.5$ or $|t_(p,q,g^star)| < 0.5$), direct target repression sets that coordinate to $-0.88 mu_(q,g^star)$ (*Extended Data Table 4*).

*Component 4: Map to hybrid manifold space and restore zero-bias contrast.* When $P >= 2$, we form a 32-dimensional column-orthonormal hybrid basis $V_(p,q)^"hyb"$ as the QR union of the top-16 target-control PCs ($V_q$) and top-16 leave-one-perturbation-out right singular vectors of the other $P - 1$ reference shifts ($V_(delta,-p)$, capturing genes that co-respond across perturbations without self-projection; falling back to 32-dimensional $V_q$ when $P = 1$). Gated shifts are blended onto $V_(p,q)^"hyb"$ according to centered HVG control correlation $r_"ctrl" = "clip"("corr"(overline(mu)_(p,q,H), mu_(q,H)), 0, 1)$:
$ tilde(delta)_(p,q) = max( (1 - lambda_q) Delta_(p,q)^"basal" + lambda_q (Delta_(p,q)^"basal" V_(p,q)^"hyb") (V_(p,q)^"hyb")^top, -0.92 mu_q ), quad lambda_q = "clip"(0.35 - 0.20 r_"ctrl"^2, 0, 1) . $
When $P >= 2$ perturbations exhibit high off-diagonal cosine collinearity ($c_"max" = max_(i != j) cos(overline(tilde(delta))_i, overline(tilde(delta))_j) > 0.72$), reliability-gated contrast restoration expands deviations around the cohort mean $overline(tilde(delta))_(dot,q)$ with zero cohort-mean bias:
$ hat(delta)_(p,q) = max( overline(tilde(delta))_(dot,q) + (1 + gamma_u)(tilde(delta)_(p,q) - overline(tilde(delta))_(dot,q)), -0.92 mu_q ), quad gamma_u = 0.50 overline(beta)_"sub" "clip"(frac(c_"max" - 0.72, 0.24), 0, 1) . $
Both $t_(p,q)^"vr"$ and contrast restoration operate transductively across $P >= 2$ perturbations; at $P = 1$, $t_(p,q)^"vr"$ reduces to vs-control $t_(p,q)$ and $gamma_u = 0$ (*Extended Data Table 4*). Weakening preceding shrinkage reduces pre-restoration collinearity and contrast-restoration lift, though weakening Component 2 denoising degrades overall accuracy.

*Closed-form multiplicative cell realization (Proposition: Exact non-negative pseudobulk preservation).* For each unperturbed target control cell $x_i in RR_(>= 0)^G$ with empirical mean $mu_(q,g) = frac(1, n_(q,0)) sum_(i=1)^(n_(q,0)) x_(i,g)$, define $hat(x)_(i,g) = x_(i,g) + hat(delta)_(p,q,g)$ whenever $hat(delta)_(p,q,g) >= 0$, and for repressed genes ($hat(delta)_(p,q,g) < 0$ with $mu_(q,g) > 10^(-5)$) apply proportional scaling:
$ hat(x)_(i,g) = x_(i,g) ( 1 + frac(hat(delta)_(p,q,g), mu_(q,g)) ) . $
Because $hat(delta)_(p,q,g) >= -0.92 mu_(q,g)$ and $x_(i,g) >= 0$, every realized cell satisfies $hat(x)_(i,g) >= 0.08 x_(i,g) >= 0$ identically, and its sample mean satisfies $overline(hat(x))_(dot,g) - mu_(q,g) = (frac(1, n_(q,0)) sum_i x_(i,g)) (1 + hat(delta)_(p,q,g) \/ mu_(q,g)) - mu_(q,g) equiv hat(delta)_(p,q,g)$ with zero post-$max(0, dot)$ clipping bias.

== Parameter accounting, development/test disjointness, and model fitting

PerturbPrism requires no gradient-based optimization or learned gene-level weights. All quantities computed at inference fall into two disjoint categories:

1. *Data-driven closed-form sufficient statistics (computed per split from reference and target-control cells only)*: reference control means $mu_c$, shifts $Delta_(p,c)$, standard errors $s_(p,c)$, and 50/50 split-halves $(Delta_(p,c)^((1)), Delta_(p,c)^((2)))$; target control mean $mu_q$; top-2,000 control-only HVG set $H$; column-orthonormal truncated SVD bases $V_J in RR^(G times 64)$ (from pooled centered reference + target control cells) and $V_q in RR^(G times 32)$ (from centered target control cells); empirical split-half reliabilities $(beta_"sub", beta_"res")$; leave-one-perturbation-out Welch $t$-statistics $t_(p,q)^"vr"$; control correlation $r_"ctrl"$; and cohort collinearity $c_"max"$. None of these statistics access held-out perturbed target cells $X_(q,p)^"true"$.
2. *18 frozen scalar constants (locked once prior to all test evaluations; Table M1)*: Five constants are set by analytical or statistical defaults without tuning (`min_ctx_pert_cells = 2.0` for finite variance estimation; `js_t_null_sq = 1.0` from $EE[t^2] = 1$; `floor_frac_of_mu = 0.92` guaranteeing $hat(x)_(i,g) >= 0.08 x_(i,g) >= 0$; and Welch $t$-statistic knockdown gates `kd_t_neg_max = -1.5`, `kd_t_abs_unmeasured = 0.5`). The remaining 13 scalar constants (SVD ranks, cosine power, noise-gate scale, downregulation cap/pseudocount, CRISPRi knockdown factor, manifold blend coefficients, and contrast-restoration ramp) were selected once via coordinate ablation on `mirror_train_dev` (24 bundles, 1,010 perturbation clusters) and `mv_select` (14 bundles, 113 clusters), verified on disjoint `mv_report` (111 clusters, *Fig. 1e*), and frozen identically across all test splits.
3. *Exact development/test disjointness audit*: The development corpus draws primarily from four independent single-cell atlases absent from all test benchmarks—Parse 10M PBMC (`Donor1, 6, 9, 10, 11`), Jiang 2024 multiline cytokine, SciPlex3 (`A549`, `MCF7`), and KOLF2.1J hiPSC CRISPRi—plus disjoint cell lines and plates from two test-atlas platforms: multi-lineage CRISPRi (`Jurkat` and `K562` targets in dev vs. unseen `HepG2` and `RPE1` targets in test) and Tahoe-100M (plates `01, 02, 03, 07, 09` across six cell lines `CVCL_1094/1547/1693/0069/0399/0459` in dev vs. plates `c36/c39`, `CVCL_1531 -> CVCL_1571` in test). Target cell types have 0% overlap on 10 of 12 test benchmarks (with only the generic label `B cell` shared between Parse 10M PBMC dev and independent _ex vivo_ Perturb-Sapiens tissue screens). Perturbation identifiers have 0% overlap on 8-gene CRISPRi (0/8), `liver_donor_icl` (0/4), and `liver_full` (0/13), $< 1\%$ overlap on HepG2 CRISPRi (1/250) and RPE1 CRISPRi (1/180), 2/14 on `openproblems_drug_pbmc` (independent assay), and partial compound/gene-name overlap across distinct cell lines/plates on unseen CRISPRi (13/20) and `tahoe_full` (68/250). Because all 16 tuned constants are global scalars (no gene- or perturbation-specific parameters) and PerturbPrism achieves equally large margins on 100% dataset-, target-, and perturbation-disjoint screens (e.g., Human Liver Donors and Human PBMC Drugs), test performance does not depend on shared assay or perturbation identity.

#v(4pt)
#block(
  width: 100%,
  breakable: false,
)[
  #set text(font: "Inter", size: 7.3pt)
  *Table M1 | Complete accounting and fitting provenance of the 18 fixed scalar constants of PerturbPrism.*
  #v(3pt)
  #table(
    columns: (1.28fr, 1.72fr, 0.80fr, 1.15fr, 1.95fr),
    align: (left, left, left, left, left),
    inset: (x: 4.8pt, y: 3.6pt),
    stroke: 0.4pt + border-gray,
    fill: (_, y) => if y == 0 { accent-soft } else if calc.odd(y) { white } else { row-alt },
    [*Component*], [*Constants*], [*Values*], [*Fitting / Origin*], [*Role in closed-form estimator*],
    [1. Weight similar cells (2)], [`min_ctx_pert_cells`, `ctx_sim_power`], [2.0, 2.0], [Analytical (2.0); Dev ablation (2.0)], [Minimum reference cells ($n >= 2$) & HVG control $cos^2$ exponent],
    [2. Denoise & shrink (3)], [`r_joint`, `js_t_null_sq`, `js_tau0_sq`], [64, 1.0, 2.0], [Analytical ($t_"null"^2=1$); Dev ablation (64, 2.0)], [Joint SVD rank $V_J$, exact null $EE[t^2]=1$ threshold, & JS scale],
    [3a. Basal decreases (2)], [`downreg_cap`, `downreg_pseudo`], [1.20, 0.05], [Dev ablation (frozen)], [Rational downregulation cap & pseudocount (positive shifts unattenuated)],
    [3b. CRISPRi target KD (4)], [`kd_mu_q_min`, `kd_t_neg_max`, `kd_t_abs_unmeasured`, `kd_factor`], [0.04, −1.5, 0.5, 0.88], [Analytical ($t$ gates); Dev ablation (0.04, 0.88)], [Target expression gate, reference $t$ thresholds, & 88% physical knockdown],
    [4a. Hybrid manifold (3)], [`r_query`, `lam_q_a`, `lam_q_b`], [32, 0.35, 0.20], [Dev ablation (frozen)], [Hybrid 16d $V_q$ + 16d LOPO $V_delta$ rank & blend $lambda_q = 0.35 - 0.20 r_"ctrl"^2$],
    [4b. Zero-bias contrast (3)], [`decol_c0`, `decol_span`, `decol_gamma_u`], [0.72, 0.24, 0.50], [Dev ablation (frozen)], [Collinearity threshold, ramp span, & reliability-gated contrast gain],
    [Realization (1)], [`floor_frac_of_mu`], [0.92], [Analytical bound], [Max fractional repression guaranteeing $hat(x)_(i,g) >= 0.08 x_(i,g) >= 0$],
  )
]

== Comparator implementations and empirical control bounds

All 12 comparators and empirical benchmark bounds were evaluated on identical `(reference, target_control)` splits:
- *50/50 split-half pseudoreplicates (replicate-noise reference) and constant negative controls (Miller et al., 2026)#citep("11")*: Replicate-noise references are constructed by randomly partitioning ground-truth perturbed cells $X_(q,p)^"true"$ 50/50 into two disjoint cell halves and scoring one half as a prediction of the complementary half. Because splitting halves per-group cell counts ($n \/ 2$) without shrinkage, a variance-optimal estimator pooling across reference cell types can surpass the 50/50 split-half on squared-error metrics in finite-cell or weak-effect regimes; we therefore treat it as an empirical replicate-noise reference rather than a hard upper bound. Negative-control floors comprise Unperturbed Target Cells ($hat(X)_(q,p) = X_(q,0)$, mean $mu_(q,0)$) and Mean Perturbed State (predicting the leave-one-perturbation-out mean perturbed expression $mu_(q,"all")$, which captures shared control-to-treated assay drift while carrying zero perturbation-specific signal).
- *Linear baselines (default and dev-tuned)*: Pooled Mean Shift ($max(0, X_(q,0) + bold(1) overline(Delta)_(p,"pool")^top)$, unweighted shift pooled across observed reference cell types); Nearest Cell-Type Shift (shift from the single reference cell type maximizing HVG control cosine similarity to target $q$); PCA + Ridge (Ahlmann-Eltze et al., 2025)#citep("10") (verbatim translation of `solve_y_axb`, evaluated both at published defaults $K = 10, lambda = 0.1$ and with equal dev-set tuning on `mirror_train_dev + mv_select` over $K in {5, 10, 20, 32, 64, 128, 256}$ and $lambda in [10^(-2), 10^2]$, selecting $K = 256, lambda = 0.1$; *Extended Data Table 4*); and Cross-Context PC Ridge (leave-one-cell-type-out `RidgeCV` in a 64-dimensional—and dev-tuned 128-dimensional—SVD gene basis).
- *Deep generative autoencoders*: scVI (Lopez et al., 2018)#citep("7") (`scvi.model.SCVI`, 19.4M parameters, Negative Binomial likelihood trained per dataset on raw UMI counts of reference and target-control cells and mapped to `log1p_10k` expression via exact numerical Negative Binomial expectation quadrature) and CPA / scGen (Lotfollahi et al., 2019, 2023)#citep("8,9") (15.8M-parameter 3-layer LayerNorm–SiLU conditional autoencoder with gradient-reversal adversarial cell-type/perturbation discriminators).
- *Published single-cell foundation models (evaluated as released)*: Official pretrained weights and inference pipelines for CellGemma-E4B#citep("6") (`google/cellgemma-e4b`, 4.5B, `Mean-Perturbation` mode with 16-draw residual tokens and official `ExpressionDecoder`), UCE#citep("3") (`minwoosun/uce-650m`, 650M), TranscriptFormer#citep("4") (`tf-sapiens`, 430M), Geneformer V2#citep("1") (`Geneformer-V2-316M`, 316M), Stack#citep("5") (`arcinstitute/Stack-Large-Aligned`, 218M), and scGPT#citep("2") (`perturblab/scgpt-human`, 52M, with reference-only `Ridge + FiLM-MLP` shift heads where drug/donor tokens are absent). These evaluate models as released; end-to-end multi-context fine-tuning remains a promising direction for future neural models.

== Perturbation metrics calibrated against split-half pseudoreplicates and constant controls

Following Miller et al.#citep("11"), ground-truth leave-one-perturbation-out (vs-rest) differential expression is computed within each target cell type $q$ across the $P$ perturbed cell populations via two-sided Welch's $t$-test (`t-test_overestim_var`) with Benjamini–Hochberg false discovery rate, yielding normalized squared $t$-statistic weights $w_g$ ($sum_g w_g = 1$) and the top-100 perturbation-specific DEG set $D_"100"^"vr"$. Letting $y_(p,q) = overline(X)_(q,p)^"true"$, $hat(y)_(p,q) = overline(hat(X))_(q,p)$, $mu_(q,0) = overline(X)_(q,0)^"true"$, and $mu_(q,"all") = frac(1, P) sum_(p'=1)^P y_(p',q)$, we evaluate three complementary metric families anchored between constant negative controls ($mu_(q,0)$, $mu_(q,"all")$) and synthetic 50/50 split-half pseudoreplicate pairs:
1. *DEG-weighted error and variance explained*: $"WMSE" = sum_g w_g (hat(y)_(p,q,g) - y_(p,q,g))^2$, $"WMSE Skill" = 1 - "WMSE" \/ "WMSE"(mu_(q,"all"))$, and $w_g$-weighted coefficient of determination $"DEG-Weighted" R^2$ between predicted shift $hat(y)_(p,q) - mu_(q,0)$ and true shift $y_(p,q) - mu_(q,0)$.
2. *Perturbation-centered DEG correlation*: Pearson correlation $r(Delta_"pert" "DEGs") = "corr"(hat(y)_(p,q,D) - mu_(q,"all",D), y_(p,q,D) - mu_(q,"all",D))$ over $D = D_"100"^"vr"$.
3. *Perturbation retrieval specificity*: Euclidean Normalized Inverse Rank $"NIR" = frac(1, P - 1) sum_(p' != p) II(norm(hat(y)_(p,q) - y_(p,q))_2 < norm(hat(y)_(p,q) - y_(p',q))_2)$ (chance $= 0.50$, exact match $= 1.00$).
4. *Mean Calibrated Score and multi-dataset aggregation*: Within each `(perturbation, target cell type)` split, overall accuracy is summarized by the equal-weight average across the three metric families:
$ "Mean Calibrated Score" = frac(1, 3) [ frac(1, 2) ("DEG-Weighted" R^2 + "WMSE Skill") + r(Delta_"pert" "DEGs") + "NIR" ], $
reported alongside conventional control-referenced Pearson correlations across 2,000 HVGs ($Delta"HVG"$) and top-50 vs.-control DEGs ($Delta"DEG50"$). Within a dataset, split scores are averaged per perturbation and then across the $P$ perturbations. Across multiple datasets, we report both the *equal-weighted mean across datasets* (giving primary human donor/PBMC cohorts and large cell-line screens equal weight) and, on the seven-screen scaling benchmark, the *mean across all 713 individual perturbations*.

Uncertainty is quantified via 10,000-draw perturbation-clustered non-parametric bootstrap resampling (resampling perturbations with replacement within each dataset to preserve cross-cell-type covariance), reporting two-sided `[2.5%, 97.5%]` percentile confidence intervals and paired two-sided Wilcoxon signed-rank $P$-values.

== Code and data availability

Open-source code for PerturbPrism (`perturbprism`), benchmark split builders, evaluation scripts, and figure/manuscript reproduction scripts are publicly available at #link("https://github.com/chrisprobert/perturbprism")[https://github.com/chrisprobert/perturbprism]. All benchmark datasets are publicly available on HuggingFace (Human PBMC Drugs `arcinstitute/Stack-DrugPBMC-Example`, Multi-Lineage CRISPRi `arcinstitute/State-Replogle-Filtered`, Tahoe-100M `arcinstitute/State-Tahoe-Filtered`, Perturb-Sapiens `arcinstitute/Perturb-Sapiens`) and CZ CELLxGENE (Healthy Human Liver Atlas `500364df-df28-4e3c-85a7-6f702ed1a0d9.h5ad`).

#pagebreak()

// =============================================================================
// EXTENDED DATA (2 Extended Data Figures + 3 Extended Data Tables)
// =============================================================================

= Extended Data

#block(
  width: 100%,
  stroke: 0.6pt + border-gray,
  inset: 8pt,
  radius: 4pt,
  breakable: false,
)[
  #image("../figures/paper_ed_fig1_calibration_and_paired.png", width: 100%)
  #v(4pt)
  #set par(justify: true, leading: 0.47em)
  #set text(font: "Inter", size: 7.75pt, fill: rgb("#1E293B"))
  *Extended Data Fig. 1 | Split-half control calibration diagnostic, pretraining-overlap audit, and paired bootstrap gains.*
  *a*, Comparison of raw control-referenced Pearson correlation across 2,000 HVGs versus $"DEG-Weighted" R^2$ anchored against synthetic 50/50 split-half pseudoreplicate pairs (dashed line; Miller et al., 2026), averaged across the human PBMC drug, unseen CRISPRi, and Tahoe-100M cancer drug benchmarks ($P = 42$, $S = 56$). Predicting the constant Mean Perturbed State ($mu_"all"$, zero perturbation specificity) achieves $0.435$ raw shift correlation due to shared control-to-treated assay drift, whereas $"DEG-Weighted" R^2$ ($0.018$) cleanly separates genuine perturbation modeling (PerturbPrism, $0.333$).
  *b*, Pretraining-overlap audit on multi-lineage CRISPRi comparing 8 knockdowns included in CellGemma-E4B training (light bars) against 20 knockdowns excluded from training (solid bars). PerturbPrism leads on both sets ($0.706$ and $0.535$ Mean Calibrated Score).
  *c*, Paired perturbation-clustered bootstrap differences (PerturbPrism − Baseline, $plus.minus$95% CI, $B = 10,000$), perturbation superiority counts, and two-sided paired Wilcoxon signed-rank $P$-values across the three drug/CRISPRi benchmarks ($N = 42$), with primary human liver donors added ($N = 34$), and across all seven large-scale screens ($N = 713$).
]

#v(8pt)

#block(
  width: 100%,
  stroke: 0.6pt + border-gray,
  inset: 8pt,
  radius: 4pt,
  breakable: false,
)[
  #image("../figures/paper_ed_fig2_pareto_and_screens.png", width: 100%)
  #v(4pt)
  #set par(justify: true, leading: 0.47em)
  #set text(font: "Inter", size: 7.75pt, fill: rgb("#1E293B"))
  *Extended Data Fig. 2 | Parameter-scale Pareto frontier and per-screen generalization across seven screens.*
  *a*, Model parameter scale ($log_10(1 + "parameters")$, from 0 learned weights to 4.5B parameters) versus Mean Calibrated Score ($plus.minus$95% bootstrap CI) across PerturbPrism and all 12 external comparators on the human PBMC drug, unseen CRISPRi, and Tahoe-100M cancer drug benchmarks. Closed-form PerturbPrism (0 learned weights, 18 fixed constants) defines the Pareto frontier across nearly ten orders of magnitude in model scale.
  *b*, Per-screen Mean Calibrated Score ($plus.minus 1$ SEM) across the five large-cohort chemical, CRISPRi, and primary human donor screens ($P >= 13$ perturbations per screen; $P = 707$ perturbations, $S = 902$ splits). The two $P = 3$ _ex vivo_ Perturb-Sapiens screens are omitted here due to small sample size and are reported in full in *Extended Data Table 3* (PerturbPrism ranks \#1 on all 7 screens).
]

#pagebreak()

#block(
  width: 100%,
  breakable: false,
)[
  #set text(font: "Inter", size: 6.7pt)
  #set par(justify: false)
  *Extended Data Table 1 | Zero-shot cross-cell-type results across human PBMC drugs, unseen CRISPRi, and Tahoe-100M cancer drugs ($P = 42$ perturbations, $S = 56$ splits, $B = 10,000$ bootstrap draws).*
  #v(3pt)
  #table(
    columns: (1.84fr, 0.78fr, 0.50fr, 1.34fr, 1.34fr, 0.56fr, 1.34fr, 0.52fr, 0.78fr),
    align: (left, left, right, center, center, center, center, center, center),
    inset: (x: 3.1pt, y: 3.5pt),
    stroke: 0.4pt + border-gray,
    fill: (_, y) => if y == 0 { accent-soft } else if y == 1 { rgb("#F0FDFA") } else if y == 2 { teal-soft } else if y >= 15 { rose-soft } else if calc.odd(y) { white } else { row-alt },
    [*Method (Citation)*], [*Category*], [*Params*], [*Mean Cal. Score\ [95% CI]*], [*DEG-Weighted R²\ [95% CI]*], [*WMSE\ Skill*], [*$r(Delta_"pert" "DEGs")$\ [95% CI]*], [*NIR\ ($L_2$)*], [*$Delta"HVG"$ /\ $Delta"DEG50"$*],
    [_50/50 Split-Half Pseudoreplicate (Miller, 2026)_], [_Rep.-Noise Ref._], [_—_], [_0.544 [0.482, 0.606]_], [_0.251 [0.154, 0.349]_], [_0.250_], [_0.544 [0.471, 0.611]_], [_0.837_], [_—_],
    [*PerturbPrism (Ours, \#1)*], [*Closed-Form*], [*18†*], [*0.542*], [*0.332*], [*0.281*], [*0.537*], [*0.783*], [*0.376 / 0.617*],
    [Nearest Cell-Type Shift], [Linear], [0], [0.451 [0.385, 0.515]], [0.210 [0.121, 0.297]], [0.142], [0.466 [0.385, 0.541]], [0.712], [0.311 / 0.557],
    [CPA / scGen (Lotfollahi et al., 2019, 2023)], [Deep Gen.], [15.8M], [0.451 [0.384, 0.518]], [0.157 [0.056, 0.259]], [0.112], [0.459 [0.378, 0.536]], [0.758], [0.338 / 0.599],
    [scVI (Lopez et al., 2018)], [Deep Gen.], [19.4M], [0.441 [0.380, 0.501]], [0.161 [0.066, 0.255]], [0.109], [0.438 [0.362, 0.511]], [0.751], [0.284 / 0.582],
    [Pooled Mean Shift (unadapted)], [Linear], [0], [0.440 [0.378, 0.501]], [0.203 [0.111, 0.292]], [0.137], [0.459 [0.379, 0.530]], [0.691], [0.302 / 0.563],
    [Cross-Context PC Ridge], [Linear], [0.97M], [0.411 [0.345, 0.475]], [0.225 [0.172, 0.279]], [0.154], [0.406 [0.317, 0.492]], [0.638], [0.352 / 0.583],
    [PCA + Ridge (Ahlmann-Eltze et al., 2025)], [Linear], [0.03M], [0.396 [0.339, 0.451]], [0.165 [0.107, 0.227]], [0.099], [0.390 [0.307, 0.467]], [0.665], [0.297 / 0.510],
    [CellGemma-E4B\* (Google DeepMind, 2026)], [Published FM], [4.5B], [0.350 [0.281, 0.418]], [0.106 [0.025, 0.186]], [0.035], [0.335 [0.247, 0.420]], [0.645], [0.240 / 0.468],
    [TranscriptFormer (Pearce et al., 2025)], [Published FM], [430M], [0.347 [0.278, 0.416]], [0.170 [0.125, 0.218]], [0.093], [0.317 [0.218, 0.414]], [0.593], [0.273 / 0.519],
    [Geneformer V2 (Theodoris et al., 2023)], [Published FM], [316M], [0.345 [0.279, 0.412]], [0.156 [0.115, 0.200]], [0.082], [0.317 [0.220, 0.412]], [0.599], [0.267 / 0.548],
    [UCE (Rosen et al., 2024)], [Published FM], [650M], [0.334 [0.263, 0.405]], [0.164 [0.118, 0.213]], [0.088], [0.294 [0.188, 0.398]], [0.581], [0.293 / 0.519],
    [scGPT (Cui et al., 2024)], [Published FM], [52M], [0.263 [0.186, 0.338]], [0.078 [0.053, 0.105]], [−0.001], [0.195 [0.079, 0.310]], [0.555], [0.271 / 0.508],
    [Stack (Dong et al., 2026)], [Published FM], [218M], [0.225 [0.150, 0.300]], [−0.015 [−0.073, 0.039]], [−0.112], [0.164 [0.066, 0.266]], [0.574], [0.181 / 0.258],
    [_Mean Perturbed State (neg. ctrl, $mu_"all"$)_], [_Neg. Ctrl_], [_0_], [_—_], [_0.018 [−0.065, 0.091]_], [_0.000_], [_—_], [_0.500_], [_0.435 / 0.603_],
    [_Unperturbed Target Cells (neg. ctrl, $mu_0$)_], [_Neg. Ctrl_], [_0_], [_0.124 [0.041, 0.208]_], [_−0.046 [−0.065, −0.031]_], [_−0.134_], [_−0.039 [−0.166, 0.090]_], [_0.500_], [_0.000 / 0.000_],
  )
  #v(2pt)
  #text(size: 6.7pt, fill: muted)[
    Entries report equal-weighted means across Human PBMC Drugs (Burkhardt et al., 2023; $P = 14$, $S = 28$), unseen Multi-Lineage CRISPRi (Replogle et al., 2022; $P = 20$, $S = 20$), and Tahoe-100M Cancer Cell-Line Drugs (Zhang et al., 2025; $P = 8$, $S = 8$). Mean Calibrated Score equals $frac(1, 3)[frac(1, 2)("DEG-Weighted" R^2 + "WMSE Skill") + r(Delta_"pert" "DEGs") + "NIR"]$. †PerturbPrism uses 18 frozen scalar constants (5 analytical, 13 tuned once on development splits) and no gradient training (pre-simplification 21-constant variant: $0.537$ [$0.472$, $0.599$], $R^2 = 0.333$ [$0.251$, $0.414$], $r = 0.531$ [$0.450$, $0.605$]). \*Tahoe-100M is included in CellGemma-E4B training. _Replicate-noise reference_: 50/50 splitting halves per-group cell counts ($n \/ 2$) without shrinkage, inflating squared-error variance on modest-effect cohorts (Tahoe split-half $R^2 = -0.011$; unseen CRISPRi $R^2 = 0.236$), allowing shrinkage estimators to surpass it on $"DEG-Weighted" R^2$ ($0.332$ vs. $0.251$) and $"WMSE Skill"$ ($0.281$ vs. $0.250$).
  ]
]

#pagebreak()

#block(
  width: 100%,
  breakable: false,
)[
  #set text(font: "Inter", size: 6.7pt)
  #set par(justify: false)
  *Extended Data Table 2 | Zero-shot results across chemical, CRISPRi, and primary human liver cross-donor benchmarks ($P = 34$ perturbations/donors, $S = 112$ splits).*
  #v(3pt)
  #table(
    columns: (1.84fr, 0.78fr, 0.50fr, 1.34fr, 1.34fr, 0.56fr, 1.34fr, 0.52fr, 0.78fr),
    align: (left, left, right, center, center, center, center, center, center),
    inset: (x: 3.1pt, y: 3.5pt),
    stroke: 0.4pt + border-gray,
    fill: (_, y) => if y == 0 { accent-soft } else if y == 1 { rgb("#F0FDFA") } else if y == 2 { teal-soft } else if y >= 14 { rose-soft } else if calc.odd(y) { white } else { row-alt },
    [*Method (Citation)*], [*Category*], [*Params*], [*Mean Cal. Score\ [95% CI]*], [*DEG-Weighted R²\ [95% CI]*], [*WMSE\ Skill*], [*$r(Delta_"pert" "DEGs")$\ [95% CI]*], [*NIR\ ($L_2$)*], [*$Delta"HVG"$ /\ $Delta"DEG50"$*],
    [_50/50 Split-Half Pseudoreplicate (Miller, 2026)_], [_Rep.-Noise Ref._], [_—_], [_0.730 [0.694, 0.765]_], [_0.551 [0.495, 0.607]_], [_0.532_], [_0.735 [0.693, 0.775]_], [_0.911_], [_—_],
    [*PerturbPrism (Ours, \#1)*], [*Closed-Form*], [*18†*], [*0.568*], [*0.448*], [*0.274*], [*0.546*], [*0.798*], [*0.486 / 0.711*],
    [CPA / scGen (Lotfollahi et al., 2019, 2023)], [Deep Gen.], [15.8M], [0.474 [0.419, 0.530]], [0.264 [0.186, 0.341]], [0.075], [0.473 [0.396, 0.549]], [0.778], [0.443 / 0.716],
    [scVI (Lopez et al., 2018)], [Deep Gen.], [19.4M], [0.473 [0.415, 0.529]], [0.290 [0.213, 0.363]], [0.076], [0.463 [0.391, 0.531]], [0.774], [0.385 / 0.699],
    [Nearest Cell-Type Shift], [Linear], [0], [0.466 [0.410, 0.522]], [0.321 [0.262, 0.378]], [0.116], [0.449 [0.363, 0.533]], [0.731], [0.401 / 0.648],
    [Pooled Mean Shift (unadapted)], [Linear], [0], [0.452 [0.393, 0.511]], [0.299 [0.221, 0.374]], [0.092], [0.429 [0.357, 0.499]], [0.731], [0.387 / 0.614],
    [PCA + Ridge (Ahlmann-Eltze et al., 2025)], [Linear], [0.03M], [0.444 [0.384, 0.504]], [0.280 [0.220, 0.343]], [0.069], [0.437 [0.352, 0.519]], [0.719], [0.408 / 0.663],
    [Cross-Context PC Ridge], [Linear], [0.97M], [0.419 [0.356, 0.483]], [0.311 [0.264, 0.357]], [0.097], [0.391 [0.297, 0.482]], [0.662], [0.449 / 0.693],
    [TranscriptFormer (Pearce et al., 2025)], [Published FM], [430M], [0.364 [0.302, 0.429]], [0.248 [0.208, 0.289]], [0.026], [0.320 [0.219, 0.419]], [0.635], [0.377 / 0.642],
    [Geneformer V2 (Theodoris et al., 2023)], [Published FM], [316M], [0.361 [0.300, 0.426]], [0.238 [0.202, 0.275]], [0.018], [0.316 [0.213, 0.418]], [0.640], [0.369 / 0.656],
    [UCE (Rosen et al., 2024)], [Published FM], [650M], [0.354 [0.289, 0.420]], [0.248 [0.206, 0.291]], [0.026], [0.303 [0.198, 0.406]], [0.623], [0.379 / 0.625],
    [scGPT (Cui et al., 2024)], [Published FM], [52M], [0.247 [0.177, 0.320]], [0.125 [0.102, 0.151]], [−0.137], [0.170 [0.052, 0.287]], [0.578], [0.371 / 0.631],
    [Stack (Dong et al., 2026)], [Published FM], [218M], [0.211 [0.139, 0.286]], [−0.016 [−0.080, 0.047]], [−0.334], [0.182 [0.098, 0.271]], [0.625], [0.251 / 0.371],
    [_Mean Perturbed State (neg. ctrl, $mu_"all"$)_], [_Neg. Ctrl_], [_0_], [_—_], [_0.129 [0.062, 0.189]_], [_0.000_], [_—_], [_0.500_], [_0.552 / 0.690_],
    [_Unperturbed Target Cells (neg. ctrl, $mu_0$)_], [_Neg. Ctrl_], [_0_], [_0.076 [−0.006, 0.161]_], [_−0.070 [−0.098, −0.047]_], [_−0.415_], [_−0.030 [−0.165, 0.109]_], [_0.500_], [_0.000 / 0.000_],
  )
  #v(2pt)
  #text(size: 6.7pt, fill: muted)[
    Equal-weighted mean across Human PBMC Drugs (14 drugs, 28 splits), Multi-Lineage CRISPRi (8 knockdowns, 8 splits), Tahoe-100M Cancer Drugs (8 drugs, 8 splits), and Primary Human Liver Donors (Andrews et al., 2022; 4 unseen donors transferred from T cells to 17 target cell types, 68 splits). CellGemma-E4B is N/A on unperturbed donor transfer. †PerturbPrism uses 18 frozen scalar constants and no gradient training (pre-simplification 21-constant variant: $0.561$ [$0.504$, $0.618$]). _Replicate-noise reference_: the 50/50 split-half rises to $0.730$ here because the 8 CRISPRi knockdowns ($0.941$) and liver donors ($0.854$) combine high cell counts with large effect sizes.
  ]
]

#pagebreak()

#block(
  width: 100%,
  breakable: false,
)[
  #set text(font: "Inter", size: 6.75pt)
  #set par(justify: false)
  *Extended Data Table 3 | Per-screen Mean Calibrated Score (DEG-Weighted R² / $r(Delta_"pert" "DEGs")$ / NIR) across seven screens ($P = 713$ perturbations, $S = 986$ cell-type splits).*
  #v(3pt)
  #table(
    columns: (1.36fr, 1.24fr, 0.31fr, 0.33fr, 1.10fr, 1.12fr, 1.10fr, 1.10fr, 1.16fr),
    align: (left, left, right, right, center, center, center, center, center),
    inset: (x: 3.1pt, y: 3.5pt),
    stroke: 0.4pt + border-gray,
    fill: (_, y) => if y == 0 { accent-soft } else if y >= 8 { teal-soft } else if calc.odd(y) { white } else { row-alt },
    [*Screen (Citation)*], [*Reference $->$ Target*], [*$P$*], [*$S$*], [*Cross-Context\ PC Ridge*], [*PCA + Ridge\ (Ahlmann-Eltze, 2025)*], [*Pooled\ Mean Shift*], [*Nearest\ Cell-Type*], [*PerturbPrism\ (Ours)*],
    [Human PBMC Drugs (Burkhardt, 2023)], [T cell $->$ Myeloid, B], [14], [28], [0.504 (0.31/0.54/0.66)], [0.510 (0.31/0.53/0.68)], [0.511 (0.31/0.53/0.68)], [0.511 (0.31/0.53/0.68)], [*0.593* (0.38/0.62/0.77)],
    [HepG2 CRISPRi (Replogle, 2022)], [Jurkat, K562, RPE1 $->$ HepG2], [250], [250], [0.388 (0.04/0.48/0.63)], [0.401 (0.06/0.47/0.61)], [0.473 (0.16/0.53/0.71)], [0.539 (0.19/0.58/0.82)], [*0.647* (0.37/0.69/0.84)],
    [RPE1 CRISPRi (Replogle, 2022)], [Jurkat, K562 $->$ RPE1], [180], [180], [0.321 (0.02/0.33/0.54)], [0.289 (−0.05/0.32/0.53)], [0.367 (0.04/0.44/0.62)], [0.493 (0.26/0.52/0.65)], [*0.548* (0.39/0.56/0.65)],
    [Tahoe-100M Drugs (Zhang, 2025)], [NCI-H2122 $->$ NCI-H596], [250], [250], [0.281 (0.06/0.23/0.58)], [0.368 (0.10/0.36/0.67)], [0.368 (0.03/0.37/0.73)], [0.368 (0.03/0.37/0.73)], [*0.436* (0.14/0.44/0.74)],
    [Ex Vivo Cytokines (Perturb-Sapiens)], [CD4/CD8 T $->$ 14 cell types], [3], [42], [0.374 (0.21/0.40/0.67)], [0.465 (0.21/0.49/0.82)], [0.468 (0.20/0.49/0.83)], [0.447 (0.15/0.48/0.85)], [*0.538* (0.22/0.57/0.90)],
    [Ex Vivo Drugs (Perturb-Sapiens)], [CD4/CD8 T $->$ 14 cell types], [3], [42], [0.408 (0.65/0.25/0.77)], [0.456 (0.66/0.32/0.80)], [0.457 (0.66/0.32/0.80)], [0.468 (0.63/0.33/0.82)], [*0.614* (0.26/0.60/0.93)],
    [Human Liver Donors (Andrews, 2022)], [T cell $->$ 17 cell types], [13], [194], [0.484 (0.33/0.47/0.72)], [0.533 (0.36/0.55/0.76)], [0.551 (0.37/0.57/0.78)], [0.551 (0.37/0.57/0.78)], [*0.587* (0.38/0.61/0.82)],
    [*Mean across All 713 Perturbations\ [95% CI]*], [*Equal weight per perturbation*], [*713*], [*986*], [0.338\ [0.320, 0.356]], [0.366\ [0.351, 0.381]], [0.412\ [0.392, 0.431]], [0.467\ [0.449, 0.484]], [*0.546*],
    [*Equal-Weighted Mean across 7 Screens\ [95% CI]*], [*Equal weight per screen*], [*713*], [*986*], [0.394\ [0.322, 0.470]], [0.432\ [0.366, 0.498]], [0.456\ [0.392, 0.522]], [0.482\ [0.420, 0.546]], [*0.566*],
  )
  #v(2pt)
  #text(size: 6.7pt, fill: muted)[
    Per-screen cells report Mean Calibrated Score followed by ($"DEG-Weighted" R^2$ / $r(Delta_"pert" "DEGs")$ / $"NIR"$); bold highlights the top model on every screen (PerturbPrism leads all 7 of 7 screens). The 50/50 Split-Half Pseudoreplicate replicate-noise reference (Miller et al., 2026) achieves $0.619$ [$0.597$, $0.642$] across all 713 perturbations and $0.726$ [$0.702$, $0.754$] equal-weighted across the 7 screens ($0.261$ on weak-effect 250-drug Tahoe-100M, surpassed by PerturbPrism at $0.436$).
  ]
]

#pagebreak()

#block(
  width: 100%,
  breakable: false,
)[
  #set text(font: "Inter", size: 6.75pt)
  #set par(justify: false)
  *Extended Data Table 4 | Leave-one-component-out attribution, sensitivity checks (metric alignment, inductive $P = 1$ mode, CRISPRi prior), and development-tuned linear baselines.*
  #v(3pt)
  #table(
    columns: (2.35fr, 1.05fr, 1.45fr, 1.45fr, 1.45fr),
    align: (left, center, center, center, center),
    inset: (x: 3.6pt, y: 3.5pt),
    stroke: 0.4pt + border-gray,
    fill: (_, y) => if y == 0 { accent-soft } else if y == 1 { teal-soft } else if y >= 13 { rgb("#FEF3C7") } else if calc.odd(y) { white } else { row-alt },
    [*Variant / Comparator*], [*Pre-Test Val.\ (`mv_report`, 111)*], [*3-Suite Perturbation\ ($P = 42$, $S = 56$)*], [*4-Suite + Liver\ ($P = 34$, $S = 112$)*], [*7-Screen Scaling\ ($P = 713$, Bench / Pert)*],
    [*PerturbPrism (18 constants: $cos^2$, $gamma^arrow.b$, hybrid $V_q + V_delta$)*], [—], [*0.542* (0.33/0.54/0.78)], [*0.568* (0.45/0.55/0.80)], [*0.566 / 0.546*],
    [Pre-simplification PerturbPrism (21 constants)], [0.522 (0.33/0.50/0.78)], [0.537 (0.33/0.53/0.77)], [0.562 (0.45/0.53/0.79)], [0.558 / 0.535],
    [Ref-only 64d basis `V_ref_64` (no target-time SVD)], [—], [0.533 (0.33/0.52/0.77)], [0.557 (0.45/0.53/0.79)], [0.554 / 0.533],
    [Alt. gate: vs-control $t$ (no vs-rest)], [0.519 (0.32/0.49/0.78)], [0.534 (0.33/0.53/0.77)], [0.562 (0.45/0.54/0.79)], [0.559 / 0.535],
    [Alt. gate: pure reliability $beta_"res"$ (no $t$-gate)], [0.499 (0.30/0.47/0.76)], [0.525 (0.32/0.51/0.77)], [0.558 (0.44/0.53/0.79)], [0.545 / 0.511],
    [No cohort contrast restoration ($gamma_u = 0$)], [0.496 (0.31/0.47/0.73)], [0.524 (0.32/0.52/0.76)], [0.548 (0.44/0.52/0.78)], [0.541 / 0.514],
    [Strictly inductive $P = 1$ (vs-ctrl $t$, $gamma_u = 0$)], [0.493 (0.31/0.47/0.74)], [0.521 (0.32/0.51/0.76)], [0.548 (0.44/0.52/0.78)], [0.541 / 0.514],
    [No CRISPRi direct knockdown prior], [0.521 (0.32/0.50/0.78)], [0.532 (0.32/0.53/0.77)], [0.558 (0.44/0.53/0.79)], [0.557 / 0.533],
    [LOCO: no Component 2 (denoising)], [0.506 (0.30/0.48/0.77)], [0.512 (0.29/0.51/0.76)], [0.545 (0.42/0.52/0.78)], [0.547 / 0.523],
    [LOCO: no Component 3 (basal smoothing)], [0.518 (0.32/0.49/0.78)], [0.533 (0.32/0.53/0.78)], [0.555 (0.44/0.53/0.79)], [0.545 / 0.535],
    [LOCO: no Component 4a (manifold projection)], [0.524 (0.30/0.51/0.80)], [0.535 (0.32/0.53/0.78)], [0.566 (0.44/0.54/0.80)], [0.568 / 0.536],
    [LOCO: no multiplicative realization ($max(0, dot)$)], [0.466 (0.26/0.44/0.74)], [0.484 (0.30/0.48/0.70)], [0.505 (0.40/0.48/0.74)], [0.487 / 0.494],
    [PCA + Ridge (default $K = 10, lambda = 0.1$)], [0.399], [0.396 (0.17/0.39/0.67)], [0.445 (0.28/0.44/0.72)], [0.431 / 0.366],
    [PCA + Ridge (dev-tuned $K = 256, lambda = 0.1$)], [0.449], [0.466 (0.25/0.47/0.70)], [0.480 (0.34/0.47/0.73)], [0.489 / 0.482],
    [Cross-Context PC Ridge (dev-tuned $r = 128$)], [0.371], [0.408 (0.22/0.40/0.64)], [0.418 (0.31/0.39/0.66)], [0.395 / 0.340],
  )
  #v(2pt)
  #text(size: 6.7pt, fill: muted)[
    Cells report Mean Calibrated Score followed by ($"DEG-Weighted" R^2$ / $r(Delta_"pert" "DEGs")$ / $"NIR"$); 7-Screen Scaling reports equal-weighted screen mean / 713-perturbation mean. All development-tuned linear baselines were tuned on the exact same `mirror_train_dev + mv_select` splits as PerturbPrism's constants. Component ablations are relative to the 21-constant baseline; removing multiplicative realization ($max(0, x + hat(delta))$ truncation) causes the largest drop ($-0.053$ to $-0.072$). Dropping the CRISPRi knockdown prior reduces unseen CRISPRi $0.535 -> 0.521$, HepG2 $0.629 -> 0.627$, and RPE1 $0.546 -> 0.542$.
  ]
]
