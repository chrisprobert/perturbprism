# Submission & Typesetting Notes (`bioRxiv`, *Nature Methods*, & *Nature Communications*)

## 1. Compiling Figures and the Typst Manuscript

From the root of `subspace_baseline_reproduction/`:

```bash
# Re-render the 4 self-contained PerturbPrism publication figures from results/calibrated_paper_summary.json (< 3 s)
uv run --with matplotlib --with numpy python3 paper/make_paper_figures.py

# Audit word/reference limits and compile Subspace_Brief_Communication.pdf (< 1 s)
uv run --with typst python3 paper/compile_paper.py
```

This audits all *Nature Methods* Brief Communication word/reference limits and compiles [`subspace_brief_communication.typ`](subspace_brief_communication.typ) to [`Subspace_Brief_Communication.pdf`](Subspace_Brief_Communication.pdf) in `< 1` second.

---

## 2. Journal Policy on Typst Typesetting

- **bioRxiv**: Accepts compiled PDFs directly (`Subspace_Brief_Communication.pdf` is ready for single-file upload, with Main Text, Figures 1–2, References, Online Methods, and Extended Data integrated).
- ***Nature Methods* (Brief Communication) & *Nature Communications* (Article) — Initial Submission & Peer Review**:
  - Both *Nature Methods* and *Nature Communications* follow Springer Nature's **format-free initial submission policy**: initial submissions and peer-review revisions only require a **single compiled PDF** containing the text, embedded figures with legends, Online Methods, and Extended Data. **A Typst-compiled PDF is 100% accepted for initial submission and peer review.**
- **Post-Acceptance Production Stage**:
  - If/when the manuscript is *accepted in principle* for final copyediting/typesetting, Springer Nature's production pipeline requires editable **LaTeX (`.tex`)** or **Microsoft Word (`.docx`)** source files alongside the vector `.pdf` figures already generated in `../figures/paper_*.pdf`.
  - Because Pandoc (`>= 3.2`) natively parses Typst (`pandoc -f typst -t latex` or `-t docx`), [`subspace_brief_communication.typ`](subspace_brief_communication.typ) converts cleanly to `.tex` or `.docx` at final production time.

---

## 3. Structural Compliance Checklist (*Nature Methods* Brief Communication)

| Element | *Nature Methods* Brief Communication Guideline | Current Draft |
| :--- | :--- | :--- |
| **Title** | Concise, declarative, unpunctuated | 12 words (`PerturbPrism outperforms foundation models in zero-shot single-cell perturbation prediction via closed-form shrinkage`) |
| **Abstract** | Single paragraph, unreferenced, **$\le 70$ words** | **63 words** (69 even if hyphenated compounds are split) |
| **Main Text** | Flowing narrative, **no section subheadings**, ~1,100–1,600 words | **~1,280 words**, 6 self-contained paragraphs, zero subheadings |
| **Main Display Items** | Maximum **2** figures/tables | **2 Figures** (`Fig. 1`: PerturbPrism 4 components, ablation, & PBMC/CRISPRi/Tahoe accuracy; `Fig. 2`: 12 published/linear comparators with citations, split-half/constant controls, & 7-screen scaling) |
| **Main References** | $\le 20$ references | **18 references** (including Miller et al., *Nat. Biotechnol.* 2026 & Ahlmann-Eltze et al., *Nat. Methods* 2025) |
| **Online Methods** | Unlimited length; full reproducibility & statistical specification | Self-contained dataset descriptions, 4-component equations + multiplicative realization, Table M1 (21 constants), 12 comparators with citations, split-half replicate & constant control calibration (Miller et al., 2026), 10,000-draw bootstrap, Data & Code Availability |
| **Extended Data** | Up to **10** Extended Data figures/tables | **5 items** (`Extended Data Figs. 1–2`, `Extended Data Tables 1–3`) |
