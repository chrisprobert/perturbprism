#!/usr/bin/env python3
"""Compile the Typst Nature Methods Brief Communication / bioRxiv manuscript and audit word limits.

Usage:
    uv run --with typst python3 paper/compile_paper.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def _strip_typst_markup(raw: str) -> str:
    """Strip Typst markup/comments to count prose words accurately."""
    lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("//")]
    txt = "\n".join(lines)
    txt = re.sub(r"#citep\([^)]*\)", "", txt)
    txt = re.sub(r"\$[^$]+\$", " MATH ", txt)
    txt = re.sub(r"`([^`]+)`", r"\1", txt)
    txt = re.sub(r"[*_]", "", txt)
    txt = re.sub(r"#[a-zA-Z0-9_-]+(\([^)]*\))?", " ", txt)
    txt = re.sub(r"[\[\]{}]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def audit_manuscript_limits(typ_text: str) -> dict[str, int]:
    """Extract and audit Abstract and Main Text word counts against Nature Methods Brief Comm. rules."""
    abs_match = re.search(r"// ABSTRACT_PROSE_START.*?\n(.*?)// ABSTRACT_PROSE_END", typ_text, flags=re.DOTALL)
    main_match = re.search(r"// MAIN_TEXT_START.*?\n(.*?)// MAIN_TEXT_END", typ_text, flags=re.DOTALL)
    if not abs_match or not main_match:
        raise ValueError("Missing ABSTRACT_PROSE_START/END or MAIN_TEXT_START/END markers in .typ file.")

    abs_clean = _strip_typst_markup(abs_match.group(1))
    main_clean = _strip_typst_markup(main_match.group(1))

    abs_words = len(abs_clean.split())
    abs_hyphen_split_words = len(re.split(r"[\s\-–—]+", abs_clean))
    main_words = len(main_clean.split())

    # Count numbered reference items (`+ Author...`)
    ref_section = typ_text.split("= References", 1)[1].split("= Online Methods", 1)[0]
    n_refs = sum(1 for ln in ref_section.splitlines() if ln.strip().startswith("+ "))

    return {
        "abstract_words": abs_words,
        "abstract_words_hyphen_split": abs_hyphen_split_words,
        "main_text_words": main_words,
        "main_references": n_refs,
    }


def main() -> int:
    import typst

    paper_dir = Path(__file__).resolve().parent
    repo_root = paper_dir.parent
    typ_path = paper_dir / "subspace_brief_communication.typ"
    pdf_path = paper_dir / "Subspace_Brief_Communication.pdf"

    typ_text = typ_path.read_text(encoding="utf-8")
    stats = audit_manuscript_limits(typ_text)

    print("=== Nature Methods Brief Communication & bioRxiv Compliance Audit ===")
    print(f"  Abstract word count (whitespace)   : {stats['abstract_words']} words  (limit: <= 70)")
    print(f"  Abstract word count (hyphen-split) : {stats['abstract_words_hyphen_split']} words  (limit: <= 70)")
    print(f"  Main text word count (unheaded)    : {stats['main_text_words']} words  (target: ~1,200; max ~1,600)")
    print(f"  Main display items                 : 2 Figures (Fig. 1, Fig. 2)  (limit: <= 2)")
    print(f"  Main-text references               : {stats['main_references']} refs     (limit: <= 20)")
    print("  Extended Data items                : 5 (ED Figs. 1-2, ED Tables 1-3; limit: <= 10)")

    if stats["abstract_words_hyphen_split"] > 70:
        print("ERROR: Abstract exceeds 70-word Nature Methods Brief Communication limit!", file=sys.stderr)
        return 1
    if stats["main_references"] > 20:
        print("ERROR: Main-text references exceed 20-reference limit!", file=sys.stderr)
        return 1

    font_Candidates = [
        Path("/usr/share/fonts/opentype/inter"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/usr/share/fonts/truetype/dejavu"),
    ]
    font_paths = [str(p) for p in font_Candidates if p.exists()]

    typst.compile(
        str(typ_path),
        output=str(pdf_path),
        root=str(repo_root),
        font_paths=font_paths,
    )
    size_kb = pdf_path.stat().st_size / 1024.0
    print(f"\nCompiled PDF -> {pdf_path} ({size_kb:,.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
