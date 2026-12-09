"""Gene alignment to the 15,012 HGNC vocabulary, count recovery, and log1p(10k) normalization."""

from __future__ import annotations

from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import sparse


class _DummyNumpyDtype:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args

    def __setstate__(self, state: Any) -> None:
        self.state = state


class _PortableGenelistUnpickler(pickle.Unpickler):
    """Safely unpickle NumPy 1.x or 2.x string arrays across Python/NumPy versions."""

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("numpy") and name == "scalar":

            def _scalar(dtype_obj: Any, raw_bytes: Any) -> str:
                if isinstance(raw_bytes, (bytes, bytearray)):
                    try:
                        decoded = raw_bytes.decode("utf-32-le").rstrip("\x00")
                        if decoded:
                            return decoded
                    except UnicodeDecodeError:
                        pass
                    return raw_bytes.decode("utf-8", errors="ignore").rstrip("\x00")
                return str(raw_bytes)

            return _scalar
        if module.startswith("numpy") and name == "dtype":
            return _DummyNumpyDtype
        return super().find_class(module, name)


def load_target_genes(vocab_path: str | Path) -> List[str]:
    """Load canonical 15,012 Stack HGNC gene list from plain-text `.txt` or `.pkl` as `list[str]`."""
    p = Path(vocab_path)
    if p.suffix.lower() in (".txt", ".tsv", ".list"):
        genes = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not genes:
            raise ValueError(f"Empty gene vocabulary in {p}")
        return genes
    with p.open("rb") as fh:
        try:
            raw = pickle.load(fh)
        except Exception:  # noqa: BLE001
            fh.seek(0)
            raw = _PortableGenelistUnpickler(fh).load()
    genes = [str(g) for g in raw]
    if not genes:
        raise ValueError(f"Empty gene vocabulary in {p}")
    return genes


def is_raw_counts_matrix(matrix: Any, max_check_rows: int = 512) -> bool:
    """Detect whether an expression matrix holds raw UMI counts vs. already log1p-normalized values."""
    n_rows = int(matrix.shape[0])
    if n_rows == 0:
        return True
    sub_mat = matrix[: min(n_rows, max_check_rows)]
    sub = np.asarray(sub_mat.toarray(), dtype=np.float32) if sparse.issparse(sub_mat) else np.asarray(sub_mat, dtype=np.float32)
    if sub.size == 0:
        return True
    max_val = float(np.nanmax(sub))
    non_zero = sub[sub > 0]
    if non_zero.size == 0:
        return True
    frac_integer = float(np.mean(np.abs(non_zero - np.round(non_zero)) < 1e-3))
    return frac_integer > 0.98 and max_val > 5.0


def recover_raw_umi_counts_if_needed(
    csr_mat: sparse.csr_matrix,
    recovery_mode: Optional[str] = None,
) -> sparse.csr_matrix:
    """Recover integer UMI counts from library-normalized `.h5ad` sources when `raw.X` is absent.

    - `log1p_min_quantum`: `expm1(x)` divided by per-cell minimum positive quantum (used for `State-Replogle-Filtered`).
    - `linear_min_quantum`: `x` divided by per-cell minimum positive quantum (used for `State-Tahoe-Filtered`).
    If `csr_mat` already contains raw integer UMI counts, returns it unchanged.
    """
    csr = csr_mat.tocsr().astype(np.float32, copy=True)
    if recovery_mode is None or is_raw_counts_matrix(csr):
        return csr

    indptr = csr.indptr
    data = csr.data.astype(np.float64)
    if recovery_mode == "log1p_min_quantum":
        lin = np.expm1(np.clip(data, 0.0, 25.0))
    elif recovery_mode == "linear_min_quantum":
        lin = np.clip(data, 0.0, None)
    else:
        raise ValueError(f"Unsupported raw_count_recovery mode: {recovery_mode}")

    n_rows = csr.shape[0]
    for r in range(n_rows):
        s, e = int(indptr[r]), int(indptr[r + 1])
        if e > s:
            row_vals = lin[s:e]
            pos = row_vals[row_vals > 1e-9]
            if pos.size > 0:
                q = float(np.min(pos))
                lin[s:e] = np.rint(row_vals / q)
    csr.data = lin.astype(np.float32)
    csr.eliminate_zeros()
    return csr


def detect_best_gene_col(
    adata_obj: Any,
    target_genes: Sequence[str],
    explicit_col: Optional[str] = None,
) -> Optional[str]:
    """Detect `.var` column with maximum overlap against the 15,012 HGNC `target_genes`."""
    var_df = adata_obj.raw.var if getattr(adata_obj, "raw", None) is not None else adata_obj.var
    if explicit_col and explicit_col in var_df.columns:
        return explicit_col
    target_upper = {str(g).upper() for g in target_genes}
    idx_names = [str(x).upper() for x in var_df.index.tolist()]
    best_col: Optional[str] = None
    best_ov = len(target_upper.intersection(idx_names))
    if best_ov == len(target_upper) and len(idx_names) == len(target_genes):
        return None
    for cand in ("feature_name", "gene_symbols", "gene_name", "gene_name_index", "symbol", "gene"):
        if cand in var_df.columns:
            vals = [str(x).upper() for x in var_df[cand].tolist()]
            ov = len(target_upper.intersection(vals))
            if ov > best_ov:
                best_ov = ov
                best_col = cand
    return best_col


def align_adata_to_target_genes_csr(
    adata_obj: Any,
    target_genes: Sequence[str],
    gene_name_col: Optional[str] = None,
    raw_count_recovery: Optional[str] = None,
) -> sparse.csr_matrix:
    """Project `adata_obj` onto exact `target_genes` `(N_cells, 15012)` order in sparse CSR format."""
    has_raw = getattr(adata_obj, "raw", None) is not None
    src_x = adata_obj.raw.X if has_raw else adata_obj.X
    var_df = adata_obj.raw.var if has_raw else adata_obj.var

    if gene_name_col and gene_name_col in var_df.columns:
        src_names_upper = [str(x).upper() for x in var_df[gene_name_col].tolist()]
    else:
        src_names_upper = [str(x).upper() for x in var_df.index.tolist()]

    src_csr = src_x.tocsr().astype(np.float32) if sparse.issparse(src_x) else sparse.csr_matrix(src_x, dtype=np.float32)
    src_csr = recover_raw_umi_counts_if_needed(src_csr, raw_count_recovery)

    tgt_upper = [str(g).upper() for g in target_genes]
    if len(src_names_upper) == len(tgt_upper) and src_names_upper == tgt_upper:
        return src_csr

    # Map source genes -> target genes (first match preserved when aligned from already-curated vocab;
    # note: if duplicate gene symbols exist in raw AnnData, `_align_genes_to_target_list` picks first occurrence)
    src_map: Dict[str, int] = {}
    for idx, g_up in enumerate(src_names_upper):
        if g_up not in src_map:
            src_map[g_up] = idx

    rows: List[int] = []
    cols: List[int] = []
    for t_idx, tg in enumerate(tgt_upper):
        s_idx = src_map.get(tg)
        if s_idx is not None:
            rows.append(s_idx)
            cols.append(t_idx)
    if not rows:
        raise ValueError("Zero target genes matched dataset vocabulary during alignment!")

    proj = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(int(src_csr.shape[1]), len(tgt_upper)),
        dtype=np.float32,
    )
    return (src_csr @ proj).tocsr().astype(np.float32)


def normalize_log1p_10k(
    matrix: Any,
    target_sum: float = 1e4,
    force_counts: Optional[bool] = None,
) -> np.ndarray:
    """Normalize expression matrix to `log1p(10,000 * X / lib_size)` as dense `float32`."""
    arr = np.asarray(matrix.toarray(), dtype=np.float32) if sparse.issparse(matrix) else np.asarray(matrix, dtype=np.float32)
    treat_as_counts = is_raw_counts_matrix(arr) if force_counts is None else force_counts
    if not treat_as_counts:
        return arr
    arr = np.clip(arr, a_min=0.0, a_max=None)
    lib_size = np.sum(arr, axis=1, keepdims=True)
    safe_lib = np.where(lib_size > 0.0, lib_size, 1.0)
    scaled = (arr / safe_lib) * float(target_sum)
    return np.log1p(scaled, dtype=np.float32)
