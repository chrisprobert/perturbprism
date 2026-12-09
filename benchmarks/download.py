"""Resumable dataset downloader from public HuggingFace & CZ CELLxGENE URLs (plus optional GCS mirror)."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .config import (
    DEFAULT_DATA_DIR,
    PUBLIC_DATASETS,
    SUITE_CANONICAL,
    SUITE_MAXPERTURB,
    SUITE_SPECS,
)

LOGGER = logging.getLogger("benchmarks.download")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def required_dataset_keys_for_suites(suites: Sequence[str]) -> List[str]:
    keys = ["vocab"]
    for s in suites:
        for spec in SUITE_SPECS[s]:
            if spec.dataset_key not in keys:
                keys.append(spec.dataset_key)
    return keys


def _download_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "subspace-bench/1.0"})
    with urllib.request.urlopen(req) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.replace(dest)


def _download_gcs(gcs_uri: str, dest: Path) -> None:
    from google.cloud import storage  # type: ignore[import-untyped]

    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"Invalid GCS URI: {gcs_uri}")
    bucket_name, blob_name = gcs_uri[5:].split("/", 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    client = storage.Client()
    client.bucket(bucket_name).blob(blob_name).download_to_filename(str(tmp))
    tmp.replace(dest)


def download_datasets(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    suites: Sequence[str] = (SUITE_CANONICAL, SUITE_MAXPERTURB),
    dataset_keys: Optional[Sequence[str]] = None,
    use_gcs_mirror: bool = False,
    force: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Download required raw single-cell benchmark datasets with SHA-256 checkpointing.

    By default, fetches from public HuggingFace (`huggingface_hub`) and CZ CELLxGENE HTTPS URLs.
    Pass `use_gcs_mirror=True` on GCP cloud workers to stage pre-aligned shards from GCS.
    """
    keys = list(dataset_keys) if dataset_keys is not None else required_dataset_keys_for_suites(suites)
    raw_root = data_dir / ("gcs_mirror" if use_gcs_mirror else "raw")
    raw_root.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_root / "download_manifest.json"

    existing_manifest: Dict[str, Any] = {}
    if manifest_path.exists() and not force:
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            existing_manifest = {}

    recorded: Dict[str, Any] = dict(existing_manifest.get("datasets", {}))
    plan_summary: List[Dict[str, Any]] = []

    for key in keys:
        if key not in PUBLIC_DATASETS:
            raise KeyError(f"Unknown dataset key '{key}'. Available: {sorted(PUBLIC_DATASETS)}")
        src = PUBLIC_DATASETS[key]
        ds_dir = raw_root / key

        if use_gcs_mirror:
            targets = [(uri, ds_dir / Path(uri).name) for uri in src.gcs_processed_uris]
        elif src.source_type == "url":
            targets = [(src.repo_or_url, ds_dir / src.filenames[0])]
        elif src.source_type == "huggingface":
            targets = [(f"hf://{src.repo_or_url}/{fn}", ds_dir / fn) for fn in src.filenames]
        else:
            raise ValueError(f"Unsupported source_type '{src.source_type}' for {key}")

        plan_summary.append(
            {
                "dataset_key": key,
                "title": src.title,
                "source_type": "gcs_mirror" if use_gcs_mirror else src.source_type,
                "repo_or_url": src.repo_or_url,
                "files": [{"source": u, "local_path": str(lp)} for u, lp in targets],
            }
        )
        if dry_run:
            continue

        file_records: List[Dict[str, Any]] = []
        for uri, local_path in targets:
            if local_path.exists() and local_path.stat().st_size > 0 and not force:
                LOGGER.info("[checkpoint] Skipping already-downloaded %s (%d bytes)", local_path, local_path.stat().st_size)
            else:
                LOGGER.info("Downloading %s -> %s ...", uri, local_path)
                if use_gcs_mirror:
                    _download_gcs(uri, local_path)
                elif src.source_type == "url":
                    _download_url(uri, local_path)
                else:
                    from huggingface_hub import hf_hub_download

                    rel_fn = uri.split(f"hf://{src.repo_or_url}/", 1)[1]
                    local_path.parent.mkdir(parents=True, exist_ok=True)
                    hf_hub_download(
                        repo_id=src.repo_or_url,
                        filename=rel_fn,
                        repo_type="dataset" if "Stack-Large" not in src.repo_or_url else "model",
                        local_dir=str(ds_dir),
                    )
            file_records.append(
                {
                    "source": uri,
                    "local_path": str(local_path),
                    "size_bytes": local_path.stat().st_size,
                    "sha256": sha256_file(local_path),
                }
            )

        recorded[key] = {
            "title": src.title,
            "citation": src.citation,
            "files": file_records,
        }
        manifest_payload = {"mode": "gcs_mirror" if use_gcs_mirror else "public", "datasets": recorded}
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    return {"dry_run": dry_run, "manifest_path": str(manifest_path), "plan": plan_summary, "datasets": recorded}
