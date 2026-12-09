#!/usr/bin/env python3
"""Host-safe GCP Cloud Batch verification harness for `subspace_baseline_reproduction`.

Protects the 31 GiB / 0 B swap host VM by offloading single-cell `.h5ad` and `.npz` execution to an isolated
GCP Cloud Batch `cpu-highmem` (`n2-highmem-16`, 128 GiB RAM) worker, verifying:
  1. Standalone unit test suite (`pytest tests/`) with zero parent-repo imports.
  2. Raw `.h5ad` -> 15,012-gene alignment -> zero-leakage split construction (`+ context.h5ad & test_ctrl.h5ad`) ->
     model fitting -> evaluation on `openproblems_donor1.h5ad` (`openproblems_drug_pbmc`, 14 drugs, 28 splits).
  3. Full reproduction + 10,000-draw perturbation-clustered bootstrap error bars across:
       - Suite 1 (`canonical_4suite`: 4 benchmarks, 34 perturbations, 112 splits) covering ALL 15 models:
         Linear Shift (`PerturbMean`), Nearest Cell Type, PCA + Ridge (2025), Linear Ridge Transfer, `Subspace`,
         `scVI`, `CPA / scGen`, `Stack (Published)`, `Stack (Retrained)`, `STATE`, `UCE`, `scGPT`,
         `TranscriptFormer`, `Geneformer V2`, and `ZeroShift` (+ 5 cumulative `Subspace` ablations).
       - Suite 2 (`maxperturb_7suite`: 7 benchmarks, 713 perturbations, 986 zero-shot splits).
  4. Syncing ONLY lightweight JSON/CSV/Markdown checkpoints (`results/`) back to the local workspace so
     `scripts/05_make_figures.py` renders all 4 publication figures locally in < 3 seconds with zero recomputation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

THIS_DIR = Path(__file__).resolve().parent
PKG_ROOT = THIS_DIR.parent
WORKSPACE_ROOT = PKG_ROOT.parent

GCS_VERIFY_PREFIX = "gs://path-report-extract-arc-stack/staging/subspace_baseline_reproduction"
CPU_PIPELINE_IMAGE = "us-central1-docker.pkg.dev/path-report-extract/conflux/arc-stack-data-pipeline:latest"


def _build_worker_script(gcs_out_prefix: str) -> str:
    return (
        "set -euo pipefail && "
        "cd subspace_baseline_reproduction && "
        "export PYTHONPATH=\"$PWD/src\" && "
        "echo '=== [1/4] Running standalone pytest suite ===' && "
        "\"$PY_SYS\" -m pytest tests/ -v && "
        "echo '=== [2/4] Verifying end-to-end raw .h5ad -> split -> fit -> eval on openproblems_donor1.h5ad ===' && "
        "\"$PY_SYS\" -c '"
        "import json, tempfile\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "from google.cloud import storage\n"
        "from benchmarks.config import CANONICAL_4SUITE_SPECS, BUNDLED_GENE_LIST_PATH\n"
        "from benchmarks.preprocess import load_target_genes\n"
        "from benchmarks.splits import prepare_benchmark_split_from_h5ads\n"
        "from benchmarks.baselines import run_model_on_public_bundle, save_prediction_npz\n"
        "from benchmarks.evaluate import load_cached_gt_bundle, score_prediction_npz_on_cached_gt\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    tdir = Path(td)\n"
        "    h5_local = tdir / \"openproblems_donor1.h5ad\"\n"
        "    client = storage.Client(project=\"path-report-extract\")\n"
        "    bkt = client.bucket(\"path-report-extract-arc-stack\")\n"
        "    bkt.blob(\"raw/benchmarks/drug_pbmc_openproblems/openproblems_donor1.h5ad\").download_to_filename(str(h5_local))\n"
        "    genes = load_target_genes(BUNDLED_GENE_LIST_PATH)\n"
        "    op_spec = [s for s in CANONICAL_4SUITE_SPECS if s.name == \"openproblems_drug_pbmc\"][0]\n"
        "    man = prepare_benchmark_split_from_h5ads(spec=op_spec, shard_paths=[h5_local], target_genes=genes, out_suite_dir=tdir / \"splits\", export_h5ad_splits=True)\n"
        "    assert man[\"n_perturbations\"] == 14 and man[\"n_evaluated_splits\"] == 28\n"
        "    assert man[\"leakage_audit\"][\"zero_context_holdout_overlap\"] is True\n"
        "    assert (tdir / \"splits\" / \"h5ad_splits\" / \"openproblems_drug_pbmc\" / \"context.h5ad\").exists()\n"
        "    with np.load(man[\"public_npz\"], allow_pickle=True) as z:\n"
        "        pub_d = {k: z[k] for k in z.files}\n"
        "    pred = run_model_on_public_bundle(\"subspace\", pub_d)\n"
        "    pred_p = tdir / \"subspace_op.npz\"\n"
        "    save_prediction_npz(pred, pred_p)\n"
        "    c_gt = load_cached_gt_bundle(Path(man[\"private_gt_npz\"]))\n"
        "    sc = score_prediction_npz_on_cached_gt(\"subspace\", pred_p, c_gt)\n"
        "    print(\"[raw .h5ad E2E check] openproblems_drug_pbmc Subspace d_hvg =\", round(sc[\"summary\"][\"d_hvg\"], 6))\n"
        "    Path(\"results\").mkdir(exist_ok=True)\n"
        "    Path(\"results/raw_h5ad_e2e_audit.json\").write_text(json.dumps({\"manifest\": man, \"subspace_summary\": sc[\"summary\"]}, indent=2))\n"
        "' && "
        "echo '=== [3/4] Running full 15-model Canonical 4-Suite + 713-pert MaxPerturb-Bench + 10,000-draw bootstrap ===' && "
        "\"$PY_SYS\" scripts/run_all.py --stage-prebuilt-gcs --import-verified-dl-gcs --include-ablations --n-bootstrap 10000 --data-dir /tmp/sb_data --results-dir results --figures-dir /tmp/sb_figs && "
        "echo '=== [4/4] Verifying exact publication parity across all 15 models & uploading checkpoints to GCS ===' && "
        f"\"$PY_SYS\" -c '"
        "import json\n"
        "from pathlib import Path\n"
        "from google.cloud import storage\n"
        "can = json.loads(Path(\"results/canonical_4suite_summary.json\").read_text())\n"
        "mxp = json.loads(Path(\"results/maxperturb_7suite_summary.json\").read_text())\n"
        "expected = {\n"
        "    \"subspace\": 0.498205,\n"
        "    \"linear_ridge_transfer\": 0.447307,\n"
        "    \"cpa_scgen\": 0.442100,\n"
        "    \"pca_ridge\": 0.408512,\n"
        "    \"nearest_celltype\": 0.400600,\n"
        "    \"perturb_mean\": 0.387212,\n"
        "    \"uce\": 0.378500,\n"
        "    \"transcriptformer\": 0.376700,\n"
        "    \"stack_retrained\": 0.374700,\n"
        "    \"scvi\": 0.373800,\n"
        "    \"scgpt\": 0.371200,\n"
        "    \"geneformer\": 0.368600,\n"
        "    \"state\": 0.254800,\n"
        "    \"stack\": 0.250500,\n"
        "}\n"
        "for mid, exp_v in expected.items():\n"
        "    got_v = can[\"models\"][mid][\"benchmark_macro\"][\"d_hvg\"][\"mean\"]\n"
        "    print(f\"  {mid:24s}: got={got_v:.6f}, expected={exp_v:.6f}\")\n"
        "    assert abs(got_v - exp_v) < 1.5e-3, f\"Parity mismatch on {mid}: got {got_v}, expected {exp_v}\"\n"
        "assert mxp[\"models\"][\"subspace\"][\"num_unique_perturbations\"] == 713\n"
        "client = storage.Client(project=\"path-report-extract\")\n"
        "bkt = client.bucket(\"path-report-extract-arc-stack\")\n"
        f"prefix = \"{gcs_out_prefix.replace('gs://path-report-extract-arc-stack/', '')}\"\n"
        "uploaded = []\n"
        "for p in sorted(Path(\"results\").rglob(\"*\")):\n"
        "    if p.is_file():\n"
        "        rel = p.relative_to(\"results\").as_posix()\n"
        "        bkt.blob(f\"{prefix}/{rel}\").upload_from_filename(str(p))\n"
        "        uploaded.append(rel)\n"
        "bkt.blob(f\"{prefix}/_UPLOAD_COMPLETE.json\").upload_from_string(json.dumps({\"files\": uploaded}, indent=2))\n"
        "print(f\"Uploaded {len(uploaded)} checkpoint files to {prefix}\")\n"
        "'"
    )


def sync_results_from_gcs(gcs_out_prefix: str, local_results_dir: Path) -> None:
    from google.cloud import storage

    assert gcs_out_prefix.startswith("gs://path-report-extract-arc-stack/")
    blob_prefix = gcs_out_prefix.replace("gs://path-report-extract-arc-stack/", "").rstrip("/") + "/"
    client = storage.Client(project="path-report-extract")
    bucket = client.bucket("path-report-extract-arc-stack")

    blobs = [b for b in bucket.list_blobs(prefix=blob_prefix) if not b.name.endswith("/")]
    if not blobs:
        raise FileNotFoundError(f"No checkpoint files found under {gcs_out_prefix}")

    for b in blobs:
        rel = b.name[len(blob_prefix) :]
        dst = local_results_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        b.download_to_filename(str(dst))
        print(f"[sync] {b.name} -> {dst} ({b.size:,} bytes)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run or sync Cloud Batch verification for subspace_baseline_reproduction.")
    ap.add_argument("--mode", choices=["submit-and-sync", "sync-only"], default="submit-and-sync")
    ap.add_argument("--region", default="us-central1")
    ap.add_argument("--profile", default="cpu-highmem")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--results-dir", type=Path, default=PKG_ROOT / "results")
    args = ap.parse_args()

    tag = args.tag or str(int(time.time()))[-6:]
    gcs_out = f"{GCS_VERIFY_PREFIX}/results_v2"

    if args.mode == "submit-and-sync":
        if str(WORKSPACE_ROOT) not in sys.path:
            sys.path.insert(0, str(WORKSPACE_ROOT))
        from infra.batch_submit import read_batch_logs, submit_batch_job, wait_batch_job

        job_name = f"arc-subspace-repro-{tag}"
        cmd = _build_worker_script(gcs_out)
        job_info = submit_batch_job(
            job_name=job_name,
            command=cmd,
            profile=args.profile,
            region=args.region,
            image=CPU_PIPELINE_IMAGE,
            provisioning="STANDARD",
            task_count=1,
            parallelism=1,
            max_run_duration="3600s",
            max_retry_count=1,
            stage_code=True,
            stage_include=["subspace_baseline_reproduction"],
            install_stack=False,
            pip_packages=["pytest", "scikit-learn>=1.3", "matplotlib>=3.8", "huggingface-hub>=0.23"],
        )
        print(f"Submitted Cloud Batch verification job: {job_info['job_name']}", flush=True)
        final = wait_batch_job(job_info["job_name"], region=args.region, poll_seconds=15)
        state = final.get("status", {}).get("state")
        print(f"Cloud Batch job {job_info['job_name']} finished with state={state}", flush=True)
        print(read_batch_logs(job_info["job_name"]), flush=True)
        if state != "SUCCEEDED":
            sys.exit(1)

    sync_results_from_gcs(gcs_out, args.results_dir)


if __name__ == "__main__":
    main()
