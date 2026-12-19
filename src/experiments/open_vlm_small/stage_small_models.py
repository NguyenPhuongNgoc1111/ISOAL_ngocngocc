"""Download the three pinned small checkpoints on Genkai; never submit jobs."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import json
import os
from pathlib import Path
import sys
import threading

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
sys.path.insert(0, str(SOURCE / "experiments/open_vlm"))
import stage_open_models as downloader


def verify_snapshot_links(key):
    """Resolve nested Phi vision/speech adapter links relative to their parent."""
    record = json.loads((downloader.CONTROL / f"{key}_weights_ready.json").read_text())
    snapshot = Path(record["snapshot"])
    for shard in record["shards"]:
        blob = snapshot.parents[1] / "blobs" / shard["sha256"]
        link = snapshot / shard["filename"]
        if not blob.is_file() or blob.stat().st_size != shard["size"]:
            raise RuntimeError(f"Verified weight blob is unavailable: {key}/{shard['filename']}")
        if link.is_symlink() and link.resolve() != blob.resolve():
            link.unlink()
        if not link.exists():
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(os.path.relpath(blob, link.parent))
        if not link.is_file() or link.stat().st_size != shard["size"]:
            raise RuntimeError(f"Snapshot weight link is invalid: {link}")


def main():
    downloader.REGISTRY = json.loads((HERE / "small_models.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", *downloader.REGISTRY], default="all")
    args = parser.parse_args()
    downloader.CONTROL = SOURCE / "result/open_vlm/control/small_models_cub200_seed17"
    downloader.HF_HOME = SOURCE / "result/VLM_label/hf_cache"
    downloader.CONTROL.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(downloader.HF_HOME)
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    # snapshot_download's nested tqdm thread maps mutate a shared lock. Serialize
    # metadata staging while keeping the independent weight transfers parallel.
    original_snapshot_download = downloader.snapshot_download
    metadata_lock = threading.Lock()

    def guarded_snapshot_download(*values, **options):
        with metadata_lock:
            return original_snapshot_download(*values, **options)

    downloader.snapshot_download = guarded_snapshot_download
    failed = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        selected = downloader.REGISTRY if args.model == "all" else [args.model]
        pending = {executor.submit(downloader.stage, key): key for key in selected}
        for future in as_completed(pending):
            key = pending[future]
            try:
                future.result()
                verify_snapshot_links(key)
            except Exception as exc:
                failed.append((key, str(exc)))
                print("SMALL_MODEL_STAGE_FAILED", key, repr(exc), flush=True)
    if failed:
        raise RuntimeError(f"Incomplete staging, safe to retry: {failed}")
    print("ALL_THREE_SMALL_MODELS_STAGED", flush=True)


if __name__ == "__main__":
    main()
