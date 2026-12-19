"""Download and verify pinned open VLMs on Genkai; does not submit jobs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from filelock import FileLock
from huggingface_hub import snapshot_download, get_token


HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
REGISTRY = json.loads((HERE / "models.json").read_text())
CONTROL = SRC / "result/vlm_label/control/gen3_seed17"
HF_HOME = Path(os.environ.get("HF_HOME", SRC / "result/VLM_label/hf_cache"))


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def stage(key):
    spec = REGISTRY[key]
    ready = CONTROL / f"{key}_weights_ready.json"
    with FileLock(str(CONTROL / f"{key}_weights.lock"), timeout=1):
        snapshot = Path(snapshot_download(
            spec["repo"], revision=spec["revision"], cache_dir=str(HF_HOME / "hub"),
            allow_patterns=["*.json", "*.py", "*.txt", "*.jinja", "*.model"], max_workers=4))
        blobs = snapshot.parents[1] / "blobs"
        previous = json.loads(ready.read_text()) if ready.is_file() else {}
        for shard in spec["shards"]:
            filename, total, sha = shard["filename"], shard["size"], shard["sha256"]
            final = blobs / sha
            if final.is_file() and final.stat().st_size == total:
                verified = (previous.get("revision") == spec["revision"]
                            and shard in previous.get("shards", []))
                if not verified and digest(final) != sha:
                    raise RuntimeError(f"Existing checkpoint SHA256 mismatch: {key}/{filename}")
            else:
                parts = CONTROL / "weight_parts" / key / sha
                parts.mkdir(parents=True, exist_ok=True)
                bounds = [(start, min(total, start + 64 * 1024**2) - 1)
                          for start in range(0, total, 64 * 1024**2)]

                def fetch(bound):
                    start, stop = bound
                    part = parts / f"{start}-{stop}.bin"
                    expected = stop - start + 1
                    if part.is_file() and part.stat().st_size == expected:
                        return expected
                    temporary = part.with_suffix(".partial")
                    for attempt in range(6):
                        try:
                            url = (f"https://huggingface.co/{spec['repo']}/resolve/"
                                   f"{spec['revision']}/{filename}?download=1&part={start}&fresh={time.time_ns()}")
                            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop}", **({"Authorization": "Bearer " + get_token()} if get_token() else {})})
                            with urllib.request.urlopen(request, timeout=60) as response:
                                if (response.status != 206 or response.headers.get("Content-Range")
                                        != f"bytes {start}-{stop}/{total}"):
                                    raise RuntimeError("Server did not honor the requested byte range")
                                with temporary.open("wb") as stream:
                                    while block := response.read(1024**2):
                                        stream.write(block)
                            if temporary.stat().st_size != expected:
                                raise RuntimeError("Incomplete checkpoint byte range")
                            temporary.replace(part)
                            return expected
                        except Exception as exc:
                            if attempt == 5:
                                raise RuntimeError(f"Download failed: {key}/{filename}/{start}: {exc}") from exc
                            delay = min(60, 5 * (attempt + 1))
                            if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                                delay = max(delay, 30)
                            time.sleep(delay)

                print("SHARD_START", key, filename, total, flush=True)
                started, downloaded = time.monotonic(), 0
                with ThreadPoolExecutor(max_workers=4) as executor:
                    futures = [executor.submit(fetch, bound) for bound in bounds]
                    for number, future in enumerate(as_completed(futures), 1):
                        downloaded += future.result()
                        if number % 16 == 0 or number == len(futures):
                            print("SHARD_PROGRESS", key, filename, downloaded, total,
                                  "MiB/s", round(downloaded / 2**20 / (time.monotonic() - started), 2), flush=True)
                partial = blobs / (sha + ".incomplete")
                with partial.open("wb") as stream:
                    for start, stop in bounds:
                        with (parts / f"{start}-{stop}.bin").open("rb") as part:
                            while block := part.read(8 * 1024**2):
                                stream.write(block)
                    stream.flush()
                    os.fsync(stream.fileno())
                if partial.stat().st_size != total or digest(partial) != sha:
                    raise RuntimeError(f"Checkpoint SHA256 mismatch: {key}/{filename}")
                partial.replace(final)
                for path in parts.glob("*.bin"):
                    path.unlink()
            link = snapshot / filename
            if not link.exists():
                link.symlink_to(os.path.relpath(final, snapshot))
            print("SHARD_VERIFIED", key, filename, flush=True)
        record = dict(spec, snapshot=str(snapshot), complete=True,
                      verified_at=time.strftime("%Y-%m-%d %H:%M:%S %z"))
        temporary = ready.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(ready)
        print("MODEL_WEIGHTS_READY", key, snapshot, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", *REGISTRY], default="all")
    args = parser.parse_args()
    CONTROL.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(HF_HOME)
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    failures = []
    for key in REGISTRY if args.model == "all" else [args.model]:
        try:
            stage(key)
        except Exception as exc:
            failures.append((key, str(exc)))
            print("MODEL_DOWNLOAD_FAILED", key, repr(exc), flush=True)
    if failures:
        raise RuntimeError(f"Unfinished models (safe to retry staging): {failures}")


if __name__ == "__main__":
    main()
