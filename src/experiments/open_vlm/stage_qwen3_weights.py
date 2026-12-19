"""Stage the pinned CUB200 Qwen3-VL checkpoint directly on Genkai."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import os
import time
import urllib.error
import urllib.request

from filelock import FileLock
from huggingface_hub import snapshot_download

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
WEIGHTS = [
    ("model-00001-of-00004.safetensors", 4902275944, "d5d0aef0eb170fc7453a296c43c0849a56f510555d3588e4fd662bb35490aefa"),
    ("model-00002-of-00004.safetensors", 4915962496, "8be88fb5501e4d5719a6d4cc212e6a13480330e74f3e8c77daa1a68f199106b5"),
    ("model-00003-of-00004.safetensors", 4999831048, "83de00eafe6e0d57ccd009dbcf71c9974d74df2f016c27afb7e95aafd16b2192"),
    ("model-00004-of-00004.safetensors", 2716270024, "0a88b98e9f96270973f567e6a2c103ede6ccdf915ca3075e21c755604d0377a5"),
]
SRC = Path(__file__).resolve().parents[2]
CONTROL = SRC / "result/open_vlm/control"
HF_HOME = Path(os.environ.get("HF_HOME", SRC / "result/VLM_label/hf_cache"))


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HOME"] = str(HF_HOME)
    with FileLock(str(CONTROL / "qwen3_weights_stage.lock"), timeout=1):
        snapshot = Path(snapshot_download(MODEL, revision=REVISION, cache_dir=str(HF_HOME / "hub"),
                                        allow_patterns=["*.json", "*.txt", "*.jinja", "*.model"], max_workers=4))
        cache = snapshot.parents[1]
        staged = []
        for filename, total, sha in WEIGHTS:
            final = cache / "blobs" / sha
            lock = HF_HOME / "hub/.locks" / cache.name / (sha + ".lock")
            lock.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(lock), timeout=20):
                if not final.exists():
                    partial = final.with_name(sha + ".incomplete")
                    initial = partial.stat().st_size if partial.exists() else 0
                    if initial > total:
                        raise RuntimeError("Partial shard is too large.")
                    parts = CONTROL / "weight_parts/qwen3_vl_8b" / sha
                    parts.mkdir(parents=True, exist_ok=True)
                    bounds = [(start, min(total, start + 64 * 1024**2) - 1)
                              for start in range(initial, total, 64 * 1024**2)]
                    started = time.monotonic()

                    def fetch(bound):
                        start, stop = bound
                        path = parts / f"{start}-{stop}.bin"
                        expected = stop - start + 1
                        if path.exists() and path.stat().st_size == expected:
                            return path
                        temporary = path.with_suffix(".part")
                        for attempt in range(4):
                            try:
                                url = (f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{filename}"
                                       f"?download=1&part={start}&fresh={time.time_ns()}")
                                request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop}"})
                                with urllib.request.urlopen(request, timeout=45) as response:
                                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop}/{total}":
                                        raise RuntimeError("The server did not honor the byte range.")
                                    with temporary.open("wb") as stream:
                                        while block := response.read(1024**2):
                                            stream.write(block)
                                if temporary.stat().st_size != expected:
                                    raise RuntimeError("Incomplete byte range.")
                                temporary.replace(path)
                                return path
                            except Exception as exc:
                                if attempt == 3:
                                    raise RuntimeError(f"Shard range failed: {filename}, {start}, {type(exc).__name__}") from None
                                delay = 2 * (attempt + 1)
                                if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                                    try:
                                        delay = max(delay, int(exc.headers.get("Retry-After", "30")))
                                    except ValueError:
                                        delay = 30
                                time.sleep(delay)

                    downloaded = 0
                    print("SHARD_START", filename, "remaining_bytes", total - initial, flush=True)
                    with ThreadPoolExecutor(max_workers=4) as executor:
                        futures = [executor.submit(fetch, bound) for bound in bounds]
                        for number, future in enumerate(as_completed(futures), 1):
                            downloaded += future.result().stat().st_size
                            if number % 8 == 0 or number == len(futures):
                                print("SHARD_PROGRESS", filename, initial + downloaded, total,
                                      "MiB/s", round(downloaded / 2**20 / (time.monotonic() - started), 2), flush=True)
                    with partial.open("ab") as stream:
                        for start, stop in bounds:
                            with (parts / f"{start}-{stop}.bin").open("rb") as part:
                                while block := part.read(8 * 1024**2):
                                    stream.write(block)
                        stream.flush()
                        os.fsync(stream.fileno())
                    digest = hashlib.sha256()
                    with partial.open("rb") as stream:
                        for block in iter(lambda: stream.read(8 * 1024**2), b""):
                            digest.update(block)
                    if partial.stat().st_size != total or digest.hexdigest() != sha:
                        raise RuntimeError("Checkpoint SHA256 verification failed.")
                    partial.replace(final)
                    for start, stop in bounds:
                        (parts / f"{start}-{stop}.bin").unlink()
                if final.stat().st_size != total:
                    raise RuntimeError("Unexpected checkpoint shard size.")
                link = snapshot / filename
                if not link.exists():
                    link.symlink_to(os.path.relpath(final, snapshot))
            staged.append({"filename": filename, "size": total, "sha256": sha})
            print("SHARD_READY", filename, flush=True)
        record = {"model": MODEL, "revision": REVISION, "snapshot": str(snapshot), "shards": staged,
                  "complete": True, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %z")}
        path = CONTROL / "qwen3_weights_ready.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(path)
        print("QWEN3_WEIGHTS_READY", snapshot, flush=True)


if __name__ == "__main__":
    main()
