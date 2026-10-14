"""Resume the public stage1 train ZIP using four HTTP streams on the GPU server.

Run only on the agreed server: the default archive is 39 GB. An incomplete
download stays in ``<out>.part``; the final ZIP is published only on success.
"""

import argparse
import os
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_final_data import HTTPRangeFile, STAGE1_URL

CHUNK_SIZE = 32 * 1024 * 1024


def validate_zip(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        if not archive.infolist():
            raise ValueError("archive has no members")
        damaged = archive.testzip()
        if damaged:
            raise ValueError(f"ZIP CRC check failed: {damaged}")


def download(url: str, out: Path, workers: int = 4) -> None:
    if workers < 1 or workers > 4:
        raise ValueError("workers must be between 1 and 4")
    size = HTTPRangeFile(url).size
    part = out.with_name(out.name + ".part")
    if out.exists():
        if out.stat().st_size == size:
            validate_zip(out)
            print(f"Archive complete: {out}", flush=True)
            return
        if part.exists():
            raise ValueError("both incomplete output and .part exist; resolve them before resuming")
        out.rename(part)
    out.parent.mkdir(parents=True, exist_ok=True)
    prefix = part.stat().st_size if part.exists() else 0
    if prefix > size:
        raise ValueError("existing partial file is larger than the remote archive")
    local = threading.local()
    descriptor = os.open(part, os.O_RDWR | os.O_CREAT, 0o600)

    def fetch(start: int) -> int:
        if not hasattr(local, "remote"):
            local.remote = HTTPRangeFile(url)
            if local.remote.size != size:
                raise ValueError("remote archive size changed during download")
        length = min(CHUNK_SIZE, size - start)
        local.remote.seek(start)
        data = memoryview(local.remote.read(length))
        written = 0
        while written < length:
            count = os.pwrite(descriptor, data[written:], start + written)
            if not count:
                raise IOError("zero-byte archive write")
            written += count
        return length

    print(f"Resuming {prefix}/{size} bytes with {workers} HTTP streams", flush=True)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fetch, start) for start in range(prefix, size, CHUNK_SIZE)]
            complete = prefix
            try:
                for i, future in enumerate(as_completed(futures), 1):
                    complete += future.result()
                    if i % 16 == 0 or complete == size:
                        print(f"Downloaded {complete}/{size} bytes ({100 * complete / size:.1f}%)", flush=True)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        os.fsync(descriptor)
        validate_zip(part)
    except BaseException:
        # Workers have finished before truncation: no sparse holes can look complete.
        os.ftruncate(descriptor, prefix)
        raise
    finally:
        os.close(descriptor)
    part.replace(out)
    print(f"Archive ready: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--url", default=STAGE1_URL)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    download(args.url, args.out.expanduser().resolve(), args.workers)


if __name__ == "__main__":
    main()
