"""Fetch a seeded random subset of nanobanana ORIGINALS (pico_nanobanana/src/*) straight out of the remote
nanobanana.zip on HF with HTTP range requests (no 16.9 GB download), into <out>/nano/src/.

They are unedited photos, used as extra clean negatives. Re-encoding to the test JPEG profile is done at training
time (index column recompress=100); files are stored byte-for-byte.
python scripts/fetch_nano_src.py --out /scratch/ws/aaturevich-aic/data_stage2 --n 6000 [--workers 8]
"""
import argparse
import io
import os
import random
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

URL = "https://huggingface.co/datasets/QwertyNice/Digital_Detective_AIC2026/resolve/main/nanobanana.zip"


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP range requests (enough for zipfile)."""

    def __init__(self, url, session):
        self.url, self.s, self.pos = url, session, 0
        self.size = int(self.s.head(url, allow_redirects=True, timeout=60).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        for _ in range(6):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"}, timeout=120)
                r.raise_for_status()
                data = r.content
                break
            except requests.RequestException:
                continue
        else:
            raise IOError(f"range {self.pos}-{end} failed")
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def session():
    s = requests.Session()
    tok = Path.home() / ".cache/huggingface/token"
    if tok.exists():
        s.headers["Authorization"] = f"Bearer {tok.read_text().strip()}"
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exclude-dir", default=None, help="skip originals whose file name exists there (held-out set)")
    p.add_argument("--names", default=None, help="text file of original file names to fetch (instead of --n/--seed)")
    args = p.parse_args()
    url = session().head(URL, allow_redirects=True, timeout=60).url  # signed CDN URL, reused for all ranges
    z = zipfile.ZipFile(RangeFile(url, session()))
    src = sorted((i for i in z.infolist() if "/src/" in i.filename and not i.is_dir()), key=lambda i: i.filename)
    print(f"{len(z.infolist())} members, {len(src)} originals", flush=True)
    if args.exclude_dir:
        skip = {f.name for f in Path(args.exclude_dir).glob("*")}
        src = [i for i in src if Path(i.filename).name not in skip]
        print(f"{len(src)} after excluding {len(skip)} names in {args.exclude_dir}", flush=True)
    if args.names:  # an exact list, e.g. the nano/src rows of a training index
        wanted = set(Path(args.names).read_text().split())
        pick = [i for i in src if Path(i.filename).name in wanted]
        missing = wanted - {Path(i.filename).name for i in pick}
        assert not missing, f"{len(missing)} requested names are not in the archive"
    else:
        pick = random.Random(args.seed).sample(src, min(args.n, len(src)))
    out = Path(args.out) / "nano/src"
    out.mkdir(parents=True, exist_ok=True)
    local = threading.local()

    def one(info):
        dst = out / Path(info.filename).name
        if dst.exists() and dst.stat().st_size == info.file_size:
            return 0
        if not hasattr(local, "z"):  # one remote handle per thread: zipfile is not thread-safe
            local.z = zipfile.ZipFile(RangeFile(url, session()))
        data = local.z.read(info.filename)
        tmp = dst.with_name(dst.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, dst)
        return len(data)

    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for i, nbytes in enumerate(pool.map(one, pick)):
            done += nbytes
            if i % 500 == 0:
                print(f"{i}/{len(pick)} {done / 2**20:.0f} MB", flush=True)
    print(f"done: {len(pick)} originals in {out}", flush=True)


if __name__ == "__main__":
    main()
