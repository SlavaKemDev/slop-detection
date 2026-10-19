"""Upload / download files through pomf.lain.la (public, permanent, <= 1 GiB per file).

Exchange of experiment scaffolds, checkpoints and results between our agents (see remote/README.md).
Everything on pomf is public: never upload competition data, and set POMF_KEY (shared over kmcp, not
here) so code and checkpoints are stored AES-256 encrypted (openssl enc -aes-256-cbc -pbkdf2 -iter 200000).

python scripts/pomf.py up FILE [FILE ...]          # prints one line per file: <url> <sha1> <bytes> <name>
python scripts/pomf.py down URL -o OUT [--sha1 HEX] # resumable; verifies sha1 when given
python scripts/pomf.py down MANIFEST.txt -d DIR    # every "<url> <sha1> <bytes> <name>" line -> DIR/<name>

Uses curl (streaming, retries, resume); the server's "hash" field is the sha1 of the stored bytes, so
every upload is verified end to end (sha1/bytes in the manifest are of the stored, possibly encrypted, blob).
Manual equivalent of an encrypted download (no checkout needed):
  curl -sSL -o f.enc <url> && openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:POMF_KEY -in f.enc -out f
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

UPLOAD_URL = "https://pomf.lain.la/upload.php"
MAX_BYTES = 1 << 30  # shortcut: no splitting, files must fit one upload; add split+manifest if ever needed
CIPHER = ["openssl", "enc", "-aes-256-cbc", "-pbkdf2", "-iter", "200000", "-pass", "env:POMF_KEY"]


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def upload(path, tries=5):
    path = Path(path)
    if os.environ.get("POMF_KEY"):
        with tempfile.TemporaryDirectory() as tmp:
            blob = Path(tmp) / path.name
            subprocess.run(CIPHER + ["-salt", "-in", str(path), "-out", str(blob)], check=True)
            return _upload(blob, tries)
    with open(path, "rb") as f:
        if f.read(2) == b"PK":  # pomf answers 500 to zip content (and to any *.zip name); ciphertext passes
            sys.exit(f"{path}: pomf rejects zip files; set POMF_KEY to upload it encrypted")
    return _upload(path, tries)


def _upload(path, tries):
    size = path.stat().st_size
    if size > MAX_BYTES:
        sys.exit(f"{path}: {size} bytes > 1 GiB pomf limit; split it or strip the checkpoint")
    digest = sha1(path)
    sent_as = re.sub(r"[^A-Za-z0-9_-]", "_", path.name) + ".bin"  # the manifest keeps the real name
    for attempt in range(1, tries + 1):
        proc = subprocess.run(["curl", "-sS", "--fail-with-body", "--max-time", "7200",
                               "-F", f"files[]=@{path};filename={sent_as}", UPLOAD_URL],
                              capture_output=True, text=True)
        try:
            info = json.loads(proc.stdout)["files"][0]
            if info["hash"] != digest:
                raise ValueError(f"server sha1 {info['hash']} != local {digest}")
            return f"{info['url']} {digest} {size} {path.name}"
        except Exception as exc:  # noqa: BLE001 - retry any transport/server failure (incl. 429), then give up loudly
            print(f"upload {path.name} attempt {attempt}/{tries} failed: {exc}; "
                  f"{(proc.stderr or proc.stdout)[-300:]}", file=sys.stderr)
            time.sleep(60 * attempt)
    sys.exit(f"upload of {path} failed")


def download(url, out, expect_sha1=None):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    key = bool(os.environ.get("POMF_KEY"))
    blob = out.with_name(out.name + ".enc") if key else out
    if not (expect_sha1 and blob.exists() and sha1(blob) == expect_sha1):
        subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "8", "--retry-all-errors", "--retry-delay", "15",
                        "-C", "-", "-o", str(blob), url], check=True)
        if expect_sha1 and sha1(blob) != expect_sha1:
            blob.unlink()
            sys.exit(f"{url}: sha1 mismatch, file removed; re-run to download again")
    if key:
        if subprocess.run(CIPHER + ["-d", "-in", str(blob), "-out", str(out)]).returncode:
            out.unlink(missing_ok=True)
            sys.exit(f"{url}: decryption failed (wrong POMF_KEY?); encrypted blob kept at {blob}")
        blob.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("up")
    up.add_argument("files", nargs="+")
    down = sub.add_parser("down")
    down.add_argument("src", help="a pomf URL, or a manifest file of 'url sha1 bytes name' lines")
    down.add_argument("-o", "--out", help="output file (URL mode)")
    down.add_argument("-d", "--dir", default=".", help="output directory (manifest mode)")
    down.add_argument("--sha1")
    args = p.parse_args()
    if args.cmd == "up":
        for f in args.files:
            print(upload(f), flush=True)
    elif args.src.startswith("http"):
        if not args.out:
            sys.exit("down URL needs -o OUT (pomf renames files)")
        download(args.src, args.out, args.sha1)
    else:
        for line in Path(args.src).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                url, digest, _, name = line.split(maxsplit=3)
                download(url, Path(args.dir) / name, digest)
                print("ok", name, flush=True)


if __name__ == "__main__":
    main()
