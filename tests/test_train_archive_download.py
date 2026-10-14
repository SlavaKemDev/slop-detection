import io
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from scripts.download_train_archive import download


class ArchiveDownloadTests(unittest.TestCase):
    def setUp(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("stage1/train.csv", "img,mask\n" + "a,b\n" * 200)
        self.payload = data.getvalue()
        self.requests = []
        self.reject_after_probe = False
        self.reject_start = None
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                start, end = map(int, self.headers["Range"].split("=")[1].split("-"))
                owner.requests.append((start, end))
                if (owner.reject_after_probe and end > start) or (owner.reject_start is not None and start >= owner.reject_start):
                    self.send_response(200)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(owner.payload)}")
                self.send_header("Content-Length", str(end - start + 1))
                self.end_headers()
                self.wfile.write(owner.payload[start:end + 1])

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/train.zip"
        self.directory = tempfile.TemporaryDirectory()
        self.out = Path(self.directory.name) / "train.zip"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.directory.cleanup()

    def test_resume_preserves_prefix_and_publishes_only_complete_zip(self):
        self.out.write_bytes(self.payload[:41])
        with patch("scripts.download_train_archive.CHUNK_SIZE", 128):
            download(self.url, self.out)
        self.assertEqual(self.out.read_bytes(), self.payload)
        self.assertFalse(self.out.with_name("train.zip.part").exists())
        chunks = sorted((start, end) for start, end in self.requests if end > start)
        self.assertEqual(chunks[0][0], 41)
        self.assertEqual(chunks[-1][1], len(self.payload) - 1)
        for previous, following in zip(chunks, chunks[1:]):
            self.assertEqual(previous[1] + 1, following[0])
        with zipfile.ZipFile(self.out) as archive:
            self.assertEqual(archive.read("stage1/train.csv"), b"img,mask\n" + b"a,b\n" * 200)

    def test_ignored_range_preserves_original_partial_prefix(self):
        self.out.write_bytes(self.payload[:41])
        self.reject_after_probe = True
        with patch("scripts.download_train_archive.CHUNK_SIZE", 128):
            with self.assertRaisesRegex(RuntimeError, "HTTP ranges required"):
                download(self.url, self.out)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.out.with_name("train.zip.part").read_bytes(), self.payload[:41])

    def test_full_size_non_zip_is_not_accepted(self):
        self.out.write_bytes(b"x" * len(self.payload))
        with self.assertRaises(zipfile.BadZipFile):
            download(self.url, self.out)

    def test_complete_central_directory_with_corrupt_member_is_not_accepted(self):
        content = bytearray(self.payload)
        content[content.index(b"img,mask")] ^= 1
        self.payload = bytes(content)
        self.out.write_bytes(self.payload)
        with self.assertRaisesRegex(ValueError, "ZIP CRC check failed"):
            download(self.url, self.out)

    def test_failure_discards_chunks_written_beyond_prefix(self):
        self.out.write_bytes(self.payload[:41])
        self.reject_start = 41 + 2 * 128
        with patch("scripts.download_train_archive.CHUNK_SIZE", 128):
            with self.assertRaisesRegex(RuntimeError, "HTTP ranges required"):
                download(self.url, self.out)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.out.with_name("train.zip.part").read_bytes(), self.payload[:41])


if __name__ == "__main__":
    unittest.main()
