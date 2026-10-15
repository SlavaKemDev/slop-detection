"""Local image/video demo using the exact frozen submission inference functions."""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import shutil
import tempfile
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from aic.data import preprocess_rgb
from aic.predict import infer_batch, load_inference, native_mask

MAX_UPLOAD = 25 * 1024**2
MAX_PIXELS = 30_000_000
MAX_RESULTS = 128 * 1024**2


class MediaError(ValueError):
    """A safe error message that can be shown in the browser."""


def overlay(rgb, mask):
    result = rgb.copy()
    selected = mask > 0
    result[selected] = (rgb[selected] * .55 + np.array([255, 0, 0]) * .45).astype(np.uint8)
    return result


class Demo:
    def __init__(self, checkpoint, device):
        self.device = device
        self.model, self.config = load_inference(torch.load(checkpoint, map_location="cpu", weights_only=False), device)
        self.temporary = None
        self.reset()

    def reset(self):
        if self.temporary is not None:
            self.temporary.cleanup()
        self.temporary = tempfile.TemporaryDirectory(prefix="aic-demo-")
        self.files, self.token = {}, uuid.uuid4().hex

    def close(self):
        self.temporary.cleanup()

    def register(self, path, mime):
        url = f"/result/{self.token}/{path.name}"
        self.files[url] = (path, mime)
        return url

    def mask(self, rgb):
        probabilities, cls, routes = infer_batch(self.model, preprocess_rgb(rgb, self.config["size"])[None],
                                                self.config, self.device)
        return native_mask(probabilities[0], rgb.shape[:2], cls[0], self.config,
                           None if routes is None else routes[0])

    def image(self, raw, directory):
        try:
            with Image.open(io.BytesIO(raw)) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise MediaError("Изображение превышает лимит 30 мегапикселей.")
                if image.format not in ("JPEG", "PNG", "WEBP") or getattr(image, "is_animated", False):
                    raise MediaError("Выберите неподвижное изображение JPEG, PNG или WebP.")
                rgb = np.asarray(image.convert("RGB"))
        except (OSError, Image.DecompressionBombError) as error:
            raise MediaError("Не удалось прочитать изображение JPEG, PNG или WebP.") from error
        mask = self.mask(rgb)
        mask_path, preview = directory / "mask.png", directory / "overlay.jpg"
        Image.fromarray(mask).save(mask_path, optimize=True)
        Image.fromarray(overlay(rgb, mask)).save(preview, quality=90)
        return dict(kind="image", detected=bool(mask.any()), area=float((mask > 0).mean()),
                    width=rgb.shape[1], height=rgb.shape[0], mask_url=self.register(mask_path, "image/png"),
                    overlay_url=self.register(preview, "image/jpeg"))

    def video(self, raw, directory):
        source = directory / "upload.bin"
        source.write_bytes(raw)
        capture, writer = cv2.VideoCapture(str(source)), None
        try:
            width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps, count = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if not capture.isOpened() or not math.isfinite(fps) or fps <= 0 or min(width, height) <= 0:
                raise MediaError("Не удалось прочитать видео и его частоту кадров.")
            if width * height > MAX_PIXELS:
                raise MediaError("Видеокадр превышает лимит 30 мегапикселей.")
            limit = min(300, int(fps * 10))
            if math.isfinite(count) and count > limit:
                raise MediaError("Видео должно быть не длиннее 10 секунд и 300 кадров.")
            for codec, suffix, mime in (("VP80", "webm", "video/webm"), ("MJPG", "avi", "video/x-msvideo")):
                destination = directory / ("overlay." + suffix)
                writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*codec), fps,
                                         (width + width % 2, height + height % 2))
                if writer.isOpened():
                    break
                writer.release()
                destination.unlink(missing_ok=True)
            if not writer.isOpened():
                raise MediaError("OpenCV не поддерживает запись VP8 или MJPEG; видеорезультат недоступен.")
            frames = marked = 0
            preview = directory / "preview.jpg"
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frames >= limit:
                    raise MediaError("Видео превышает 10 секунд или 300 кадров; результат не усечён.")
                if frame.shape[:2] != (height, width):
                    raise MediaError("Видео с меняющимся размером кадра не поддерживается.")
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mask = self.mask(rgb)
                visual = overlay(rgb, mask)
                if frames == 0:
                    Image.fromarray(visual).save(preview, quality=90)
                visual = cv2.copyMakeBorder(visual, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT)
                writer.write(cv2.cvtColor(visual, cv2.COLOR_RGB2BGR))
                frames, marked = frames + 1, marked + int(mask.any())
                self.check_size(directory)
            if not frames:
                raise MediaError("В видео нет доступных кадров.")
            if math.isfinite(count) and count > 0 and frames < int(count):
                raise MediaError("Видео завершилось раньше заявленного числа кадров; полный результат недоступен.")
            writer.release()
            return dict(kind="video", detected=bool(marked), frames=frames, marked_frames=marked,
                        fps=fps, duration=frames / fps, video_type=mime,
                        video_url=self.register(destination, mime), preview_url=self.register(preview, "image/jpeg"),
                        note="Без звука. Каждый декодированный кадр обработан; AVI можно скачать, если браузер его не воспроизводит.")
        finally:
            capture.release()
            if writer is not None:
                writer.release()

    @staticmethod
    def check_size(directory):
        if sum(path.stat().st_size for path in directory.iterdir() if path.is_file()) > MAX_RESULTS:
            raise MediaError("Результат превышает лимит временных файлов 128 MiB.")

    def analyze(self, kind, raw):
        self.reset()
        try:
            if not 0 < len(raw) <= MAX_UPLOAD:
                raise MediaError("Допустимый размер файла: от 1 байта до 25 MiB.")
            directory = Path(self.temporary.name)
            result = self.image(raw, directory) if kind == "image" else self.video(raw, directory)
            self.check_size(directory)
            return result
        except Exception:
            self.reset()
            raise


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def respond(self, status, body, mime="application/json"):
        body = json.dumps(body, ensure_ascii=False).encode() if isinstance(body, dict) else body
        self.send_response(status)
        for key, value in {"Content-Type": mime, "Content-Length": str(len(body)),
                           "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        host = self.headers.get("Host", "")
        valid = (len(self.headers.get_all("Host", [])) == 1
                 and re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::\d{1,5})?", host)
                 and self.headers.get("Origin") in (None, "http://" + host))
        if not valid:
            self.respond(403, {"error": "Разрешены только локальные запросы с той же страницы."})
        return valid

    def do_GET(self):
        if not self.allowed():
            return
        if self.path == "/":
            return self.respond(200, Path(__file__).with_name("index.html").read_bytes(), "text/html; charset=utf-8")
        entry = self.server.demo.files.get(self.path)
        if entry is None:
            return self.respond(404, {"error": "Результат не найден или уже очищен."})
        path, mime = entry
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        with path.open("rb") as stream:
            shutil.copyfileobj(stream, self.wfile)

    def do_POST(self):
        if not self.allowed():
            return
        if self.path not in ("/image", "/video"):
            return self.respond(404, {"error": "Неизвестная операция."})
        length = self.headers.get("Content-Length", "")
        if (self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1
                or len(length) > 8 or not length.isascii() or not length.isdigit()):
            return self.respond(400, {"error": "Нужен корректный Content-Length без chunked encoding."})
        if not 0 < int(length) <= MAX_UPLOAD:
            return self.respond(413, {"error": "Максимальный размер файла — 25 MiB."})
        kind = self.path[1:]
        mime = self.headers.get("Content-Type", "").split(";", 1)[0].lower()
        if mime != "application/octet-stream" and not mime.startswith(kind + "/"):
            return self.respond(415, {"error": "Неподдерживаемый Content-Type."})
        try:
            raw = self.rfile.read(int(length))
            if len(raw) != int(length):
                raise MediaError("Загрузка файла не завершена.")
            result = self.server.demo.analyze(kind, raw)
        except MediaError as error:
            return self.respond(400, {"error": str(error)})
        except Exception:
            return self.respond(400, {"error": "Не удалось обработать файл. Проверьте его формат и доступную память."})
        self.respond(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", choices=["127.0.0.1", "0.0.0.0"], default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    demo = Demo(args.checkpoint, device)
    try:
        with HTTPServer((args.host, args.port), Handler) as server:
            server.demo = demo
            print(f"Демо: http://127.0.0.1:{args.port} — {Path(args.checkpoint).name}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        demo.close()


if __name__ == "__main__":
    main()
