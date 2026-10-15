import argparse
import io
import json
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import torch
from PIL import Image

from aic import predict
from aic.data import IMAGENET_MEAN, IMAGENET_STD, TestDataset, preprocess_rgb
from demo.server import Demo, Handler, MAX_PIXELS, MAX_UPLOAD, MediaError


def image_bytes(rgb):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG")
    return stream.getvalue()


class TinyPredictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(-1.))

    def forward(self, images, return_router=False):
        masks = images[:, :1] * .7 + self.bias
        cls = masks.mean((1, 2, 3))[:, None]
        route = images.mean((1, 2, 3))
        router = torch.stack((route, -route), 1)
        return (masks, cls, router) if return_router else (masks, cls)


class DemoTest(unittest.TestCase):
    def test_preprocess_matches_legacy_and_testdataset_exactly(self):
        rgb = np.arange(7 * 11 * 3, dtype=np.uint8).reshape(7, 11, 3)
        resized = cv2.resize(rgb, (8, 8), interpolation=cv2.INTER_LINEAR)
        old = (resized.astype(np.float32) / 255. - IMAGENET_MEAN) / IMAGENET_STD
        expected = torch.from_numpy(old.transpose(2, 0, 1).copy())
        self.assertTrue(torch.equal(preprocess_rgb(rgb, 8), expected))
        source = SimpleNamespace(read=lambda _: image_bytes(rgb))
        sample = TestDataset(["fixture.png"], source, size=8)[0]
        self.assertTrue(torch.equal(sample["image"], expected))
        self.assertEqual((sample["orig_h"], sample["orig_w"]), (7, 11))

    def test_cli_and_demo_png_bytes_match_saved_scalar_expert_and_flags_with_one_load(self):
        rgb = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3) * 2
        for expert_policy, ema in ((False, True), (True, False)):
            with self.subTest(expert_policy=expert_policy, ema=ema), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / "image.png").write_bytes(image_bytes(rgb))
                (root / "rows.csv").write_text("img_path\nimage.png\n")
                best = dict(threshold=.4, cls_threshold=0., min_area=.01)
                if expert_policy:
                    best.update(threshold_expert0=.4, threshold_expert1=.7)
                checkpoint = dict(args=dict(encoder="fixture", decoder="unet", size=8,
                    num_experts=2 if expert_policy else 1, no_forensic_stem=True,
                    channels_last=True, encoder_normalization=True, forensic_fusion=True),
                    model={"bias": torch.tensor(.3)}, ema={"bias": torch.tensor(.8)} if ema else None,
                    best=best, amp_dtype="bfloat16")
                path = root / "best.pth"
                torch.save(checkpoint, path)
                args = argparse.Namespace(checkpoint=path, data=str(root), test_csv=root / "rows.csv",
                    out=root / "cli", path_prefix="", batch_size=1, num_workers=0, use_ema=True,
                    threshold=None, cls_threshold=None, min_area=None, zip=False)
                with mock.patch("aic.predict.build_model", side_effect=lambda **_: TinyPredictor()) as builder, \
                        mock.patch("aic.predict.torch.cuda.is_available", return_value=False), \
                        mock.patch("aic.predict.parse_args", return_value=args):
                    predict.main()
                    cli = (args.out / "predictions/image_pred.png").read_bytes()
                    with mock.patch("demo.server.torch.load", wraps=torch.load) as loader:
                        demo = Demo(path, "cpu")
                        try:
                            first = demo.analyze("image", image_bytes(rgb))
                            first_path = demo.files[first["mask_url"]][0]
                            self.assertEqual(first_path.read_bytes(), cli)
                            with Image.open(first_path) as mask:
                                self.assertEqual(mask.mode, "L")
                                self.assertEqual(mask.size, (7, 5))
                                self.assertTrue(set(np.unique(mask)).issubset({0, 255}))
                            second = demo.analyze("image", image_bytes(rgb))
                            self.assertFalse(first_path.exists())
                            self.assertNotIn(first["mask_url"], demo.files)
                            self.assertEqual(demo.files[second["mask_url"]][0].read_bytes(), cli)
                            loader.assert_called_once()
                        finally:
                            folder = Path(demo.temporary.name)
                            demo.close()
                            self.assertFalse(folder.exists())
                    for call in builder.call_args_list:
                        self.assertIsNone(call.kwargs["encoder_weights"])
                        self.assertTrue(call.kwargs["forensic_fusion"])
                        self.assertTrue(call.kwargs["encoder_normalization"])

    def dummy_demo(self):
        with mock.patch("demo.server.torch.load", return_value={}), \
                mock.patch("demo.server.load_inference", return_value=(None, {})):
            return Demo("unused.pth", "cpu")

    def test_image_limits_and_invalid_media_cleanup_before_inference(self):
        demo = self.dummy_demo()
        try:
            with mock.patch.object(demo, "mask") as model, \
                    mock.patch("demo.server.Image.open") as opened:
                opened.return_value.__enter__.return_value.width = MAX_PIXELS + 1
                opened.return_value.__enter__.return_value.height = 1
                with self.assertRaisesRegex(MediaError, "30"):
                    demo.analyze("image", b"header")
                model.assert_not_called()
                opened.return_value.__enter__.return_value.convert.assert_not_called()
            for raw in (b"not an image", b"", b"x" * (MAX_UPLOAD + 1)):
                with self.subTest(size=len(raw)), self.assertRaises((MediaError, OSError)):
                    demo.analyze("image", raw)
                self.assertFalse(demo.files)
                self.assertEqual(list(Path(demo.temporary.name).iterdir()), [])
            with mock.patch("demo.server.MAX_RESULTS", 1), \
                    mock.patch.object(demo, "mask", return_value=np.zeros((2, 3), np.uint8)), \
                    self.assertRaisesRegex(MediaError, "временных файлов"):
                demo.analyze("image", image_bytes(np.zeros((2, 3, 3), np.uint8)))
            self.assertFalse(demo.files)
            self.assertEqual(list(Path(demo.temporary.name).iterdir()), [])
        finally:
            demo.close()

    def test_video_processes_every_frame_falls_back_and_rejects_unreported_overlength(self):
        class Capture:
            def __init__(self, count, advertised=0, fps=2.):
                self.remaining, self.released, self.advertised, self.fps = count, False, advertised, fps

            def isOpened(self):
                return True

            def get(self, prop):
                return {cv2.CAP_PROP_FRAME_WIDTH: 8, cv2.CAP_PROP_FRAME_HEIGHT: 6,
                        cv2.CAP_PROP_FPS: self.fps, cv2.CAP_PROP_FRAME_COUNT: self.advertised}[prop]

            def read(self):
                self.remaining -= 1
                return (True, np.full((6, 8, 3), (20 + self.remaining) % 256, np.uint8)) if self.remaining >= 0 else (False, None)

            def release(self):
                self.released = True

        for count, advertised, fps in ((3, 0, 2.), (21, 0, 2.), (3, 4, 2.), (301, 0, 60.)):
            # Unknown count still enforces both limits; 3/4 detects premature EOF.
            with self.subTest(count=count, advertised=advertised, fps=fps):
                demo, capture = self.dummy_demo(), Capture(count, advertised, fps)
                writers = []
                def writer(path, *_):
                    Path(path).write_bytes(b"video")
                    result = mock.Mock()
                    result.isOpened.return_value = bool(writers)  # VP8 unavailable, MJPEG works.
                    writers.append(result)
                    return result
                try:
                    with mock.patch("demo.server.cv2.VideoCapture", return_value=capture), \
                            mock.patch("demo.server.cv2.VideoWriter", side_effect=writer), \
                            mock.patch.object(demo, "mask", side_effect=lambda rgb: np.full(rgb.shape[:2], 255, np.uint8)) as infer:
                        if count == 3 and not advertised:
                            result = demo.analyze("video", b"synthetic video")
                            self.assertEqual(result["frames"], 3)
                            self.assertEqual(result["marked_frames"], 3)
                            self.assertEqual(result["duration"], 1.5)
                            self.assertEqual(result["video_type"], "video/x-msvideo")
                            self.assertEqual(infer.call_count, 3)
                            self.assertEqual(writers[1].write.call_count, 3)
                        else:
                            with self.assertRaisesRegex(MediaError, "раньше" if advertised else "10 секунд"):
                                demo.analyze("video", b"synthetic video")
                            self.assertEqual(infer.call_count, count if advertised else min(300, int(fps * 10)))
                            self.assertFalse(demo.files)
                            self.assertEqual(list(Path(demo.temporary.name).iterdir()), [])
                    self.assertTrue(capture.released)
                    self.assertTrue(all(w.release.called for w in writers))
                finally:
                    demo.close()

    def handler(self, *, path="/image", host="localhost:8765", origin=None, length="1", body=b"x", extra=()):
        handler = Handler.__new__(Handler)
        handler.path, handler.headers = path, Message()
        if host is not None:
            handler.headers["Host"] = host
        if origin is not None:
            handler.headers["Origin"] = origin
        if length is not None:
            handler.headers["Content-Length"] = length
        handler.headers["Content-Type"] = "image/png"
        for key, value in extra:
            handler.headers[key] = value
        handler.rfile, handler.wfile = mock.Mock(), io.BytesIO()
        handler.rfile.read.return_value = body
        handler.server = SimpleNamespace(demo=SimpleNamespace(files={}, analyze=mock.Mock(return_value={"ok": True})))
        handler.send_response, handler.send_header, handler.end_headers = mock.Mock(), mock.Mock(), mock.Mock()
        return handler

    def test_http_bounds_origins_and_safe_routes_before_body_or_model(self):
        cases = [dict(host="evil.example"), dict(host="127.0.0.1.evil.example"),
                 dict(host="localhost@evil.example"), dict(host=None), dict(origin="http://evil.example"),
                 dict(origin="null"), dict(extra=[("Host", "evil.example")]),
                 dict(length=None), dict(length="-1"), dict(length="x"), dict(length="9" * 5000),
                 dict(length=str(MAX_UPLOAD + 1)), dict(extra=[("Content-Length", "1")]),
                 dict(extra=[("Transfer-Encoding", "chunked")]), dict(path="/../../.env")]
        for case in cases:
            with self.subTest(case=case):
                handler = self.handler(**case)
                handler.do_POST()
                self.assertGreaterEqual(handler.send_response.call_args.args[0], 400)
                handler.rfile.read.assert_not_called()
                handler.server.demo.analyze.assert_not_called()
        for origin in (None, "http://localhost:8765"):
            handler = self.handler(origin=origin)
            handler.do_POST()
            self.assertEqual(handler.send_response.call_args.args[0], 200)
            handler.server.demo.analyze.assert_called_once_with("image", b"x")
        for path in ("/.env", "/result/../../.env", "/result/%2e%2e/key", "/result/unknown/mask.png"):
            handler = self.handler(path=path)
            handler.do_GET()
            self.assertEqual(handler.send_response.call_args.args[0], 404)
            self.assertIsInstance(json.loads(handler.wfile.getvalue())["error"], str)


if __name__ == "__main__":
    unittest.main()
