import io

import numpy as np
import pandas as pd
import torch
from PIL import Image

from aic import shift_validation


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.register_buffer("running_mean", torch.ones(1))
        self.fused_attn = False


class ImageSource:
    def read(self, path):
        image = Image.new("L" if path == "mask" else "RGB", (400, 400), 255)
        stream = io.BytesIO()
        image.save(stream, "PNG")
        return stream.getvalue()


def test_validation_matches_half_graph_path_without_mutating_training_ema(monkeypatch):
    graphs = []

    class FakeGraph(torch.nn.Module):
        def __init__(self, model, size):
            super().__init__()
            self.model = model.half()
            assert not model.training and model.fused_attn
            graphs.append((self, size))

    monkeypatch.setattr(shift_validation, "GraphedSegmenter", FakeGraph)
    monkeypatch.setattr(shift_validation, "load_segmenter",
                        lambda path, device: (TinyModel(), 448, 55.5367, {"encoder": "fake"}))
    monkeypatch.setattr(shift_validation, "encoder_preprocessing", lambda encoder: {"interpolation": 2})

    def predict(image, a, size_a, crops, interpolation):
        assert a is graphs[0][0] and size_a == 448
        assert crops[0] == (graphs[-1][0], 384)
        assert next(a.parameters()).dtype == next(crops[0][0].parameters()).dtype == torch.float16
        probability = np.full(image.shape[:2], 0.7, dtype=np.float32)
        return probability, probability, 1.0, [1.0], np.zeros(image.shape[:2], dtype=bool)

    monkeypatch.setattr(shift_validation, "roi_predict", predict)
    index = pd.DataFrame(dict(stage=["stage2", "stage2"], label=[0, 1],
                              img_path=["clean", "edited"], mask_path=[None, "mask"]))
    source = ImageSource()
    validator = shift_validation.RoiShiftValidation("A.pth", index, source, source, "cuda")
    ema = TinyModel().train()
    before = {name: value.clone() for name, value in ema.state_dict().items()}
    validator(ema)
    validator(ema)
    assert [size for _, size in graphs] == [448, 384, 384]
    assert graphs[1][0].model is not ema and graphs[2][0].model is not ema
    assert ema.training and not ema.fused_attn and ema.weight.dtype == torch.float32
    for name, value in ema.state_dict().items():
        assert torch.equal(value, before[name]) and value.dtype == before[name].dtype
