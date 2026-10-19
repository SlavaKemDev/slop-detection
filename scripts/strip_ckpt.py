"""Keep only what deployment loads (args + EMA weights, as aic.roi.load_segmenter / scripts/soup.py); in place.

strip_ckpt.py a.pth b.pth ...   (missing or already stripped files are skipped)
"""
import os
import sys

import torch

for path in sys.argv[1:]:
    if not os.path.exists(path):
        continue
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("model") is None and set(ck) <= {"args", "ema", "model", "soup"}:
        continue
    weights = ck["ema"] or ck["model"]
    torch.save({"args": ck["args"], "ema": weights, "model": None}, path + ".tmp")
    os.replace(path + ".tmp", path)
    print("stripped", path, flush=True)
