"""Weight-space average ("model soup" / WiSE-FT) of checkpoints fine-tuned from the same init.

python scripts/soup.py --out soup.pth a.pth b.pth c.pth            # uniform soup
python scripts/soup.py --out wise.pth --weights 0.5 0.5 parent.pth ft.pth
Averages the weights each checkpoint is deployed with (EMA if present, as aic.roi.load_segmenter);
integer buffers (BatchNorm counters) are taken from the first checkpoint, args too.
Same architecture and FLOPs as the inputs.
"""
import argparse

import torch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("ckpts", nargs="+")
p.add_argument("--weights", type=float, nargs="+", default=None)
p.add_argument("--out", required=True)
args = p.parse_args()
weights = args.weights or [1.0] * len(args.ckpts)
assert len(weights) == len(args.ckpts), "one weight per checkpoint"
weights = [w / sum(weights) for w in weights]

first = torch.load(args.ckpts[0], map_location="cpu", weights_only=False)
soup = None
for path, w in zip(args.ckpts, weights):
    ck = first if path == args.ckpts[0] else torch.load(path, map_location="cpu", weights_only=False)
    for key in ("size", "encoder", "decoder", "decoder_channels", "input_unshuffle"):
        assert ck["args"].get(key) == first["args"].get(key), f"{path}: args[{key}] differs"
    sd = ck["ema"] or ck["model"]
    if soup is None:
        soup = {k: (v.double() * w if v.is_floating_point() else v.clone()) for k, v in sd.items()}
        continue
    assert sd.keys() == soup.keys(), f"{path}: state_dict keys differ"
    for k, v in sd.items():
        if v.is_floating_point():
            soup[k] += v.double() * w
ref = first["ema"] or first["model"]
soup = {k: v.to(ref[k].dtype) for k, v in soup.items()}
torch.save({"args": first["args"], "ema": soup, "model": None,
            "soup": {"ckpts": args.ckpts, "weights": weights}}, args.out)
print(f"{len(args.ckpts)} checkpoints, weights {[round(w, 3) for w in weights]} -> {args.out}")
