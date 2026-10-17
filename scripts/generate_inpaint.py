"""Generate extra training edits with open inpainting models on the provided stage2 originals.

Each job takes stage2 (original, GT object mask) pairs, edits the masked object with one generator,
hard-composites the result into the original through the exact GT mask (outside pixels unchanged, as in
train_stage2), optionally resamples the whole frame to a nearby non-mod-16 size (train_stage2 edits are
generated at a mod-16 size and resized back), and saves JPEG q100 4:4:4 like the competition data.
Rows keep the scene group and split of their original; val-split rows get split "genval" (diagnostics
only, never trained on or used for thresholds).

Generators (weights under $HF_HOME / $AIC_ROOT/hf/lama, fp16, offline):
  sdxl  diffusers/stable-diffusion-xl-1.0-inpainting-0.1, full frame at the original's size
  ds8   Lykon/dreamshaper-8-inpainting (SD1.5 inpaint), square crop around the mask resized to 512
  lama  big-lama TorchScript (object removal), full frame

AIC_ROOT=<ws> python scripts/generate_inpaint.py --gen sdxl --shard 0 --nshards 2 --limit 1500
"""
import argparse
import io
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

W = Path(os.environ.get("AIC_ROOT", "/scratch/ws/aaturevich-aic"))
ROOT = W / "data_stage2"
COCO = ("person bicycle car motorcycle airplane bus train truck boat bench bird cat dog horse sheep cow "
        "elephant bear zebra giraffe backpack umbrella handbag suitcase frisbee skis snowboard kite skateboard "
        "surfboard bottle cup fork knife spoon bowl banana apple sandwich orange broccoli carrot pizza donut "
        "cake chair couch bed table toilet laptop phone book clock vase teddy-bear lamp plant").split()
STYLE = ["", "photo of a {}", "a {}, realistic photo", "a red {}", "an old {}", "a small {}", "a {} made of wood"]


def prompt(rng):
    if rng.random() < 0.2:
        return ""
    return rng.choice(STYLE[1:]).format(rng.choice(COCO).replace("-", " "))


def load_generator(name, device):
    if name == "lama":
        model = torch.jit.load(str(W / "hf/lama/big-lama.pt"), map_location=device).eval()
        return model
    from diffusers import StableDiffusionInpaintPipeline, StableDiffusionXLInpaintPipeline
    if name == "sdxl":
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            "diffusers/stable-diffusion-xl-1.0-inpainting-0.1", torch_dtype=torch.float16, variant="fp16")
    elif name == "ds8":
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            "Lykon/dreamshaper-8-inpainting", torch_dtype=torch.float16, variant="fp16", safety_checker=None,
            requires_safety_checker=False)
    else:
        raise ValueError(name)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


@torch.no_grad()
def lama(model, img, mask, device):
    h, w = img.shape[:2]
    ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
    x = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    m = np.pad(mask, ((0, ph), (0, pw)), mode="reflect")
    xt = torch.from_numpy(x).permute(2, 0, 1)[None].float().div(255).to(device)
    mt = torch.from_numpy((m > 0).astype(np.float32))[None, None].to(device)
    out = model(xt, mt)[0].permute(1, 2, 0).cpu().numpy()
    return np.clip(out * 255, 0, 255).astype(np.uint8)[:h, :w]


def diffuse(pipe, name, img, mask, rng, device):
    """Return the generator's RGB for the whole frame (only the GT region is used afterwards)."""
    h, w = img.shape[:2]
    gen = torch.Generator(device).manual_seed(int(rng.integers(2**31)))
    strength = 1.0 if rng.random() < 0.6 else float(rng.uniform(0.7, 0.95))
    kw = dict(prompt=prompt(rng), negative_prompt="blurry, low quality, distorted", strength=strength,
              num_inference_steps=int(rng.integers(20, 31)), guidance_scale=float(rng.uniform(5, 9)), generator=gen)
    dil = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    if name == "sdxl":
        ah, aw = h - h % 8, w - w % 8
        out = pipe(image=Image.fromarray(img[:ah, :aw]), mask_image=Image.fromarray(dil[:ah, :aw] * 255),
                   height=ah, width=aw, **kw).images[0]
        full = img.copy()
        full[:ah, :aw] = np.asarray(out.convert("RGB").resize((aw, ah), Image.BICUBIC))
        return full
    # ds8: square crop around the mask bbox (context x2), processed at 512 and pasted back
    ys, xs = np.nonzero(mask)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    side = int(np.clip(2 * max(ys.max() - ys.min(), xs.max() - xs.min()) + 32, 192, min(h, w)))
    y0, x0 = int(np.clip(cy - side // 2, 0, h - side)), int(np.clip(cx - side // 2, 0, w - side))
    crop = Image.fromarray(img[y0:y0 + side, x0:x0 + side]).resize((512, 512), Image.LANCZOS)
    cm = Image.fromarray(dil[y0:y0 + side, x0:x0 + side] * 255).resize((512, 512), Image.NEAREST)
    out = pipe(image=crop, mask_image=cm, height=512, width=512, **kw).images[0]
    full = img.copy()
    full[y0:y0 + side, x0:x0 + side] = np.asarray(out.convert("RGB").resize((side, side), Image.LANCZOS))
    return full


def finish(img, gen_rgb, mask, rng):
    """Hard composite through the exact GT mask, optional whole-frame resample, JPEG q100 4:4:4."""
    out = np.where(mask[..., None] > 0, gen_rgb, img)
    m = mask
    if rng.random() < 0.5:
        h, w = out.shape[:2]
        nh, nw = h + int(rng.integers(-12, 13)), w + int(rng.integers(-12, 13))
        nh, nw = min(nh, 1024), min(nw, 1024)
        out = np.asarray(Image.fromarray(out).resize((nw, nh), Image.BICUBIC))
        m = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, "JPEG", quality=100, subsampling=0)
    return buf.getvalue(), m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gen", required=True, choices=["sdxl", "ds8", "lama"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="pairs per shard (train split)")
    p.add_argument("--val-limit", type=int, default=150, help="val-split pairs per shard (genval)")
    p.add_argument("--hours", type=float, default=2.7, help="stop cleanly after this wall time")
    args = p.parse_args()
    t0 = time.time()
    device = "cuda"
    index = pd.read_csv(W / "work_omp/meta/final_index.csv", low_memory=False)
    s2 = index[(index["stage"] == "stage2") & index["split"].isin(["train", "val"])]
    pairs = s2.drop_duplicates(["orgl_img_path", "gt_path"])[["orgl_img_path", "gt_path", "group", "split"]]
    pairs = pairs.sample(frac=1.0, random_state={"sdxl": 1, "ds8": 2, "lama": 3}[args.gen]).reset_index(drop=True)
    pairs = pairs.iloc[args.shard::args.nshards]
    pairs = pd.concat([pairs[pairs.split == "train"].head(args.limit),
                       pairs[pairs.split == "val"].head(args.val_limit)])
    out = ROOT / "gen" / args.gen
    (out / "img").mkdir(parents=True, exist_ok=True)
    (out / "mask").mkdir(parents=True, exist_ok=True)
    rows_path = out / f"rows_{args.shard}.jsonl"
    done = set()
    if rows_path.exists():
        done = {json.loads(line)["key"] for line in rows_path.read_text().splitlines() if line.strip()}
    model = load_generator(args.gen, device)
    rng = np.random.default_rng(1000 * args.shard + len(done))
    n = 0
    with rows_path.open("a") as log:
        for r in pairs.itertuples(index=False):
            key = f"{Path(r.orgl_img_path).stem}__{Path(r.gt_path).stem}"
            if key in done:
                continue
            if time.time() - t0 > args.hours * 3600:
                print("time budget reached", flush=True)
                break
            img = np.asarray(Image.open(ROOT / r.orgl_img_path).convert("RGB"))
            mask = (np.asarray(Image.open(ROOT / r.gt_path).convert("L")) > 128).astype(np.uint8)
            if mask.shape != img.shape[:2]:
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            if mask.sum() < 16:
                continue
            gen_rgb = (lama(model, img, mask, device) if args.gen == "lama"
                       else diffuse(model, args.gen, img, mask, rng, device))
            jpg, m = finish(img, gen_rgb, mask, rng)
            img_rel, mask_rel = f"gen/{args.gen}/img/{key}.jpg", f"gen/{args.gen}/mask/{key}.png"
            (ROOT / img_rel).write_bytes(jpg)
            Image.fromarray(m * 255).save(ROOT / mask_rel)
            row = {"key": key, "orgl_img_path": "", "chng_img_path": img_rel, "gt_path": mask_rel, "is_neg": False,
                   "area_frac": float(m.mean()), "source": args.gen, "group": r.group,
                   "split": "train" if r.split == "train" else "genval", "stage": "stage2"}
            log.write(json.dumps(row) + "\n")
            log.flush()
            n += 1
            if n % 50 == 0:
                print(f"{args.gen} shard {args.shard}: {n} done, {(time.time() - t0) / n:.1f} s/img", flush=True)
    print(f"{args.gen} shard {args.shard}: finished {n} new edits in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
