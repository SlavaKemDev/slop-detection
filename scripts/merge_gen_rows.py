"""Append generated edits (data_stage2/gen/*/rows_*.jsonl from generate_inpaint.py) to a training index.

AIC_ROOT=<ws> python scripts/merge_gen_rows.py --index final_index.csv --gens sdxl ds8 lama --out final_index_gen.csv \
    [--repeat 2]
Rows keep stage "stage2", so they share the sampler's stage2 mass with the real edits; train-split rows are
trained on (repeated --repeat times), "genval" rows stay out of training and threshold selection.
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd

W = Path(os.environ.get("AIC_ROOT", "/scratch/ws/aaturevich-aic"))
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--index", required=True)
p.add_argument("--gens", nargs="+", required=True)
p.add_argument("--out", required=True)
p.add_argument("--repeat", type=int, default=1)
args = p.parse_args()
meta = W / "work_omp/meta"
index = pd.read_csv(meta / args.index, low_memory=False)
rows = [json.loads(line) for g in args.gens for f in sorted((W / "data_stage2/gen" / g).glob("rows_*.jsonl"))
        for line in f.read_text().splitlines() if line.strip()]
gen = pd.DataFrame(rows).drop(columns="key")
gen["source"] = "gen_" + gen["source"]
gen = gen[gen["chng_img_path"].map(lambda p: (W / "data_stage2" / p).exists())]
leak = set(gen.loc[gen["split"] == "train", "group"]) & set(index.loc[index["split"] == "val", "group"])
assert not leak, f"{len(leak)} trained generated rows share a scene group with val"
train = gen[gen["split"] == "train"]
pd.concat([index, gen] + [train] * (args.repeat - 1), ignore_index=True).to_csv(meta / args.out, index=False)
print(gen.groupby(["source", "split"]).size().to_string(), f"\ntrain rows x{args.repeat} ->", meta / args.out)
genval = gen[gen["split"] == "genval"]
genval.assign(img_path=genval["chng_img_path"], mask_path=genval["gt_path"], label=1).to_csv(
    meta / "genval_split.csv", index=False)  # scripts/eval_roi.py --val-csv: unseen-generator diagnostic
