"""Build training indexes with mined hard negatives (scripts/mine_negatives.py outputs) as explicit clean rows.

All added rows get stage "stage2" so the stage2-only fine-tune sampler (S2FRAC=1.0) draws them, and keep their
re-encoding (stage1 src q95 -> q100). Writes two indexes next to final_index.csv:
  final_index_<tag>.csv      + false-alarm frames (area >= 1%, unique over all given mined files) x --repeat
  final_index_<tag>_nano.csv + the same + every other fetched nanobanana original x1 (new clean domain)
python scripts/build_hn_index.py mined_*.csv [--repeat 4]
"""
import argparse
import os
from pathlib import Path

import pandas as pd

W = Path(os.environ.get("AIC_ROOT", "/scratch/ws/aaturevich-aic"))
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("mined", nargs="+")
p.add_argument("--repeat", type=int, default=4)
p.add_argument("--tag", default="hn", help="writes final_index_<tag>.csv and final_index_<tag>_nano.csv")
args = p.parse_args()
meta = W / "work_omp/meta"
base = pd.read_csv(meta / "final_index.csv", low_memory=False)
m = pd.concat([pd.read_csv(f) for f in args.mined], ignore_index=True)
assert not set(m["group"]) & set(base.loc[base["split"] == "val", "group"]), "a mined frame shares a group with val"


def rows(df, source):
    return pd.DataFrame({"orgl_img_path": None, "chng_img_path": df["path"].values, "gt_path": None, "is_neg": True,
                         "area_frac": 0.0, "source": source, "group": df["group"].values, "split": "train",
                         "stage": "stage2", "recompress": df["recompress"].values})


hard = m[m["area"] >= 0.01].drop_duplicates("path")  # a frame mined in several rounds counts once
print(m.groupby("kind").agg(n=("area", "size"), false_alarm=("area", lambda a: round(float((a >= 0.01).mean()), 4))))
print(f"hard negatives: {len(hard)} unique (x{args.repeat})")
hn = pd.concat([base] + [rows(hard, "hardneg")] * args.repeat, ignore_index=True)
hn.to_csv(meta / f"final_index_{args.tag}.csv", index=False)
nano = m[(m["kind"] == "nano_src") & (m["area"] < 0.01)].drop_duplicates("path")
nano = nano[~nano["path"].isin(hard["path"])]
pd.concat([hn, rows(nano, "nano_src")], ignore_index=True).to_csv(meta / f"final_index_{args.tag}_nano.csv", index=False)
print(f"wrote final_index_{args.tag}.csv (+{len(hard) * args.repeat}) and final_index_{args.tag}_nano.csv "
      f"(+{len(nano)} nano originals)")
