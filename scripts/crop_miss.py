"""Why does the B crop miss edits? From an eval_roi npz with crop diagnostics (cover, a_in, win_ratio).
A miss = less than half of the GT inside the B crop. Split by edit area:
  blind   A's max probability inside the GT < 0.3 (A did not see the edit)
  weak    0.3 <= a_in < 0.6
  outbid  a_in >= 0.6 but another window had more A mass (win_ratio < 1)
python scripts/crop_miss.py evals/<name>.npz
"""
import sys

import numpy as np

B = [("<1%", 0, .01), ("1-3%", .01, .03), ("3-8%", .03, .08), (">=8%", .08, 1.1)]
for path in sys.argv[1:]:
    z = np.load(path)
    pos, area, cover, a_in, wr = z["pos"], z["area"], z["cover"], z["a_in"], z["win_ratio"]
    print(f"== {path}")
    for name, lo, hi in B:
        s = pos & (area >= lo) & (area < hi)
        miss = s & (cover < 0.5)
        n, m = int(s.sum()), int(miss.sum())
        blind = int((miss & (a_in < 0.3)).sum())
        weak = int((miss & (a_in >= 0.3) & (a_in < 0.6)).sum())
        outbid = int((miss & (a_in >= 0.6)).sum())
        med_wr = float(np.median(wr[miss & (a_in >= 0.6)])) if outbid else float("nan")
        print(f"  {name:5s} n {n:4d}  crop misses {m:4d} ({m / max(n, 1):.1%}):  A blind {blind}  weak {weak}  "
              f"seen but outbid {outbid} (median GT-window / best-window mass {med_wr:.2f})")
