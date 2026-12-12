"""Paired comparison of the classical strategies on the same groups.

For every (group type, size) we test whether EP-FuzzDA and Least Misery
differ from Average on the least-served member's nDCG@10 and on mean nDCG@10,
with a Wilcoxon signed-rank test (each group is one paired observation).
"""
import os
import sys

import pandas as pd
from scipy.stats import wilcoxon

res_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
df = pd.read_csv(os.path.join(res_dir, "tables", "classical_results_per_group.csv"))
rows = []
for (t, s), sub in df.groupby(["type", "size"]):
    piv = {m: sub.pivot(index="group_id", columns="strategy", values=m) for m in ["nDCG_min", "nDCG_mean"]}
    for other in ["EP-FuzzDA", "LMS"]:
        r = {"type": t, "size": s, "vs_AVG": other}
        for m, p in piv.items():
            d = p[other] - p["AVG"]
            r[f"{m}_diff"] = round(d.mean(), 4)
            r[f"{m}_p"] = wilcoxon(p[other], p["AVG"]).pvalue if (d != 0).any() else 1.0
        rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(res_dir, "tables", "paired_tests_vs_avg.csv"), index=False)
pd.set_option("display.width", 200)
print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
