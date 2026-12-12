"""LLM aggregator pilot (run in Colab with a GPU).

Reads results/llm_inputs.json from run_step2.py, sends a sample of groups to a
local open model in both prompt conditions, parses and validates the answers
and scores them with the same metrics as the classical strategies.

Usage: python scripts/run_llm_pilot.py --n-per-setting 5 --model Qwen/Qwen2.5-7B-Instruct
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.llm import build_prompt, parse_response, run_hf_pipeline
from src.aggregators import normalise_per_member
from src.metrics import decoupled, jaccard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n-per-setting", type=int, default=5)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    inputs = json.load(open(os.path.join(args.results, "llm_inputs.json")))
    movies = pd.read_csv(os.path.join(args.results, "movies_clean.csv")).set_index("item_id")
    df = pd.DataFrame(inputs)
    sample = df.groupby(["type", "size"]).head(args.n_per_setting).to_dict("records")

    jobs = []
    for g in sample:
        meta = movies.loc[g["pool_item_ids"]].reset_index().to_dict("records")
        for cond in ["anon", "titles"]:
            jobs.append((g, cond, build_prompt(np.array(g["pred"]), cond, meta, args.k)))
    outputs = run_hf_pipeline([j[2] for j in jobs], args.model)

    rows = []
    for (g, cond, _), text in zip(jobs, outputs):
        pred = np.array(g["pred"])
        rel = normalise_per_member(pred)
        ranking, expl, flags = parse_response(text, pred.shape[1], args.k)
        row = {"group_id": g["group_id"], "type": g["type"], "size": g["size"], "condition": cond,
               "valid": not (flags["json_error"] or flags["out_of_pool"] or flags["duplicates"]
                             or flags["wrong_length"]), **flags, "explanation": expl, "raw": text}
        if ranking:
            row.update(decoupled(rel, ranking, args.k))
            for name, L in g["classical_lists"].items():
                row[f"jaccard_{name}"] = jaccard(ranking, L)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.results, "tables", "llm_pilot_results.csv"), index=False)
    cols = ["valid", "nDCG_mean", "nDCG_min", "nDCG_minmax", "zRecall",
            "jaccard_AVG", "jaccard_LMS", "jaccard_EP-FuzzDA", "jaccard_Random"]
    print(out.groupby(["condition", "size"])[cols].mean().round(3))


if __name__ == "__main__":
    main()
