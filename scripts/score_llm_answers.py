"""Re-scores the saved answers of the LLM main run. Needs no GPU and no model.

Reads results/llm_main/llm_raw_*.jsonl, scores the lists with the same metrics
as the classical strategies on the same 450 groups, and runs two checks:
  1. the results without the 45 pilot groups, on which the prompt layout was chosen;
  2. the classical rules when they get the ratings rounded to one decimal, as
     the LLM saw them in the prompt.

Usage: python scripts/score_llm_answers.py       (downloads MovieLens 1M if needed)
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
import pilot_core as P
from src.aggregators import STRATEGIES, normalise_per_member

METRICS = ["nDCG_mean", "nDCG_min", "nDCG_minmax"]
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(RESULTS, "llm_main", "tables")


def main():
    inputs, movies = P.load_inputs(RESULTS)
    sample = P.sample_groups(inputs, 50)
    pilot = {g["group_id"] for g in P.sample_groups(inputs, 5)}
    jobs = P.build_jobs(sample, movies, ("anon_rows", "titles_rows"))
    answers = P._read_checkpoint(os.path.join(RESULTS, "llm_main", "llm_raw_Qwen2.5-7B-Instruct.jsonl"))
    answers = {i: a for i, a in answers.items() if i in {j["job_id"] for j in jobs}}
    try:
        test_pos, popularity = P.load_coupled_data(os.path.join(ROOT, "data"))
    except Exception as e:
        print("MovieLens 1M not available, only decoupled metrics:", e)
        test_pos = popularity = None
    both = pd.concat([P.score_classical(sample, 10, test_pos, popularity),
                      P.score_llm(jobs, answers, 10, test_pos, popularity)])
    cols = [m for m in P.METRICS_DEC + P.METRICS_COUP if m in both]
    print("All 450 groups")
    print(both.groupby("strategy")[cols].mean().round(3).to_string())

    without = both[~both["group_id"].isin(pilot)].groupby("strategy")[METRICS].mean().round(3)
    print("\nWithout the 45 pilot groups")
    print(without.to_string())
    without.to_csv(os.path.join(OUT, "check_without_pilot_groups.csv"))

    rows = []
    for g in sample:
        rel = normalise_per_member(np.round(np.array(g["pred"]), 1))
        for name, rule in STRATEGIES.items():
            if name != "Random":
                rows.append({"strategy": name, **P._list_stats(g, rule(rel), 10)})
    rounded = pd.DataFrame(rows).groupby("strategy")[METRICS].mean().round(3)
    print("\nClassical rules with ratings rounded to one decimal")
    print(rounded.to_string())
    rounded.to_csv(os.path.join(OUT, "check_rules_with_rounded_ratings.csv"))


if __name__ == "__main__":
    main()
