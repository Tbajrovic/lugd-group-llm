# Group recommendation: aggregation strategies vs. LLM as aggregator

Course project for *Learning from User-Generated Data* (2026/27) — Tarik Bajrović, Irfan Hadžić.

We compare classical group aggregation strategies (Average, Least Misery and the
fairness-aware EP-FuzzDA of Malecek & Peška, 2021) with a large language model used
as the aggregator, on synthetic groups built from real MovieLens 1M users.

## Structure

```
src/
  data.py         download, cleaning, title normalisation, per-user train/val/test split
  als.py          explicit-feedback matrix factorisation trained with ALS (ALS-WR)
  groups.py       user-user Pearson similarity, random / similar / divergent groups
  aggregators.py  candidate pools, Random, Average, Least Misery, EP-FuzzDA
  metrics.py      decoupled (nDCG, AR, min, min/max, zRecall) and coupled metrics
  llm.py          prompt construction (anonymous IDs or real titles), parsing, validation
scripts/
  run_step2.py      data preparation, statistics, ALS, groups, pools, classical baselines
  run_llm_pilot.py  LLM pilot on a sample of groups (GPU / Colab)
notebooks/
  step2_data_and_baselines.ipynb   runs everything in Colab and shows the outputs
results/          tables, figures, groups and LLM inputs produced by the scripts
```

## Running

```bash
pip install -r requirements.txt
python scripts/run_step2.py --groups-per-setting 200      # downloads ML-1M automatically
python scripts/run_llm_pilot.py --n-per-setting 5         # needs a GPU + transformers, bitsandbytes
```

All random steps use seed 42, so the split, the groups and the pools are reproducible.

## Data

MovieLens 1M (GroupLens, https://grouplens.org/datasets/movielens/1m/). The dataset is
downloaded by the script and is not stored in this repository, because the GroupLens
licence does not allow redistribution.
