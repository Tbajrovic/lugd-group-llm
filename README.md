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
  run_llm_pilot.py  first command-line version of the LLM pilot
  pilot_core.py     prompts (one movie per line), batched generation, scoring, tests
  score_llm_answers.py  re-scores the saved LLM answers, no GPU needed
notebooks/
  step2_data_and_baselines.ipynb   step 2 in Colab with outputs
  lugd_llm_pilot_qwen.ipynb        LLM pilot and prompt layout test, 45 groups
  lugd_llm_main_run.ipynb          LLM main run, 450 groups, 900 answers
results/          tables, figures, groups and LLM inputs from step 2
  llm_pilot/      raw answers, tables and figures of the pilot
  llm_main/       raw answers, tables and figures of the main run
```

## Running

```bash
pip install -r requirements.txt
python scripts/run_step2.py --groups-per-setting 200      # downloads ML-1M automatically
python scripts/score_llm_answers.py                       # re-scores the saved LLM answers
```

To ask the model again, open `notebooks/lugd_llm_main_run.ipynb` in Google Colab with a T4 GPU.

All random steps use seed 42, so the split, the groups and the pools are reproducible.
The LLM answers can differ slightly between runs, so the raw answers are stored in the repository.

## Results

Mean over 450 groups (50 per group type and size). FirstK takes the first 10 movies of
the candidate pool. The LLM is Qwen 2.5 7B Instruct in 4-bit with greedy decoding.

| Strategy | nDCG@10, average member | nDCG@10, worst-off member | Min/max | Coupled nDCG |
|---|---|---|---|---|
| Random | 0.698 | 0.600 | 0.770 | 0.093 |
| FirstK | 0.842 | 0.775 | 0.862 | 0.109 |
| Average | 0.923 | 0.850 | 0.882 | 0.111 |
| Least Misery | 0.907 | 0.855 | 0.901 | 0.109 |
| EP-FuzzDA | 0.918 | 0.859 | 0.896 | 0.111 |
| LLM, anonymous IDs | 0.835 | 0.742 | 0.824 | 0.104 |
| LLM, real titles | 0.850 | 0.757 | 0.829 | 0.116 |

All 900 answers were valid. In the pilot, listing one movie per line instead of a wide
ratings table raised the LLM's nDCG@10 from 0.720 to 0.849 (anonymous IDs) and from
0.773 to 0.856 (titles).

## Data

MovieLens 1M (GroupLens, https://grouplens.org/datasets/movielens/1m/). The dataset is
downloaded by the script and is not stored in this repository, because the GroupLens
licence does not allow redistribution.
