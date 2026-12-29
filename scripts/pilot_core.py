"""LLM-as-aggregator pilot for the LUGD group recommendation project.

Uses the project's own code from the repository (src/llm.py, src/metrics.py,
src/aggregators.py, src/data.py) and adds what the pilot needs on top:

  * a deterministic sample of groups (first n per group type x size, as in
    scripts/run_llm_pilot.py),
  * batched generation with a local Qwen 2.5 model, with a checkpoint file so
    a Colab disconnect does not lose finished answers,
  * scoring of the LLM lists with the same decoupled metrics as the classical
    strategies, on the same groups, plus the coupled metrics when MovieLens 1M
    is available,
  * error analysis: invalid answers by type, position bias (does the model just
    copy the first IDs of the table?), list overlap with each classical rule,
    and the popularity of the picked movies in the two prompt conditions.

Nothing here changes the repository code. Import after adding the repository
root to sys.path.
"""
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

from src.llm import build_prompt, parse_response
from src.aggregators import normalise_per_member
from src.metrics import decoupled, coupled, jaccard

CLASSICAL = ["Random", "AVG", "LMS", "EP-FuzzDA"]


# --------------------------------------------------------------------------- inputs
def load_inputs(results_dir):
    """Reads llm_inputs.json and movies_clean.csv written by scripts/run_step2.py."""
    with open(os.path.join(results_dir, "llm_inputs.json")) as f:
        inputs = json.load(f)
    movies = pd.read_csv(os.path.join(results_dir, "movies_clean.csv")).set_index("item_id")
    return inputs, movies


def sample_groups(inputs, n_per_setting=5, types=None, sizes=None):
    """First n groups of every (type, size) setting, in file order.

    Same rule as scripts/run_llm_pilot.py, so the pilot sample is reproducible
    and the same groups can be reused later in the full run.
    """
    df = pd.DataFrame(inputs)
    if types:
        df = df[df["type"].isin(types)]
    if sizes:
        df = df[df["size"].isin(sizes)]
    return df.groupby(["type", "size"], sort=False).head(n_per_setting).to_dict("records")


def build_prompt_rows(pred, meta, titles, k=10):
    """Same information and same instructions as src.llm.build_prompt, but with one
    line per movie and every rating labelled with its member, instead of a wide
    table with 30 columns. Only the layout differs, so it can be compared directly."""
    n, m = pred.shape
    lines = []
    for j in range(m):
        name = f"M{j + 1:02d}"
        if titles:
            mv = meta[j]
            name += f": {mv['clean_title']} ({mv['year']}) - {mv['genres'].replace('|', ', ')}"
        lines.append(name + " | " + ", ".join(f"User {u + 1}: {pred[u, j]:.1f}" for u in range(n)))
    base = build_prompt(pred, "anon", None, k)
    text = base[1]["content"]
    start = text.index("Predicted ratings (rows")
    end = text.index("\n\nChoose exactly")
    text = (text[:start] + "Predicted ratings (one line per movie):\n" + "\n".join(lines) + text[end:])
    return [base[0], {"role": "user", "content": text}]


def build_jobs(sample, movies, conditions=("anon", "titles"), k=10):
    """One job per (group, prompt condition). job_id is stable across runs."""
    jobs = []
    for g in sample:
        meta = movies.loc[g["pool_item_ids"]].reset_index().to_dict("records")
        pred = np.array(g["pred"])
        for cond in conditions:
            if cond.endswith("_rows"):
                msgs = build_prompt_rows(pred, meta, cond.startswith("titles"), k)
            else:
                msgs = build_prompt(pred, cond, meta, k)
            jobs.append({"job_id": f"g{g['group_id']}_{cond}", "group": g, "condition": cond,
                         "messages": msgs})
    return jobs


def prompt_text(messages):
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)


# --------------------------------------------------------------------------- model
class HFGenerator:
    """Local Hugging Face chat model, loaded once, batched greedy decoding."""

    def __init__(self, model_name="Qwen/Qwen2.5-7B-Instruct", load_in_4bit=True,
                 max_new_tokens=300):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"              # needed for batched generation
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kwargs = {"device_map": "auto"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16)
        else:
            import transformers
            dtype_arg = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
            kwargs[dtype_arg] = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.model.eval()

    def n_tokens(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return len(self.tok(text)["input_ids"])

    def __call__(self, messages_batch):
        torch = self.torch
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in messages_batch]
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None,     # greedy, silences sampling warnings
                repetition_penalty=1.0,       # Qwen's default is 1.05, which would push down repeated IDs
                pad_token_id=self.tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        return [self.tok.decode(row, skip_special_tokens=True).strip() for row in new]


# --------------------------------------------------------------------------- running
def _read_checkpoint(path):
    done = {}
    if path and os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:     # line cut off by a disconnect: ask again
                        continue
                    done[rec["job_id"]] = rec
    return done


def _prompt_hash(messages):
    return hashlib.md5(json.dumps(messages).encode("utf-8")).hexdigest()[:10]


def make_batches(todo, batch_size, n_tokens=None, budget=1.4e7):
    """Batches of similar prompt length. Attention memory grows with
    batch size x length^2, so long prompts get smaller batches (fits a T4)."""
    if n_tokens is None:
        return [todo[b:b + batch_size] for b in range(0, len(todo), batch_size)]
    sized = sorted(((n_tokens(j["messages"]), i) for i, j in enumerate(todo)))
    batches, cur = [], []
    for length, i in sized:                          # ascending: length = longest in the batch
        if cur and (len(cur) >= batch_size or (len(cur) + 1) * length ** 2 > budget):
            batches.append(cur)
            cur = []
        cur.append(todo[i])
    return batches + ([cur] if cur else [])


def run_jobs(jobs, generate, checkpoint_path, batch_size=8, model_name="", log=print):
    """Runs every job that is not in the checkpoint yet and appends each answer
    to the checkpoint (JSON lines) right after its batch finishes.

    Returns {job_id: record}. Run it again after a disconnect and it continues
    where it stopped. Answers given to a different prompt text (for example after
    editing the prompt) are ignored and asked again.
    """
    hashes = {j["job_id"]: _prompt_hash(j["messages"]) for j in jobs}
    done = {i: rec for i, rec in _read_checkpoint(checkpoint_path).items()
            if rec.get("prompt_hash") == hashes.get(i)}
    todo = [j for j in jobs if j["job_id"] not in done]
    log(f"{len(done)} answers already in the checkpoint, {len(todo)} to run.")
    t_start = time.time()
    n_done = 0
    for batch in make_batches(todo, batch_size, getattr(generate, "n_tokens", None)):
        t0 = time.time()
        try:
            texts = generate([j["messages"] for j in batch])
        except Exception as e:                       # e.g. CUDA out of memory: retry one by one
            if len(batch) == 1:
                raise
            log(f"Batch failed ({type(e).__name__}: {str(e)[:120]}), retrying one prompt at a time.")
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            texts = [generate([j["messages"]])[0] for j in batch]
        sec = (time.time() - t0) / len(batch)
        with open(checkpoint_path, "a") as f:
            if n_done == 0 and f.tell() > 0:
                f.write("\n")                        # in case the last line was cut off
            for j, text in zip(batch, texts):
                rec = {"job_id": j["job_id"], "group_id": j["group"]["group_id"],
                       "condition": j["condition"], "model": model_name, "raw": text,
                       "prompt_hash": hashes[j["job_id"]],
                       "seconds": round(sec, 2)}
                f.write(json.dumps(rec) + "\n")
                done[j["job_id"]] = rec
        n_done += len(batch)
        elapsed = time.time() - t_start
        log(f"{n_done}/{len(todo)} done, {elapsed / 60:.1f} min so far, "
            f"about {elapsed / n_done * (len(todo) - n_done) / 60:.1f} min left")
    return done


# --------------------------------------------------------------------------- coupled data
def get_ml1m_zip(data_dir, extra_zip=None):
    """Makes sure data_dir/ml-1m.zip exists: a copy the user uploaded (extra_zip)
    first, otherwise a download."""
    import shutil
    zip_path = os.path.join(data_dir, "ml-1m.zip")
    if os.path.exists(zip_path) or os.path.exists(os.path.join(data_dir, "ml-1m", "ratings.dat")):
        return
    os.makedirs(data_dir, exist_ok=True)
    if extra_zip and os.path.exists(extra_zip):
        shutil.copy(extra_zip, zip_path)
        return
    import requests
    from src.data import ML1M_URL
    resp = requests.get(ML1M_URL, timeout=120)
    resp.raise_for_status()
    with open(zip_path, "wb") as f:
        f.write(resp.content)


def load_coupled_data(ml1m_dir_parent="data", extra_zip=None):
    """Recreates the per-user split of scripts/run_step2.py (same cleaning, seed 42)
    and returns
      test_pos: {raw user id -> set of raw item ids rated 4-5 in the test set}
      popularity: {raw item id -> number of train+validation ratings}
    Needs internet access to GroupLens the first time (about 6 MB).
    """
    from src import data as D
    get_ml1m_zip(ml1m_dir_parent, extra_zip)
    ml_dir = D.download_ml1m(ml1m_dir_parent)
    ratings, movies, users = D.load_raw(ml_dir)
    ratings, movies, users, _ = D.clean(ratings, movies, users, verbose=False)
    train, val, test = D.split_per_user(ratings, val_frac=0.1, test_frac=0.2, seed=42)
    pos = test[test["rating"] >= 4]
    test_pos = {int(u): set(map(int, s)) for u, s in pos.groupby("user_id")["item_id"]}
    trva = pd.concat([train, val])
    popularity = trva.groupby("item_id").size().astype(int).to_dict()
    return test_pos, popularity


def check_coupled_reproduction(sample, test_pos, classical_per_group_csv, k=10):
    """Recomputes the coupled metrics of the classical lists on the sampled groups
    and compares them with results/tables/classical_results_per_group.csv. A
    maximum difference near 0 means the test split was rebuilt exactly."""
    stored = pd.read_csv(classical_per_group_csv).set_index(["group_id", "strategy"])
    diffs = []
    for g in sample:
        tp = [test_pos.get(int(u), set()) for u in g["members"]]
        for name in CLASSICAL:
            c = coupled(tp, np.array(g["pool_item_ids"]), g["classical_lists"][name], k)
            s = stored.loc[(g["group_id"], name)]
            diffs.append(max(abs(c[m] - s[m]) for m in ["P_mean", "cnDCG_mean", "member_hit"]))
    return float(np.max(diffs)) if diffs else float("nan")


# --------------------------------------------------------------------------- scoring
def _list_stats(g, L, k, test_pos=None, popularity=None):
    pred = np.array(g["pred"])
    rel = normalise_per_member(pred)
    row = {}
    if len(L):
        row.update(decoupled(rel, L, k))
        for m in ("AR_mean", "AR_min"):                        # missing movies count as 0
            row[m] *= min(len(L), k) / k
        if test_pos is not None:
            tp = [test_pos.get(int(u), set()) for u in g["members"]]
            row.update(coupled(tp, np.array(g["pool_item_ids"]), L, k))
        if popularity is not None:
            pool = g["pool_item_ids"]
            row["pop_list"] = float(np.mean([popularity.get(int(pool[c]), 0) for c in L]))
            row["pop_pool"] = float(np.mean([popularity.get(int(i), 0) for i in pool]))
            row["pop_ratio"] = row["pop_list"] / max(row["pop_pool"], 1e-9)
        row["mean_position"] = float(np.mean(L)) + 1           # 1 = M01
        row["share_in_first_k_ids"] = len(set(L) & set(range(k))) / k
        # share of neighbouring list entries with neighbouring IDs (M05 -> M06 or M04):
        # high values mean the model is counting IDs instead of ranking movies
        steps = [abs(b - a) == 1 for a, b in zip(L, list(L)[1:])]
        row["neighbour_steps"] = float(np.mean(steps)) if steps else np.nan
        pct = pred.mean(axis=0).argsort().argsort() / (pred.shape[1] - 1)
        row["mean_rating_rank"] = float(np.mean(pct[list(L)]))     # 1 = best rated, 0.5 = random
    return row


def safe_parse(raw, n_cand, k):
    """parse_response, but an answer like {"ranking": null} counts as a JSON error
    instead of stopping the whole scoring."""
    try:
        return parse_response(raw, n_cand, k)
    except (TypeError, AttributeError):
        return [], "", {"json_error": True, "out_of_pool": 0, "duplicates": 0, "wrong_length": True}


def score_llm(jobs, answers, k=10, test_pos=None, popularity=None):
    rows = []
    for j in jobs:
        rec = answers.get(j["job_id"])
        if rec is None:
            continue
        g = j["group"]
        n_cand = len(g["pool_item_ids"])
        ranking, expl, flags = safe_parse(rec["raw"], n_cand, k)
        valid = not (flags["json_error"] or flags["out_of_pool"] or flags["duplicates"]
                     or flags["wrong_length"])
        row = {"job_id": j["job_id"], "group_id": g["group_id"], "type": g["type"],
               "size": g["size"], "condition": j["condition"], "strategy": f"LLM-{j['condition']}",
               "valid": valid, **flags, "list_length": len(ranking), "ranking": ranking,
               "explanation": expl, "raw": rec["raw"], "seconds": rec.get("seconds")}
        row.update(_list_stats(g, ranking, k, test_pos, popularity))
        for name in CLASSICAL:
            row[f"jaccard_{name}"] = jaccard(ranking, g["classical_lists"][name]) if ranking else np.nan
        row["jaccard_FirstK"] = jaccard(ranking, list(range(k))) if ranking else np.nan
        sims = {n: row[f"jaccard_{n}"] for n in ["AVG", "LMS", "EP-FuzzDA"]}
        if ranking:
            best = max(sims.values())
            top = [n for n, v in sims.items() if np.isclose(v, best)]
            row["closest_rule"] = top[0] if len(top) == 1 else "tie"
        else:
            row["closest_rule"] = None
        rows.append(row)
    return pd.DataFrame(rows)


def score_classical(sample, k=10, test_pos=None, popularity=None):
    """Classical strategies on the same sampled groups, plus 'FirstK': the first
    k candidates in pool order (each member's own favourites, taken in turns),
    which shows what an LLM that just copies the top of the table would get."""
    rows = []
    for g in sample:
        lists = dict(g["classical_lists"])
        lists["FirstK"] = list(range(k))
        for name, L in lists.items():
            row = {"group_id": g["group_id"], "type": g["type"], "size": g["size"],
                   "strategy": name, "valid": True}
            row.update(_list_stats(g, L, k, test_pos, popularity))
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- summaries
METRICS_DEC = ["nDCG_mean", "nDCG_min", "nDCG_minmax", "AR_mean", "AR_min", "zRecall"]
METRICS_COUP = ["P_mean", "cnDCG_mean", "cnDCG_min", "member_hit"]


def validity_table(llm_df):
    t = llm_df.groupby(["condition", "size"]).agg(
        answers=("valid", "size"), valid_share=("valid", "mean"),
        json_error=("json_error", "mean"), wrong_length=("wrong_length", "mean"),
        out_of_pool_ids=("out_of_pool", "sum"), duplicate_ids=("duplicates", "sum"),
        mean_list_length=("list_length", "mean"), sec_per_answer=("seconds", "mean"))
    total = llm_df.groupby("condition").agg(
        answers=("valid", "size"), valid_share=("valid", "mean"),
        json_error=("json_error", "mean"), wrong_length=("wrong_length", "mean"),
        out_of_pool_ids=("out_of_pool", "sum"), duplicate_ids=("duplicates", "sum"),
        mean_list_length=("list_length", "mean"), sec_per_answer=("seconds", "mean"))
    total["size"] = "all"
    total = total.reset_index().set_index(["condition", "size"])
    return pd.concat([t, total]).round(3)


def comparison_table(llm_df, classical_df, by=("size",), valid_only=False):
    """Mean metrics per strategy. With valid_only=True, only the groups where the
    LLM answer was fully valid in every prompt condition are kept, so all rows are
    means over the same groups."""
    if valid_only:
        ok = llm_df.groupby("group_id")["valid"].all()
        llm_df = llm_df[llm_df["group_id"].isin(ok[ok].index)]
        classical_df = classical_df[classical_df["group_id"].isin(llm_df["group_id"])]
    metrics = [m for m in METRICS_DEC + METRICS_COUP + ["pop_ratio", "share_in_first_k_ids"]
               if m in llm_df.columns or m in classical_df.columns]
    both = pd.concat([classical_df, llm_df[[c for c in classical_df.columns if c in llm_df.columns]]],
                     ignore_index=True)
    order = ["Random", "FirstK", "AVG", "LMS", "EP-FuzzDA", "LLM-anon", "LLM-titles",
             "LLM-anon_rows", "LLM-titles_rows"]
    t = both.groupby(["strategy", *by])[[m for m in metrics if m in both.columns]].mean()
    t = t.reindex([s for s in order if s in t.index.get_level_values(0)], level=0)
    return t.round(3)


def similarity_table(llm_df):
    cols = [f"jaccard_{n}" for n in CLASSICAL + ["FirstK"]]
    t = llm_df.groupby(["condition", "size"])[cols].mean()
    share = (llm_df.groupby(["condition", "size"])["closest_rule"]
             .value_counts(normalize=True).unstack(fill_value=0).add_prefix("closest_"))
    return t.join(share).round(3)


def paired_vs(llm_df, classical_df, metric="nDCG_min", baseline="EP-FuzzDA"):
    """Paired difference LLM - baseline on the same groups, with a Wilcoxon test.
    With 5 groups per setting this is only a first indication."""
    from scipy.stats import wilcoxon
    base = classical_df[classical_df.strategy == baseline].set_index("group_id")[metric]
    rows = []
    for cond, d in llm_df.groupby("condition"):
        d = d.dropna(subset=[metric]).set_index("group_id")
        diff = (d[metric] - base.loc[d.index]).dropna()
        p = wilcoxon(diff).pvalue if (len(diff) > 5 and np.any(diff != 0)) else np.nan
        rows.append({"condition": cond, "baseline": baseline, "metric": metric, "groups": len(diff),
                     "mean_diff": diff.mean(), "llm_better_share": float((diff > 0).mean()),
                     "wilcoxon_p": p})
    return pd.DataFrame(rows).round(4)


def paired_layouts(llm_df, metrics=("nDCG_mean", "nDCG_min", "nDCG_minmax")):
    """Rows layout minus table layout on the same groups (ablation of the prompt layout)."""
    from scipy.stats import wilcoxon
    rows = []
    for base in ("anon", "titles"):
        for metric in metrics:
            t = llm_df.pivot(index="group_id", columns="condition", values=metric)
            if base not in t or f"{base}_rows" not in t:
                continue
            diff = (t[f"{base}_rows"] - t[base]).dropna()
            p = wilcoxon(diff).pvalue if (len(diff) > 5 and np.any(diff != 0)) else np.nan
            rows.append({"version": base, "metric": metric, "table": t[base].mean(),
                         "rows": t[f"{base}_rows"].mean(), "mean_diff": diff.mean(),
                         "rows_better_share": float((diff > 0).mean()), "wilcoxon_p": p})
    return pd.DataFrame(rows).round(4)


def paired_tests(both, comparisons, metrics=("nDCG_mean", "nDCG_min", "nDCG_minmax"), by_size=True):
    """Paired Wilcoxon tests A - B on the same groups, over all groups and per size,
    with Holm correction over the whole table."""
    from scipy.stats import wilcoxon
    rows = []
    parts = [("all", both)] + ([(s, d) for s, d in both.groupby("size")] if by_size else [])
    for size, d in parts:
        for metric in metrics:
            if metric not in d:
                continue
            t = d.pivot(index="group_id", columns="strategy", values=metric)
            for a, b in comparisons:
                diff = (t[a] - t[b]).dropna()
                p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                rows.append({"size": size, "metric": metric, "A": a, "B": b, "groups": len(diff),
                             "mean_A": t[a].mean(), "mean_B": t[b].mean(), "mean_diff": diff.mean(),
                             "A_better_share": float((diff > 0).mean()), "p": p})
    out = pd.DataFrame(rows)
    order = np.argsort(out["p"].to_numpy())
    m, adj, running = len(out), np.empty(len(out)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * out["p"].iloc[i]))
        adj[i] = running
    out["p_holm"] = adj
    return out.round({"mean_A": 4, "mean_B": 4, "mean_diff": 4, "A_better_share": 3})
