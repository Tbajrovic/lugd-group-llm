"""Step 2 of the project: data collection, preparation, analysis and the
first part of the implementation (base recommender, groups, candidate pools,
classical aggregation strategies, evaluation, LLM prompts).

Usage:  python scripts/run_step2.py [--data-dir data] [--groups-per-setting 200] [--quick]
All outputs go to results/ (tables, figures and the inputs for the LLM stage).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import data as D
from src.als import ALS, baseline_rmse
from src.groups import pearson_matrix, make_groups, group_cohesion
from src.aggregators import candidate_pool, normalise_per_member, STRATEGIES
from src.metrics import decoupled, coupled, jaccard
from src.llm import build_prompt

# ---- plotting style (muted, no orange/navy) ----
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MAIN = "#a33a3a"          # single-series colour
STRAT_COL = {"Random": "#9c9c9c", "AVG": "#257de0", "LMS": "#00b894", "EP-FuzzDA": "#6a4ce2", "LLM": "#ec4647"}
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--groups-per-setting", type=int, default=200)
    ap.add_argument("--pool-size", type=int, default=30)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--group-rule", default="all", choices=["any", "all"])
    ap.add_argument("--quick", action="store_true", help="small ALS grid (for testing)")
    args = ap.parse_args()
    T = os.path.join(args.out, "tables"); F = os.path.join(args.out, "figures")
    os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
    t0 = time.time()

    # ------------------------------------------------------------------ 1. load + clean
    ml_dir = D.download_ml1m(args.data_dir)
    raw_r, raw_m, raw_u = D.load_raw(ml_dir)
    raw_stats = {"raw_users": int(raw_u.shape[0]), "raw_movies": int(raw_m.shape[0]),
                 "raw_ratings": int(raw_r.shape[0])}
    ratings, movies, users, log = D.clean(raw_r, raw_m, raw_u)
    save_json({**raw_stats, **log}, os.path.join(T, "cleaning_log.json"))

    # ------------------------------------------------------------------ 2. statistics
    n_u, n_i, n_r = ratings.user_id.nunique(), ratings.item_id.nunique(), len(ratings)
    per_user = ratings.groupby("user_id").size()
    per_item = ratings.groupby("item_id").size()
    dist = ratings.rating.value_counts().sort_index()
    top10 = per_item.sort_values(ascending=False)
    share_top10pct = top10.iloc[: max(1, int(0.1 * len(top10)))].sum() / n_r
    stats = {
        "users": n_u, "movies": n_i, "ratings": n_r,
        "density": n_r / (n_u * n_i),
        "rating_mean": float(ratings.rating.mean()), "rating_std": float(ratings.rating.std()),
        "rating_distribution": {int(k): int(v) for k, v in dist.items()},
        "rating_share": {int(k): float(v / n_r) for k, v in dist.items()},
        "share_4_5": float((ratings.rating >= 4).mean()),
        "ratings_per_user": per_user.describe().to_dict(),
        "ratings_per_movie": per_item.describe().to_dict(),
        "gini_movie_popularity": gini(per_item.values),
        "gini_user_activity": gini(per_user.values),
        "share_ratings_top10pct_movies": float(share_top10pct),
        "time_min": str(ratings.datetime.min()), "time_max": str(ratings.datetime.max()),
        "share_ratings_year_2000": float((ratings.datetime.dt.year == 2000).mean()),
        "movie_year_median": float(movies.year.median()),
        "share_movies_after_1990": float((movies.year >= 1990).mean()),
    }
    # demographics
    ug = users.gender.value_counts(normalize=True).to_dict()
    ua = users.age_group.value_counts(normalize=True).reindex(list(D.AGE_LABELS.values())).to_dict()
    rg = ratings.merge(users[["user_id", "gender"]]).gender.value_counts(normalize=True).to_dict()
    stats["users_gender_share"] = ug
    stats["users_age_share"] = ua
    stats["ratings_gender_share"] = rg
    # mean rating by gender / age
    ru = ratings.merge(users[["user_id", "gender", "age_group"]])
    stats["mean_rating_by_gender"] = ru.groupby("gender").rating.mean().to_dict()
    stats["mean_rating_by_age"] = ru.groupby("age_group").rating.mean().to_dict()
    # genres
    g_movies = movies.explode("genre_list").genre_list.value_counts()
    g_ratings = ratings.merge(movies[["item_id", "genre_list"]]).explode("genre_list").genre_list.value_counts()
    genre_df = pd.DataFrame({"movies": g_movies, "ratings": g_ratings}).fillna(0).astype(int)
    genre_df["share_of_ratings"] = genre_df.ratings / n_r
    genre_df.sort_values("ratings", ascending=False).to_csv(os.path.join(T, "genres.csv"))
    # popularity vs mean rating
    item_mean = ratings.groupby("item_id").rating.mean()
    stats["corr_popularity_meanrating"] = float(np.corrcoef(np.log(per_item), item_mean.loc[per_item.index])[0, 1])
    # user activity vs mean rating
    user_mean = ratings.groupby("user_id").rating.mean()
    stats["corr_activity_meanrating"] = float(np.corrcoef(np.log(per_user), user_mean.loc[per_user.index])[0, 1])
    stats["user_mean_rating_std"] = float(user_mean.std())
    save_json(stats, os.path.join(T, "dataset_stats.json"))

    # ---- figures
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.bar(dist.index, dist.values / n_r * 100, color=MAIN, width=0.6)
    for x, v in zip(dist.index, dist.values / n_r * 100):
        ax.text(x, v + 0.6, f"{v:.1f}%", ha="center", fontsize=8, color=INK)
    ax.set_xlabel("Rating"); ax.set_ylabel("Share of ratings (%)"); ax.grid(axis="x", visible=False)
    ax.set_title("Rating distribution", loc="left", fontsize=10, color=INK)
    fig.savefig(os.path.join(F, "rating_distribution.png")); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(8, 2.9))
    axs[0].hist(per_user.values, bins=np.logspace(np.log10(20), np.log10(per_user.max()), 40), color=MAIN)
    axs[0].set_xscale("log"); axs[0].set_xlabel("Ratings per user (log)"); axs[0].set_ylabel("Users")
    axs[0].set_title("User activity", loc="left", fontsize=10)
    srt = np.sort(per_item.values)[::-1]
    axs[1].plot(np.arange(1, len(srt) + 1) / len(srt) * 100, np.cumsum(srt) / srt.sum() * 100, color=MAIN, lw=2)
    axs[1].plot([0, 100], [0, 100], color=INK2, lw=1, ls="--")
    axs[1].set_xlabel("Movies, most popular first (%)"); axs[1].set_ylabel("Cumulative share of ratings (%)")
    axs[1].set_title("Popularity concentration", loc="left", fontsize=10)
    axs[1].annotate(f"top 10% of movies\n= {share_top10pct*100:.0f}% of ratings", xy=(10, share_top10pct * 100),
                    xytext=(40, 25), fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK2))
    fig.savefig(os.path.join(F, "activity_popularity.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    gs = genre_df.sort_values("share_of_ratings")
    ax.barh(gs.index, gs.share_of_ratings * 100, color=MAIN, height=0.65)
    ax.set_xlabel("Share of ratings with this genre (%)"); ax.grid(axis="y", visible=False)
    ax.set_title("Genres (a movie can have several)", loc="left", fontsize=10)
    fig.savefig(os.path.join(F, "genres.png")); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(8, 2.8), gridspec_kw={"width_ratios": [1, 2.4]})
    axs[0].bar(["Male", "Female"], [ug.get("M", 0) * 100, ug.get("F", 0) * 100], color=MAIN, width=0.55)
    axs[0].set_ylabel("Share of users (%)"); axs[0].set_title("Gender", loc="left", fontsize=10)
    axs[0].grid(axis="x", visible=False)
    axs[1].bar(list(ua.keys()), [v * 100 for v in ua.values()], color=MAIN, width=0.6)
    axs[1].set_title("Age group", loc="left", fontsize=10); axs[1].grid(axis="x", visible=False)
    axs[1].tick_params(axis="x", labelsize=8)
    fig.savefig(os.path.join(F, "demographics.png")); plt.close(fig)

    monthly = ratings.set_index("datetime").resample("MS").size()
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.plot(monthly.index, monthly.values / 1000, color=MAIN, lw=2)
    ax.set_ylabel("Ratings per month (thousands)"); ax.set_title("When the ratings were given", loc="left", fontsize=10)
    fig.savefig(os.path.join(F, "ratings_over_time.png")); plt.close(fig)

    # ------------------------------------------------------------------ 3. split
    train, val, test = D.split_per_user(ratings, val_frac=0.1, test_frac=0.2, seed=42)
    idx = D.Index(ratings)
    n_users, n_items = len(idx.users), len(idx.items)
    tr, va, te = idx.encode(train), idx.encode(val), idx.encode(test)
    split_stats = {name: {"ratings": len(df), "share": len(df) / n_r, "mean_rating": float(df.rating.mean()),
                          "share_4_5": float((df.rating >= 4).mean()),
                          "users": int(df.user_id.nunique()), "movies": int(df.item_id.nunique())}
                   for name, df in [("train", train), ("validation", val), ("test", test)]}
    split_stats["test_movies_unseen_in_train"] = int(len(set(test.item_id) - set(train.item_id)))
    save_json(split_stats, os.path.join(T, "split_stats.json"))

    # ------------------------------------------------------------------ 4. ALS (tuned on validation)
    grid_k = [16, 32] if args.quick else [16, 32, 64]
    grid_l = [0.05, 0.1] if args.quick else [0.05, 0.1, 0.15, 0.2]
    n_iters = 6 if args.quick else 12
    rows = []
    for k in grid_k:
        for lam in grid_l:
            m = ALS(k, lam, n_iters).fit(*tr, n_users, n_items, val=va)
            best = min(m.history, key=lambda h: h[2])
            rows.append({"factors": k, "lambda": lam, "val_rmse": m.history[-1][2],
                         "best_iter": best[0], "best_val_rmse": best[2], "train_rmse": m.history[-1][1]})
            print(f"ALS k={k} lam={lam}: val RMSE {m.history[-1][2]:.4f}")
    tune = pd.DataFrame(rows).sort_values("val_rmse")
    tune.to_csv(os.path.join(T, "als_tuning.csv"), index=False)
    bk, bl = int(tune.iloc[0]["factors"]), float(tune.iloc[0]["lambda"])
    # learning curve of the best config
    m_best = ALS(bk, bl, n_iters).fit(*tr, n_users, n_items, val=va)
    hist = np.array(m_best.history)
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    ax.plot(hist[:, 0], hist[:, 1], color=INK2, lw=2, label="train")
    ax.plot(hist[:, 0], hist[:, 2], color=MAIN, lw=2, label="validation")
    ax.set_xlabel("ALS iteration"); ax.set_ylabel("RMSE"); ax.legend(frameon=False)
    ax.set_title(f"ALS learning curve (k={bk}, λ={bl})", loc="left", fontsize=10)
    fig.savefig(os.path.join(F, "als_learning_curve.png")); plt.close(fig)
    # final model on train + validation, evaluated once on test
    trva = tuple(np.concatenate([a, b]) for a, b in zip(tr, va))
    final = ALS(bk, bl, n_iters).fit(*trva, n_users, n_items)
    als_res = {"factors": bk, "lambda": bl, "iterations": n_iters,
               "test_rmse": final.rmse(*te), "test_mae": final.mae(*te),
               "baselines_test_rmse": baseline_rmse(trva, te)}
    save_json(als_res, os.path.join(T, "als_final.json"))
    print("ALS final:", als_res)

    # ------------------------------------------------------------------ 5. similarities + groups
    pcc, overlap = pearson_matrix(*trva, n_users, n_items, min_overlap=10)
    iu = np.triu_indices(n_users, 1)
    vals = pcc[iu]
    defined = vals[~np.isnan(vals)]
    sim_stats = {"pairs_total": int(vals.size), "pairs_defined": int(defined.size),
                 "share_defined": float(defined.size / vals.size),
                 "pcc_mean": float(defined.mean()), "pcc_median": float(np.median(defined)),
                 "share_ge_0.3": float((defined >= 0.3).mean()), "share_le_0.1": float((defined <= 0.1).mean()),
                 "median_overlap": float(np.median(overlap[iu]))}
    save_json(sim_stats, os.path.join(T, "similarity_stats.json"))
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    ax.hist(defined, bins=60, color=MAIN)
    top = ax.get_ylim()[1]
    for thr, lab, ha in [(0.1, "divergent ≤ 0.1 ", "right"), (0.3, " similar ≥ 0.3", "left")]:
        ax.axvline(thr, color=INK, lw=1, ls="--")
        ax.text(thr, top * 0.97, lab, fontsize=7.5, color=INK, ha=ha, va="top",
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xlabel("Pearson correlation between two users"); ax.set_ylabel("User pairs")
    ax.set_title("User-user similarity", loc="left", fontsize=10)
    fig.savefig(os.path.join(F, "pearson_hist.png")); plt.close(fig)

    # cohesion under both construction rules (the 'any' rule is the one of the
    # reference papers; we compare it with the stricter 'all' rule)
    gsums = []
    for rule in ["any", "all"]:
        gr = make_groups(pcc, n_per_setting=args.groups_per_setting, seed=42, rule=rule)
        for g in gr:
            g["pcc_mean"], g["pcc_min"], g["pcc_defined"] = group_cohesion(pcc, g["members"])
        gs_ = pd.DataFrame(gr).groupby(["type", "size"]).agg(
            groups=("group_id", "count"), pcc_mean=("pcc_mean", "mean"),
            pcc_min=("pcc_min", "mean"), pairs_defined=("pcc_defined", "mean"))
        gs_["rule"] = rule
        gsums.append(gs_)
        if rule == args.group_rule:
            groups = gr
    gsum = pd.concat(gsums)
    gsum.round(3).to_csv(os.path.join(T, "group_stats.csv"))
    print(gsum.round(3))
    with open(os.path.join(args.out, "groups.json"), "w") as f:
        json.dump([{**g, "members_raw_id": [int(idx.users[u]) for u in g["members"]]} for g in groups], f)

    # ------------------------------------------------------------------ 6. candidate pools
    pred = np.vstack([final.predict_user(u) for u in range(n_users)]).astype(np.float32)
    seen = np.zeros((n_users, n_items), dtype=bool)
    seen[trva[0], trva[1]] = True
    item_cnt = np.bincount(trva[1], minlength=n_items)
    eligible = item_cnt >= 20
    test_pos = [set() for _ in range(n_users)]
    for u, i, r in zip(*te):
        if r >= 4:
            test_pos[u].add(int(i))
    meta = movies.set_index("item_id").loc[idx.items].reset_index()

    rows, pool_rows, llm_inputs = [], [], []
    for g in groups:
        mem = g["members"]
        pool = candidate_pool(pred, seen, mem, eligible, args.pool_size)
        R = pred[np.ix_(mem, pool)]
        rel = normalise_per_member(R)
        tp = [test_pos[u] for u in mem]
        pool_set = set(map(int, pool))
        pool_rows.append({"group_id": g["group_id"], "type": g["type"], "size": g["size"],
                          "pool_size": len(pool),
                          "pool_mean_popularity": float(item_cnt[pool].mean()),
                          "members_with_test_pos_in_pool": float(np.mean([len(s & pool_set) > 0 for s in tp])),
                          "test_pos_in_pool_per_member": float(np.mean([len(s & pool_set) for s in tp])),
                          "pred_mean": float(R.mean()), "pred_spread": float((R.max(1) - R.min(1)).mean())})
        lists = {}
        for name, fn in STRATEGIES.items():
            L = fn(rel, args.k)
            lists[name] = L
            res = {"group_id": g["group_id"], "type": g["type"], "size": g["size"], "strategy": name}
            res.update(decoupled(rel, L, args.k)); res.update(coupled(tp, pool, L, args.k))
            rows.append(res)
        llm_inputs.append({"group_id": g["group_id"], "type": g["type"], "size": g["size"],
                           "members": [int(idx.users[u]) for u in mem],
                           "pool_item_ids": [int(idx.items[c]) for c in pool],
                           "pred": np.round(R, 2).tolist(),
                           "classical_lists": {k_: [int(c) for c in v] for k_, v in lists.items()},
                           "overlap": {f"{a}|{b}": jaccard(lists[a], lists[b])
                                       for a in lists for b in lists if a < b}})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(T, "classical_results_per_group.csv"), index=False)
    pdf = pd.DataFrame(pool_rows)
    pdf.to_csv(os.path.join(T, "pool_stats_per_group.csv"), index=False)
    pool_summary = pdf.groupby(["type", "size"]).mean(numeric_only=True).drop(columns="group_id")
    pool_summary.to_csv(os.path.join(T, "pool_stats.csv"))
    save_json({"catalogue_mean_popularity": float(item_cnt.mean()),
               "eligible_movies": int(eligible.sum()),
               "eligible_mean_popularity": float(item_cnt[eligible].mean()),
               "pool_mean_popularity": float(pdf.pool_mean_popularity.mean()),
               "members_with_test_pos_in_pool": float(pdf.members_with_test_pos_in_pool.mean())},
              os.path.join(T, "pool_overview.json"))
    with open(os.path.join(args.out, "llm_inputs.json"), "w") as f:
        json.dump(llm_inputs, f)
    meta[["item_id", "clean_title", "year", "genres"]].to_csv(os.path.join(args.out, "movies_clean.csv"), index=False)

    metric_cols = ["nDCG_mean", "nDCG_min", "nDCG_minmax", "AR_mean", "AR_min", "zRecall",
                   "P_mean", "cnDCG_mean", "member_hit"]
    summ = res.groupby(["type", "size", "strategy"])[metric_cols].mean().round(3)
    summ.to_csv(os.path.join(T, "classical_results_summary.csv"))
    overall = res.groupby("strategy")[metric_cols].mean().round(3)
    overall.to_csv(os.path.join(T, "classical_results_overall.csv"))
    print(overall)
    ov = pd.DataFrame([{**{"type": x["type"], "size": x["size"]}, **x["overlap"]} for x in llm_inputs])
    ov.groupby(["type", "size"]).mean().round(3).to_csv(os.path.join(T, "list_overlap.csv"))

    # figure: fairness (nDCG min/max) and minimum nDCG by setting
    fig, axs = plt.subplots(1, 3, figsize=(9.5, 2.9), sharey=True)
    for ax, gtype in zip(axs, ["random", "similar", "divergent"]):
        sub = summ.loc[gtype]
        for name in STRATEGIES:
            y = [sub.loc[(s, name), "nDCG_min"] for s in (2, 4, 8)]
            ax.plot([2, 4, 8], y, marker="o", ms=5, lw=2, color=STRAT_COL[name], label=name)
        ax.set_xticks([2, 4, 8]); ax.set_xlabel("Group size"); ax.set_title(gtype.capitalize(), loc="left", fontsize=10)
    axs[0].set_ylabel("nDCG@10 of least served member")
    axs[0].legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(F, "classical_ndcg_min.png")); plt.close(fig)

    # example prompts (one size-4 divergent group)
    ex = next(x for x in llm_inputs if x["type"] == "divergent" and x["size"] == 4)
    mm = meta.set_index("item_id").loc[ex["pool_item_ids"]].reset_index().to_dict("records")
    for cond in ["anon", "titles"]:
        msgs = build_prompt(np.array(ex["pred"]), cond, mm, args.k)
        txt = "\n\n".join(f"[{m_['role']}]\n{m_['content']}" for m_ in msgs)
        with open(os.path.join(args.out, f"example_prompt_{cond}.txt"), "w") as f:
            f.write(txt)
    # prompt length per group size
    plen = {}
    for s in (2, 4, 8):
        exs = next(x for x in llm_inputs if x["size"] == s)
        mm = meta.set_index("item_id").loc[exs["pool_item_ids"]].reset_index().to_dict("records")
        plen[s] = {c: len("".join(m_["content"] for m_ in build_prompt(np.array(exs["pred"]), c, mm))) // 4
                   for c in ["anon", "titles"]}
        plen[s]["ratings_in_prompt"] = s * args.pool_size
    save_json(plen, os.path.join(T, "prompt_length_tokens_approx.json"))
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
