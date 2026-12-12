"""Per-member relevance and fairness metrics for a group list.

Decoupled evaluation: the (normalised) predicted relevance is the truth,
so only the aggregation step is judged.
Coupled evaluation: held-out test ratings of 4-5 stars are the truth, so
the base recommender and the aggregation are judged together.
"""
import numpy as np


def _dcg(gains):
    return float(np.sum(np.asarray(gains) / np.log2(np.arange(2, len(gains) + 2))))


def decoupled(rel, group_list, k=10):
    """rel: (n_members, n_candidates) normalised relevance; group_list: candidate indices."""
    L = list(group_list)[:k]
    n = rel.shape[0]
    ar = rel[:, L].mean(axis=1)                            # average relevance per member
    ndcg, recall = np.zeros(n), np.zeros(n)
    for u in range(n):
        ideal = np.sort(rel[u])[::-1][:k]
        ndcg[u] = _dcg(rel[u, L]) / max(_dcg(ideal), 1e-12)
        own_top = set(np.argsort(-rel[u], kind="stable")[:k])
        recall[u] = len(own_top & set(L)) / k
    return {
        "AR_mean": ar.mean(), "AR_min": ar.min(),
        "nDCG_mean": ndcg.mean(), "nDCG_min": ndcg.min(),
        "nDCG_minmax": ndcg.min() / max(ndcg.max(), 1e-12),
        "zRecall": float(np.mean(recall == 0)),
    }


def coupled(test_pos, pool, group_list, k=10):
    """test_pos: list (one per member) of sets of item ids rated 4-5 in the test set.
    pool: array of item ids (candidate index -> item id)."""
    items = [int(pool[c]) for c in list(group_list)[:k]]
    n = len(test_pos)
    prec, ndcg, hit = np.zeros(n), np.zeros(n), np.zeros(n)
    for u, pos in enumerate(test_pos):
        gains = [1.0 if it in pos else 0.0 for it in items]
        prec[u] = sum(gains) / k
        hit[u] = 1.0 if sum(gains) > 0 else 0.0
        n_rel_pool = len(pos & set(map(int, pool)))
        ideal = [1.0] * min(k, n_rel_pool)
        ndcg[u] = _dcg(gains) / _dcg(ideal) if ideal else 0.0
    return {"P_mean": prec.mean(), "P_min": prec.min(),
            "cnDCG_mean": ndcg.mean(), "cnDCG_min": ndcg.min(),
            "member_hit": hit.mean()}


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)
