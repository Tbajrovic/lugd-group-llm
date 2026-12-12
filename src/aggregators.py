"""Candidate pools and the classical aggregation strategies.

Every strategy receives the same input: a relevance matrix `rel` of shape
(n_members, n_candidates) and returns the indices of its top-k candidates
in rank order.
"""
import numpy as np


def candidate_pool(pred, seen_mask, members, eligible, pool_size=30):
    """Round-robin union of the members' personal rankings.

    pred      : (n_users, n_items) predicted ratings
    seen_mask : (n_users, n_items) bool, True if the user rated the item in train/val
    eligible  : (n_items,) bool, items allowed as candidates
    Items that any member has already rated (train/val) are excluded, so the
    group is only offered movies that are new to all members. Members take
    turns adding their best remaining item until the pool is full, so every
    member contributes the same number of their own favourites.
    """
    allowed = eligible & ~seen_mask[members].any(axis=0)
    rankings = []
    for u in members:
        scores = np.where(allowed, pred[u], -np.inf)
        rankings.append(np.argsort(-scores))
    pool, pos = [], [0] * len(members)
    in_pool = set()
    while len(pool) < pool_size:
        progressed = False
        for m in range(len(members)):
            while pos[m] < len(rankings[m]):
                it = int(rankings[m][pos[m]])
                pos[m] += 1
                if not allowed[it]:
                    pos[m] = len(rankings[m])
                    break
                if it not in in_pool:
                    pool.append(it)
                    in_pool.add(it)
                    progressed = True
                    break
            if len(pool) >= pool_size:
                break
        if not progressed:
            break
    return np.array(pool)


def normalise_per_member(ratings):
    """Min-max scale each member's predicted ratings over the pool to [0, 1].

    After scaling, every member's favourite candidate has relevance 1 and
    their least liked candidate 0. This puts members who rate generously and
    members who rate strictly on the same scale, which the fairness metrics
    and EP-FuzzDA need.
    """
    lo = ratings.min(axis=1, keepdims=True)
    hi = ratings.max(axis=1, keepdims=True)
    return (ratings - lo) / np.maximum(hi - lo, 1e-9)


def average(rel, k=10):
    """Additive utilitarian: highest mean relevance."""
    return list(np.argsort(-rel.mean(axis=0), kind="stable")[:k])


def least_misery(rel, k=10):
    """Highest minimum relevance; ties broken by the mean."""
    score = rel.min(axis=0) + 1e-6 * rel.mean(axis=0)
    return list(np.argsort(-score, kind="stable")[:k])


def ep_fuzzda(rel, k=10, weights=None):
    """EP-FuzzDA (Malecek & Peska, 2021).

    Builds the list greedily. For a candidate c, TOT_c is the total relevance
    of the items already in the list plus the relevance of c, summed over all
    members. Member u should own the share w_u * TOT_c of it; the part of this
    share they have not received yet is e_u = max(0, w_u * TOT_c - got_u).
    The candidate's value is sum_u min(rel[u, c], e_u): a member's relevance
    only counts as far as it brings them towards their exact proportional
    share. The candidate with the highest value is added and got_u updated.
    """
    n, m = rel.shape
    w = np.full(n, 1.0 / n) if weights is None else np.asarray(weights) / np.sum(weights)
    got = np.zeros(n)
    chosen, free = [], np.ones(m, dtype=bool)
    for _ in range(min(k, m)):
        tot = got.sum() + rel.sum(axis=0)                   # (m,)
        e = np.maximum(0.0, w[:, None] * tot[None, :] - got[:, None])   # (n, m)
        val = np.minimum(rel, e).sum(axis=0)
        val = val + 1e-9 * rel.sum(axis=0)                  # tie-break by total relevance
        val[~free] = -np.inf
        c = int(np.argmax(val))
        chosen.append(c)
        free[c] = False
        got += rel[:, c]
    return chosen


def random_list(rel, k=10):
    """Lower-bound baseline: a random top-k from the pool (seeded by the input, so reproducible)."""
    rng = np.random.default_rng(int(abs(rel.sum()) * 1e6) % (2 ** 32))
    return list(rng.permutation(rel.shape[1])[:k])


STRATEGIES = {"Random": random_list, "AVG": average, "LMS": least_misery, "EP-FuzzDA": ep_fuzzda}
