"""User-user Pearson similarity and synthetic group generation.

Groups follow the procedure of Malecek & Peska (2021) and Peska & Malecek
(2021): a group starts with a random user, and every next member is drawn
at random from users whose Pearson correlation with at least one current
member is >= 0.3 (similar groups) or <= 0.1 (divergent groups). Random
groups are drawn uniformly.
"""
import numpy as np
import scipy.sparse as sp


def pearson_matrix(users, items, ratings, n_users, n_items, min_overlap=10):
    """Pearson correlation between all pairs of users on co-rated items.

    Ratings are centred by each user's mean rating; the sums in the
    numerator and denominator run only over items both users rated.
    Pairs with fewer than `min_overlap` co-rated items get NaN.
    """
    means = np.bincount(users, weights=ratings, minlength=n_users) / np.maximum(
        np.bincount(users, minlength=n_users), 1)
    c = ratings - means[users]
    C = sp.csr_matrix((c, (users, items)), shape=(n_users, n_items))
    C2 = sp.csr_matrix((c ** 2, (users, items)), shape=(n_users, n_items))
    M = sp.csr_matrix((np.ones_like(c), (users, items)), shape=(n_users, n_items))
    num = (C @ C.T).toarray()
    a = (C2 @ M.T).toarray()          # sum over co-rated of c_u^2
    overlap = (M @ M.T).toarray()
    den = np.sqrt(a * a.T)
    with np.errstate(invalid="ignore", divide="ignore"):
        pcc = num / den
    pcc[(overlap < min_overlap) | (den == 0)] = np.nan
    np.fill_diagonal(pcc, np.nan)
    return pcc.astype(np.float32), overlap


def make_groups(pcc, sizes=(2, 4, 8), types=("random", "similar", "divergent"),
                n_per_setting=200, sim_thr=0.3, div_thr=0.1, seed=42, max_tries=50, rule="any"):
    """rule='any': a new member must pass the threshold with at least one current
    member (the rule of Malecek & Peska). rule='all': with every current member,
    which gives clearly more homogeneous (or heterogeneous) groups."""
    rng = np.random.default_rng(seed)
    n_users = pcc.shape[0]
    sim_ok = np.nan_to_num(pcc, nan=-9) >= sim_thr
    div_ok = np.nan_to_num(pcc, nan=9) <= div_thr
    groups = []
    for gtype in types:
        for size in sizes:
            made, seen = 0, set()
            while made < n_per_setting:
                g = _one_group(rng, n_users, size, gtype, sim_ok, div_ok, max_tries, rule)
                if g is None:
                    continue
                key = tuple(sorted(g))
                if key in seen:
                    continue
                seen.add(key)
                groups.append({"group_id": len(groups), "type": gtype, "size": size,
                               "members": list(map(int, g)), "rule": rule})
                made += 1
    return groups


def _one_group(rng, n_users, size, gtype, sim_ok, div_ok, max_tries, rule="any"):
    if gtype == "random":
        return list(rng.choice(n_users, size, replace=False))
    ok = sim_ok if gtype == "similar" else div_ok
    for _ in range(max_tries):
        g = [int(rng.integers(n_users))]
        while len(g) < size:
            cand = ok[g].any(axis=0) if rule == "any" else ok[g].all(axis=0)
            cand[g] = False
            idx = np.flatnonzero(cand)
            if idx.size == 0:
                break
            g.append(int(rng.choice(idx)))
        if len(g) == size:
            return g
    return None


def group_cohesion(pcc, members):
    """Mean and min pairwise Pearson inside a group (ignoring undefined pairs)."""
    sub = pcc[np.ix_(members, members)]
    vals = sub[np.triu_indices(len(members), 1)]
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return np.nan, np.nan, 0.0
    total_pairs = len(members) * (len(members) - 1) / 2
    return float(vals.mean()), float(vals.min()), float(vals.size / total_pairs)
