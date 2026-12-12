"""Explicit-feedback matrix factorisation trained with ALS.

Model:  r_hat(u,i) = mu + b_u + b_i + p_u . q_i
Loss:   sum over observed (r - r_hat)^2 + lam * (n_u |p_u|^2 + n_i |q_i|^2)
        (+ the same weighted penalty on the biases)

The weighted-lambda regularisation (ALS-WR, Zhou et al. 2008) scales the
penalty with the number of ratings of each user/item, which works well on
MovieLens. Each half-step is a closed-form ridge regression, so we solve
one small k x k system per user and per item.
"""
import numpy as np
import scipy.sparse as sp


class ALS:
    def __init__(self, n_factors=32, lam=0.05, n_iters=15, seed=42, verbose=False):
        self.k = n_factors
        self.lam = lam
        self.n_iters = n_iters
        self.seed = seed
        self.verbose = verbose

    def fit(self, users, items, ratings, n_users, n_items, val=None):
        rng = np.random.default_rng(self.seed)
        self.mu = float(ratings.mean())
        R = sp.csr_matrix((ratings - self.mu, (users, items)), shape=(n_users, n_items))
        Rt = R.T.tocsr()
        k = self.k
        # we append a constant 1 column so that biases are learnt together with the factors
        P = rng.normal(0, 0.1, (n_users, k)).astype(np.float64)
        Q = rng.normal(0, 0.1, (n_items, k)).astype(np.float64)
        bu = np.zeros(n_users)
        bi = np.zeros(n_items)
        self.history = []
        for it in range(self.n_iters):
            P, bu = self._half_step(R, Q, bi)
            Q, bi = self._half_step(Rt, P, bu)
            self.P, self.Q, self.bu, self.bi = P, Q, bu, bi
            tr = self.rmse(users, items, ratings)
            va = self.rmse(*val) if val is not None else np.nan
            self.history.append((it + 1, tr, va))
            if self.verbose:
                print(f"iter {it+1:2d}  train RMSE {tr:.4f}  val RMSE {va:.4f}")
        return self

    def _half_step(self, R, Y, b_other):
        """Solve for the rows of R given the fixed factors Y and fixed biases b_other."""
        n, k = R.shape[0], Y.shape[1]
        X = np.zeros((n, k))
        b = np.zeros(n)
        Y1 = np.hstack([Y, np.ones((Y.shape[0], 1))])  # last column = own bias
        indptr, indices, data = R.indptr, R.indices, R.data
        eye = np.eye(k + 1)
        for row in range(n):
            s, e = indptr[row], indptr[row + 1]
            if s == e:
                continue
            cols = indices[s:e]
            y = data[s:e] - b_other[cols]
            A = Y1[cols]
            n_r = e - s
            sol = np.linalg.solve(A.T @ A + self.lam * n_r * eye, A.T @ y)
            X[row] = sol[:k]
            b[row] = sol[k]
        return X, b

    def predict(self, users, items, clip=True):
        p = self.mu + self.bu[users] + self.bi[items] + np.einsum("ij,ij->i", self.P[users], self.Q[items])
        return np.clip(p, 1, 5) if clip else p

    def predict_user(self, u, clip=True):
        p = self.mu + self.bu[u] + self.bi + self.Q @ self.P[u]
        return np.clip(p, 1, 5) if clip else p

    def rmse(self, users, items, ratings):
        return float(np.sqrt(np.mean((self.predict(users, items) - ratings) ** 2)))

    def mae(self, users, items, ratings):
        return float(np.mean(np.abs(self.predict(users, items) - ratings)))


def baseline_rmse(train, test):
    """RMSE of simple baselines for comparison (global mean, item mean)."""
    tr_u, tr_i, tr_r = train
    te_u, te_i, te_r = test
    mu = tr_r.mean()
    out = {"global_mean": float(np.sqrt(np.mean((te_r - mu) ** 2)))}
    n_items = max(tr_i.max(), te_i.max()) + 1
    s = np.bincount(tr_i, weights=tr_r, minlength=n_items)
    c = np.bincount(tr_i, minlength=n_items)
    item_mean = np.where(c > 0, (s + 10 * mu) / (c + 10), mu)  # damped mean
    out["item_mean"] = float(np.sqrt(np.mean((te_r - item_mean[te_i]) ** 2)))
    return out
