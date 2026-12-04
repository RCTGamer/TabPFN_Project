"""Context-selection methods of the CRUMB paper (Heredge et al., arXiv 2606.11473), as the paper describes them.

Every method returns *routed contexts*: a list of `(test_rows, train_idx)` pairs. The model is fitted once per pair
on `X_train[train_idx]` (all ensemble members share that context, as with an unmodified PFN) and predicts only
`X_test[test_rows]`. Every test row appears in exactly one pair.

- `crumb_paper`: Algorithm 1. Standardise, k-means++/Lloyd on the test rows (K = 20), per cluster greedy MMD
  minimisation (kernel herding) with an RBF kernel, median-heuristic bandwidth, random Fourier features (D = 64)
  and B = 50 points added per greedy step (paper Table 4). Transductive.
- `crumb_early_exit`: the same with early herding exit (section 4): every 50 selected points the relative MMD
  improvement is checked and herding stops after five consecutive checks below 1e-4; `budget` is the maximum.
  `exit_mode` picks the reading of "relative improvement" (see `herd_rff`).
- `micp`: MixturePFN's routing without fine-tuning (section 5): k-means of the training rows into
  ceil(gamma * N / n) clusters, n rows per cluster (uniform subsample of a large cluster, the n rows nearest the
  centre for a small one), each test row routed to its nearest centre. Not transductive.
- `knn`: per-query k-NN, the n training rows nearest each test row; one fit per test row. Not transductive.
- Ablations of the within-cluster retrieval (appendix F.2, F.3), all with CRUMB's test clusters and transductive:
  `crumb_centroid_nn` (n rows nearest the test-cluster centroid), `crumb_voronoi` (n rows drawn uniformly from the
  training rows whose nearest test centroid is this one), `crumb_cluster_uniform` (n rows uniformly from all
  training rows: case B of F.3) and `crumb_global` (one cluster, herding against the whole test set: case C).
  `crumb_exact` is CRUMB with exact kernel herding, one point per step (appendix H).

Choices the paper leaves open, made here: features are standardised with the training rows' mean and standard
deviation (missing values filled with the training median); the median heuristic is the median pairwise distance
of up to 1000 seeded training rows; a Voronoi cell smaller than n is topped up with the training rows nearest its
centroid. Test labels are never used; test features are, by design, for the transductive methods.
"""

from __future__ import annotations

import warnings
from functools import partial

import numpy as np
from threadpoolctl import threadpool_limits

# Paper Table 4
CRUMB_K = 20
RFF_DIM = 64
HERD_BATCH = 50
# Section 4, early exit
EXIT_EVERY = 50
EXIT_TOL = 1e-4
EXIT_PATIENCE = 5


def standardise(X_train, X_other=None):
    """Zero mean, unit variance with the training rows' statistics; NaN -> training median, inf -> 0."""
    Xtr = np.asarray(X_train, dtype=np.float64)
    if Xtr.ndim == 1:
        Xtr = Xtr[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
        med = np.nanmedian(np.where(np.isfinite(Xtr), Xtr, np.nan), axis=0)
    med = np.where(np.isnan(med), 0.0, med)

    def fill(X):
        X = np.asarray(X, dtype=np.float64)
        X = X[:, None] if X.ndim == 1 else X.copy()
        nan = np.isnan(X)
        if nan.any():
            X[nan] = np.take(med, np.nonzero(nan)[1])
        return np.where(np.isfinite(X), X, 0.0)

    F = fill(Xtr)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Ftr = (F - mu) / sd
    if X_other is None:
        return Ftr
    return Ftr, (fill(X_other) - mu) / sd


def _sq_dists(A, B) -> np.ndarray:
    """(len(A), len(B)) squared Euclidean distances."""
    return np.clip((A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2.0 * A @ B.T, 0.0, None)


def median_heuristic(F, seed, n_rows=1000) -> float:
    rows = np.random.default_rng([int(seed), 707]).choice(len(F), min(len(F), n_rows), replace=False)
    Z = F[rows]
    d = np.sqrt(_sq_dists(Z, Z)[np.triu_indices(len(Z), 1)])
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 1.0


def kmeans(F, k, seed):
    """Lloyd's algorithm with k-means++ initialisation (one initialisation, seeded). Returns (labels, centres)."""
    from sklearn.cluster import KMeans

    k = int(max(1, min(k, len(F))))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        km = KMeans(n_clusters=k, init="k-means++", n_init=1, algorithm="lloyd", random_state=int(seed)).fit(F)
    return km.labels_.astype(np.int64), km.cluster_centers_


def random_fourier_features(F, sigma, dim, seed):
    """phi(x) with phi(x) . phi(z) ~ exp(-|x - z|^2 / (2 sigma^2))  (Rahimi and Recht)."""
    rng = np.random.default_rng([int(seed), 909])
    W = rng.normal(0.0, 1.0 / sigma, size=(F.shape[1], int(dim)))
    b = rng.uniform(0.0, 2.0 * np.pi, size=int(dim))
    return np.sqrt(2.0 / dim) * np.cos(F @ W + b)


def herd_rff(Phi, mu, n, batch=HERD_BATCH, early_exit=False, exit_mode="relative", exit_tol=EXIT_TOL) -> np.ndarray:
    """Greedy MMD minimisation in random-feature space (paper Eq. 3). Each step scores every unselected candidate
    by -2 phi(x).mu + 2/(t+1) phi(x).sum_S phi and adds the `batch` lowest; t = |S|. Returns candidate indices in
    the order they were added. With `early_exit`, every EXIT_EVERY points the MMD^2 improvement since the last check
    is computed and herding stops after EXIT_PATIENCE consecutive checks below `exit_tol`. The paper says "relative
    improvement" without a formula: `exit_mode="relative"` divides by the previous MMD^2 (the literal reading; it
    rarely fires, since MMD^2 keeps falling by percents per 50 points), "absolute" uses the plain difference."""
    N = len(Phi)
    n = int(min(n, N))
    proximity = Phi @ mu
    acc = np.zeros(Phi.shape[1])
    picked = np.zeros(N, dtype=bool)
    out: list[np.ndarray] = []
    t = 0
    prev = None
    low = 0
    next_check = EXIT_EVERY
    while t < n:
        score = -2.0 * proximity + (2.0 / (t + 1)) * (Phi @ acc)
        score[picked] = np.inf
        m = min(int(batch), n - t)
        new = np.argpartition(score, m - 1)[:m] if m < N - t else np.flatnonzero(~picked)
        new = new[np.argsort(score[new], kind="stable")]
        out.append(new)
        picked[new] = True
        acc += Phi[new].sum(axis=0)
        t += len(new)
        if early_exit and t >= next_check:
            next_check += EXIT_EVERY
            mmd = float(((acc / t - mu) ** 2).sum())
            if prev is not None and prev > 0:
                gain = (prev - mmd) / prev if exit_mode == "relative" else prev - mmd
                low = low + 1 if gain < exit_tol else 0
                if low >= EXIT_PATIENCE:
                    break
            prev = mmd
    return np.concatenate(out).astype(np.int64) if out else np.empty(0, dtype=np.int64)


def herd_exact(Ftr, Fq, n, gamma) -> np.ndarray:
    """Exact kernel herding, one point per step (RBF kernel, k(x, x) = 1)."""
    N = len(Ftr)
    mu = np.zeros(N)
    for i in range(0, len(Fq), 256):
        mu += np.exp(-gamma * _sq_dists(Ftr, Fq[i : i + 256])).sum(axis=1)
    mu /= len(Fq)
    a2 = (Ftr**2).sum(axis=1)
    acc = np.zeros(N)
    picked = np.zeros(N, dtype=bool)
    out = []
    for t in range(int(min(n, N))):
        score = -2.0 * mu + (2.0 / (t + 1)) * acc
        score[picked] = np.inf
        j = int(np.argmin(score))
        out.append(j)
        picked[j] = True
        acc += np.exp(-gamma * np.maximum(a2 + a2[j] - 2.0 * (Ftr @ Ftr[j]), 0.0))
    return np.asarray(out, dtype=np.int64)


def crumb_routes(X_train, y_train, X_test, budget, seed, task="classification", n_groups=CRUMB_K, retrieval="mmd",
                 rff_dim=RFF_DIM, batch=HERD_BATCH, early_exit=False, exit_mode="relative", exit_tol=EXIT_TOL):  # fmt: skip
    """CRUMB and its retrieval ablations. `retrieval`: mmd (herding; rff_dim 0 or None for exact herding),
    centroid_nn, voronoi or uniform."""
    n_train = len(X_train)
    n = int(min(budget, n_train))
    with threadpool_limits(limits=1):
        Ftr, Fte = standardise(X_train, X_test)
        labels, centres = kmeans(Fte, n_groups, seed)
        sigma = median_heuristic(Ftr, seed)
        Phi = random_fourier_features(Ftr, sigma, rff_dim, seed) if retrieval == "mmd" and rff_dim else None
        Phi_te = random_fourier_features(Fte, sigma, rff_dim, seed) if Phi is not None else None
        voronoi = _sq_dists(Ftr, centres).argmin(axis=1) if retrieval == "voronoi" else None
        routes = []
        for g in range(len(centres)):
            rows = np.flatnonzero(labels == g)
            if not len(rows):
                continue
            rng = np.random.default_rng([int(seed), g, 313])
            if retrieval == "mmd":
                if Phi is not None:
                    idx = herd_rff(Phi, Phi_te[rows].mean(axis=0), n, batch=batch, early_exit=early_exit, exit_mode=exit_mode, exit_tol=exit_tol)
                else:
                    idx = herd_exact(Ftr, Fte[rows], n, 1.0 / (2.0 * sigma**2))
            elif retrieval == "centroid_nn":
                idx = np.argsort(_sq_dists(Ftr, centres[g : g + 1])[:, 0], kind="stable")[:n]
            elif retrieval == "voronoi":
                cell = np.flatnonzero(voronoi == g)
                if len(cell) >= n:
                    idx = rng.choice(cell, n, replace=False)
                else:
                    order = np.argsort(_sq_dists(Ftr, centres[g : g + 1])[:, 0], kind="stable")
                    idx = np.concatenate([cell, order[voronoi[order] != g][: n - len(cell)]])
            elif retrieval == "uniform":
                idx = rng.choice(n_train, n, replace=False)
            else:
                raise ValueError(f"unknown retrieval {retrieval!r}")
            routes.append((rows, np.sort(np.asarray(idx, dtype=np.int64))))
    return routes


def micp_routes(X_train, y_train, X_test, budget, seed, task="classification", gamma=1.0):
    """MICP routing: ceil(gamma N / n) training clusters, one n-row support set each, test rows to the nearest centre."""
    n_train = len(X_train)
    n = int(min(budget, n_train))
    with threadpool_limits(limits=1):
        Ftr, Fte = standardise(X_train, X_test)
        k = int(np.ceil(gamma * n_train / n))
        labels, centres = kmeans(Ftr, k, seed)
        home = _sq_dists(Fte, centres).argmin(axis=1)
        routes = []
        for c in np.unique(home):
            own = np.flatnonzero(labels == c)
            if len(own) >= n:
                idx = np.random.default_rng([int(seed), int(c), 414]).choice(own, n, replace=False)
            else:
                idx = np.argsort(_sq_dists(Ftr, centres[c : c + 1])[:, 0], kind="stable")[:n]
            routes.append((np.flatnonzero(home == c), np.sort(np.asarray(idx, dtype=np.int64))))
    return routes


def knn_routes(X_train, y_train, X_test, budget, seed, task="classification"):
    """Per-query k-NN: one context per test row, its n nearest training rows."""
    from sklearn.neighbors import NearestNeighbors

    n = int(min(budget, len(X_train)))
    with threadpool_limits(limits=1):
        Ftr, Fte = standardise(X_train, X_test)
        nn = NearestNeighbors(n_neighbors=n).fit(Ftr)
        _, ind = nn.kneighbors(Fte)
    return [(np.array([j]), np.sort(ind[j].astype(np.int64))) for j in range(len(Fte))]


ROUTES = {
    "crumb_paper": crumb_routes,
    "crumb_early_exit": partial(crumb_routes, early_exit=True),
    "crumb_exact": partial(crumb_routes, rff_dim=0, batch=1),
    "crumb_centroid_nn": partial(crumb_routes, retrieval="centroid_nn"),
    "crumb_voronoi": partial(crumb_routes, retrieval="voronoi"),
    "crumb_cluster_uniform": partial(crumb_routes, retrieval="uniform"),
    "crumb_global": partial(crumb_routes, n_groups=1),
    "micp": micp_routes,
    "knn": knn_routes,
}
# routing by test-set clustering: a row's context depends on the other test rows
TRANSDUCTIVE = {m for m in ROUTES if m.startswith("crumb")}


def route(method, X_train, y_train, X_test, budget, seed, task="classification", **kw):
    """Routed contexts `[(test_rows, train_idx)]` for one of ROUTES. Pass training arrays and test *features* only."""
    if method not in ROUTES:
        raise KeyError(f"unknown routed method {method!r}; available: {sorted(ROUTES)}")
    if int(budget) < 1:
        raise ValueError(f"budget must be >= 1, got {budget}")
    return ROUTES[method](X_train, y_train, X_test, int(budget), int(seed), task, **kw)
