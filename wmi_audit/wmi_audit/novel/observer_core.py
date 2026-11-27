"""Group A, "The ideal observer": estimators that compare a world model's belief to the Bayes filter of the same world.

Three audits (definitions and proofs in sections_new/novel_observer.tex and _proofs.tex):

1. Belief sufficiency against the Bayes ceiling. m = E[v | history] (Bayes filter), z a history-measurable latent.
   R2_B = 1 - E Var(v | history) / Var(v);  S = R2(m | z);  identity  R2(v | z) = R2_B - (1 - S) Var(m) / Var(v).
   Information fraction iota = I_G(v; z) / I_G(v; history), I_G(r2) = -1/2 log(1 - r2) (Gaussian-equivalent nats).
2. Gain calibration. Prior readout g(zhat_t), posterior readout g(z_t), regressor X_t (a function of the time-t
   history, e.g. the innovation). K_M = Cov(g(z_t) - g(zhat_t), X) Var(X)^-1, K* = Cov(s_t - g(zhat_t), X) Var(X)^-1.
   K* - K_M = Cov(s_t - g(z_t), X) Var(X)^-1, so K_M = K* whenever g(z_t) is the Bayes posterior mean.
   Scalar gain ratio rho = Cov(K_M X, K* X) / Var(K* X) (= 1 iff the fitted updates agree along the oracle's).
3. Innovation audit. Model residual r_t = o_t - ohat_t, Bayes innovation e_t = o_t - E[o_t | history_{t-1}].
   Excess ratio X = E r^2 / E e^2 = 1 + E (ohat_B - ohat)^2 / E e^2 on any stratum fixed by history_{t-1}.
   Orthogonality score: held-out (episode-grouped CV) R2 of r_t on features of history_{t-1}.

All PushBall estimators are cross-fitted by episode (fit on some episodes, predict others) and return per-row
out-of-fold predictions, so episode-bootstrap intervals are cheap and leak-free.
"""
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.decomposition import PCA

from wmi_audit.probes import RidgeProbe


# ----------------------------------------------------------------------------- basic statistics
def r2(y, yh, w=None):
    """Per-column R^2 = 1 - SSE/SST, optional non-negative row weights (for the episode bootstrap)."""
    y = np.asarray(y, float); yh = np.asarray(yh, float)
    if y.ndim == 1: y, yh = y[:, None], yh[:, None]
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    mu = (w[:, None] * y).sum(0) / w.sum()
    return 1 - (w[:, None] * (y - yh) ** 2).sum(0) / (w[:, None] * (y - mu) ** 2).sum(0)


def wvar(y, w=None):
    y = np.asarray(y, float); y = y[:, None] if y.ndim == 1 else y
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    mu = (w[:, None] * y).sum(0) / w.sum()
    return (w[:, None] * (y - mu) ** 2).sum(0) / w.sum()


def nats(r2_):
    """Gaussian-equivalent information I_G = -1/2 log(1 - R^2) (exact mutual information for jointly Gaussian
    scalar target and linear readout)."""
    return -0.5 * np.log(np.clip(1 - np.asarray(r2_, float), 1e-12, None))


# ----------------------------------------------------------------------------- cross-fitting
def crossfit_ridge(X, Y, groups, n_folds=2, seed=0):
    """Out-of-fold ridge predictions, folds = disjoint sets of episodes; penalty chosen inside each fit by
    GroupKFold over the fit episodes (wmi_audit.probes.RidgeProbe)."""
    Y2 = Y.reshape(len(Y), -1); out = np.zeros_like(Y2, dtype=float)
    ug = np.unique(groups); rng = np.random.default_rng(seed); perm = rng.permutation(ug)
    fold_of = {g: i % n_folds for i, g in enumerate(perm)}; f = np.array([fold_of[g] for g in groups])
    for k in range(n_folds):
        tr, te = f != k, f == k
        p = RidgeProbe(n_splits=3).fit_rows(X[tr], Y2[tr], groups[tr])
        out[te] = p.predict(X[te])
    return out.reshape(Y.shape)


def crossfit_knn(X, Y, groups, n_folds=2, k=20, n_pc=32, seed=0):
    """Out-of-fold k-nearest-neighbour regression in whitened PCA coordinates of X (nonparametric readout)."""
    Y2 = Y.reshape(len(Y), -1); out = np.zeros_like(Y2, dtype=float)
    ug = np.unique(groups); perm = np.random.default_rng(seed).permutation(ug)
    fold_of = {g: i % n_folds for i, g in enumerate(perm)}; f = np.array([fold_of[g] for g in groups])
    for kk in range(n_folds):
        tr, te = f != kk, f == kk
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        pca = PCA(whiten=True, n_components=min(n_pc, X.shape[1])).fit((X[tr] - mu) / sd)
        reg = KNeighborsRegressor(k).fit(pca.transform((X[tr] - mu) / sd), Y2[tr])
        out[te] = reg.predict(pca.transform((X[te] - mu) / sd))
    return out.reshape(Y.shape)


def grouped_cv_r2(X, y, groups, n_folds=5, seed=0, alpha=1e-3, random_rows=False):
    """Held-out R^2 of a ridge regression of y on X, pooled over folds. Folds are by episode (default) or, for
    the leakage check only, random rows. Small fixed ridge on standardised columns (n >> d here)."""
    y2 = y.reshape(len(y), -1); pred = np.zeros_like(y2, dtype=float)
    rng = np.random.default_rng(seed)
    if random_rows:
        f = rng.integers(0, n_folds, len(y))
    else:
        ug = np.unique(groups); perm = rng.permutation(ug)
        fold_of = {g: i % n_folds for i, g in enumerate(perm)}; f = np.array([fold_of[g] for g in groups])
    for k in range(n_folds):
        tr, te = f != k, f == k
        mx, sx = X[tr].mean(0), X[tr].std(0) + 1e-8; my = y2[tr].mean(0)
        Z = (X[tr] - mx) / sx
        W = np.linalg.solve(Z.T @ Z + alpha * len(Z) * np.eye(Z.shape[1]), Z.T @ (y2[tr] - my))
        pred[te] = ((X[te] - mx) / sx) @ W + my
    return r2(y2, pred), pred


# ----------------------------------------------------------------------------- method 1: belief sufficiency
def sufficiency_from_oof(v, m, v_hat, m_hat, w=None):
    """Given true variable v, Bayes mean m, and out-of-fold probe predictions of v and of m from z (rows),
    return R2_B, S, measured R2(v|z), identity-predicted R2(v|z), information fraction (per column)."""
    R2B = r2(v, m, w); S = r2(m, m_hat, w); R2v = r2(v, v_hat, w)
    pred = R2B - (1 - S) * wvar(m, w) / wvar(v, w)
    return dict(bayes_r2=R2B, sufficiency=S, r2_true=R2v, identity_pred=pred,
                info_fraction=nats(np.minimum(R2v, R2B)) / nats(R2B), info_nats=nats(np.maximum(R2v, 0)),
                bayes_nats=nats(R2B))


# ----------------------------------------------------------------------------- method 2: gain calibration
def _cov_coef(D, X, w=None):
    """Least-squares coefficients (with intercept) of D (n,) on X (n,p): Cov(D,X) Var(X)^-1."""
    w = np.ones(len(D)) if w is None else w
    sw = np.sqrt(w)[:, None]
    X1 = np.c_[X, np.ones(len(X))]
    return np.linalg.lstsq(X1 * sw, D * sw[:, 0], rcond=None)[0][:-1]


def gain_audit(post, prior, truth, X, w=None):
    """post, prior, truth: (n,) readouts of one variable; X: (n,p) regressors measurable at time t.
    Returns model gain K_M, oracle gain K* for the model's own prior, scalar gain ratio rho, and the
    R^2 of the linear gain model for the model's update."""
    w = np.ones(len(post)) if w is None else np.asarray(w, float)
    dM = post - prior; dO = truth - prior
    KM = _cov_coef(dM, X, w); KS = _cov_coef(dO, X, w)
    uM, uS = X @ KM, X @ KS
    muS = (w * uS).sum() / w.sum(); muM = (w * uM).sum() / w.sum()
    rho = (w * (uM - muM) * (uS - muS)).sum() / (w * (uS - muS) ** 2).sum()
    fit_r2 = r2(dM, uM - muM + (w * dM).sum() / w.sum(), w)[0]
    return dict(K_model=KM, K_oracle=KS, ratio=float(rho), gain_model_r2=float(fit_r2))


# ----------------------------------------------------------------------------- method 3: innovation audit
def excess_ratio(r, e, w=None):
    """X = E r^2 / E e^2 per coordinate (mean squares, not variances: the identity is about second moments)."""
    w = np.ones(len(r)) if w is None else np.asarray(w, float)
    r = r.reshape(len(r), -1); e = e.reshape(len(e), -1)
    return (w[:, None] * r ** 2).sum(0) / (w[:, None] * e ** 2).sum(0)


# ----------------------------------------------------------------------------- bootstrap helpers
def episode_weights(groups, rng):
    """One cluster-bootstrap draw: per-row weights = multiplicity of the row's episode."""
    ug, inv = np.unique(groups, return_inverse=True)
    c = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)).astype(float)
    return c[inv]


def boot(stat_fn, groups, B=500, seed=0, level=0.95):
    """Percentile interval of stat_fn(row_weights) over episode-bootstrap draws; also returns the draws."""
    rng = np.random.default_rng(seed)
    vals = np.array([np.asarray(stat_fn(episode_weights(groups, rng)), float) for _ in range(B)])
    a = (1 - level) / 2 * 100
    return np.nanpercentile(vals, a, 0), np.nanpercentile(vals, 100 - a, 0), vals


def hier_interval(per_seed_draws, level=0.95, seed=0):
    """Across-seed interval: resample seeds with replacement, then one episode-bootstrap draw within each seed
    (hierarchical bootstrap). per_seed_draws: list (n_seeds) of arrays (B, ...)."""
    rng = np.random.default_rng(seed); S = len(per_seed_draws); B = per_seed_draws[0].shape[0]
    vals = []
    for b in range(B):
        ss = rng.integers(0, S, S)
        vals.append(np.mean([per_seed_draws[s][rng.integers(0, B)] for s in ss], 0))
    vals = np.array(vals); a = (1 - level) / 2 * 100
    return np.nanpercentile(vals, a, 0), np.nanpercentile(vals, 100 - a, 0)
