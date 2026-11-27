"""Group C ("Counterfactuals and the planner"): model-agnostic estimators.

Everything here works on arrays produced by any world model + planner; nothing is PushBall-specific.
  abduction_score            per-episode effect (PEHE skill) score Psi = 1 - E(D_hat - D)^2 / E(D_bar - D)^2
                             (+ gain, corr, bias split). An interventional query conditioned on the history
                             (Pearl's rung 2); named 'abduction' in v5 (key kept for compatibility).
  gated_shuffle              shuffled-exogenous control restricted to units that stay inside the gate
  voe_summary                action-explained violation of expectation: d', specificity vs lawful twins
  shapley_values             exact Shapley values of a set function (efficiency/dummy hold by construction)
  shapley_interaction        Shapley interaction index (Grabisch & Roubens) for all pairs
  mppi_mean / mppi_jacobian  smoothed (MPPI) planner and its exact covariance-identity Jacobian
  dark_fraction              share of decision sensitivity outside a probe span
  path_attribution           integrated-gradient split of a predicted return margin over plan steps
  boot_ci / hier_boot_ci     bootstrap over episodes; hierarchical bootstrap over seeds then episodes
"""
import itertools
import math
import numpy as np
import torch


# ----------------------------------------------------------------- per-episode effect score (rung 2 given history)
def abduction_score(d_model, d_true, d_pop=None):
    """d_model, d_true: unit-level contrasts (n,) or (n,k). d_pop: the population (no-abduction) predictor of the
    contrast; default = mean of d_true (correct when the contrast does not depend on observables, e.g. PushBall off
    the walls). Returns dict with A, gain, corr_unit, bias_term, var_term (A = 1 - bias_term - var_term)."""
    dm = np.asarray(d_model, float).reshape(len(d_model), -1)
    dt = np.asarray(d_true, float).reshape(len(d_true), -1)
    dp = dt.mean(0, keepdims=True) if d_pop is None else np.asarray(d_pop, float).reshape(len(dt), -1)
    den = ((dp - dt) ** 2).sum(1).mean()
    err = dm - dt
    bias = (err.mean(0) ** 2).sum() / den
    var = (((err - err.mean(0)) ** 2).sum(1).mean()) / den
    A = 1.0 - ((err ** 2).sum(1).mean()) / den
    gain = float((dm.mean(0) * dt.mean(0)).sum() / (dt.mean(0) ** 2).sum())
    c = np.corrcoef(dm.ravel(), dt.ravel())[0, 1] if dm.std() > 0 else float('nan')
    # gain-calibrated version: rescale the model contrast so its mean matches the true mean (removes rung-2 error)
    dm_cal = dm * (dt.mean() / dm.mean()) if abs(dm.mean()) > 1e-12 else dm
    A_cal = 1.0 - (((dm_cal - dt) ** 2).sum(1).mean()) / den
    return dict(A=float(A), A_gain_calibrated=float(A_cal), gain=gain, corr_unit=float(c),
                bias_term=float(bias), var_term=float(var), n=int(len(dt)))


def gated_shuffle(values, gate_fn, rng, max_tries=50):
    """Shuffled-exogenous control that respects the gate. An independent copy has Psi = -1 only if the shuffled
    contrast has the law of the true one; units pushed out of the gated region by the shuffle (e.g. into a wall)
    break that (v6 review M3b). Iterate: permute the values among the currently kept units, drop units whose shuffled
    rollout fails gate_fn, repeat until every kept unit passes. Both the true and the shuffled contrasts are then
    evaluated on the same kept set. gate_fn(values (n,)) -> bool mask (n,), evaluated per unit with the value it is
    given. Returns (permuted values (n,), keep mask (n,))."""
    v = np.asarray(values, float); keep = np.ones(len(v), bool); perm = v.copy()
    for _ in range(max_tries):
        idx = np.where(keep)[0]
        perm = v.copy(); perm[idx] = v[idx][rng.permutation(len(idx))]
        ok = np.asarray(gate_fn(perm), bool)
        if ok[idx].all():
            break
        keep &= ok
    return perm, keep


# ----------------------------------------------------------------- violation of expectation
def dprime(s_event, s_null):
    s1, s0 = np.asarray(s_event, float), np.asarray(s_null, float)
    return float((s1.mean() - s0.mean()) / np.sqrt(0.5 * (s1.var() + s0.var()) + 1e-300))


def voe_summary(s_viol, s_lawful, s_base):
    """Surprise statistics on matched episodes: violation, lawful twin (same observations, the event is explained by
    the logged action) and baseline (no event). Specificity = 1 - E[S_L - S_0] / E[S_V - S_0]."""
    sv, sl, s0 = (np.asarray(x, float) for x in (s_viol, s_lawful, s_base))
    ev, el = (sv - s0).mean(), (sl - s0).mean()
    # dprime_twin: violation vs its lawful twin. The two have IDENTICAL observations, so any difference is due to the
    # action log alone; this comparison is free of state-dependent error confounds (the baseline is not).
    return dict(dprime_violation=dprime(sv, s0), dprime_lawful=dprime(sl, s0),
                excess_violation=float(ev), excess_lawful=float(el),
                specificity=float(1 - el / ev) if abs(ev) > 1e-300 else float('nan'),
                dprime_twin=dprime(sv, sl), n=int(len(sv)))


# ----------------------------------------------------------------- Shapley
def coalitions(players):
    for k in range(len(players) + 1):
        for S in itertools.combinations(players, k):
            yield frozenset(S)


def shapley_values(value, players):
    """value: dict frozenset -> float or array (per-episode values allowed; Shapley is linear). Returns dict
    player -> phi with phi summing to value[all] - value[empty]   (here 'value' is a GAIN; pass -regret or use
    shapley_regret)."""
    n = len(players); phi = {}
    for p in players:
        o = [q for q in players if q != p]; s = 0.0
        for k in range(n):
            w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for S in itertools.combinations(o, k):
                S = frozenset(S); s = s + w * (value[S | {p}] - value[S])
        phi[p] = s
    return phi


def shapley_regret(regret, players):
    """regret: dict frozenset(corrected players) -> regret. Returns phi_p = share of regret removed by correcting p;
    sum_p phi_p = regret[empty] - regret[all]."""
    gain = {S: regret[frozenset()] - regret[S] for S in regret}
    return shapley_values(gain, players)


def shapley_interaction(value, players):
    """Shapley interaction index I_ij (Grabisch & Roubens 1999) of a gain function; positive = complementarity."""
    n = len(players); out = {}
    for i, j in itertools.combinations(players, 2):
        o = [q for q in players if q not in (i, j)]; s = 0.0
        for k in range(n - 1):
            w = math.factorial(k) * math.factorial(n - k - 2) / math.factorial(n - 1)
            for S in itertools.combinations(o, k):
                S = frozenset(S)
                s = s + w * (value[S | {i, j}] - value[S | {i}] - value[S | {j}] + value[S])
        out[(i, j)] = s
    return out


# ----------------------------------------------------------------- smoothed planner and its Jacobian
def mppi_mean(returns, first_actions, lam):
    """returns (..., N) predicted returns of N fixed candidates, first_actions (..., N, m). Weighted mean action."""
    w = torch.softmax(returns / lam, -1)
    return (w[..., None] * first_actions).sum(-2), w


def mppi_jacobian(w, first_actions, grad_returns, lam):
    """Covariance identity: d a_bar / d z = (1/lam) sum_i w_i (u_i - a_bar) (dR_i/dz)^T.
    w (...,N), first_actions (...,N,m), grad_returns (...,N,d). Returns (...,m,d)."""
    a = (w[..., None] * first_actions).sum(-2)
    c = w[..., None] * (first_actions - a[..., None, :])
    return torch.einsum('...nm,...nd->...md', c, grad_returns) / lam


def ess(w):
    return 1.0 / (w ** 2).sum(-1)


def dark_fraction(J, W):
    """J (...,m,d) decision Jacobian w.r.t. the latent; W (d,k) probe weights. Fraction of ||J||_F^2 outside span(W)."""
    Q, _ = np.linalg.qr(W)
    Jin = J @ Q @ Q.T
    num = ((J - Jin) ** 2).sum((-1, -2)); den = (J ** 2).sum((-1, -2))
    return num / den


# ----------------------------------------------------------------- contrastive plan attribution
def path_attribution(R, uA, uB, n_steps=32, extra_args=()):
    """Integrated-gradient attribution of R(uA) - R(uB) over plan steps along the straight path (midpoint rule).
    R: callable (P,K,m) tensor -> (P,) returns (differentiable). uA, uB (K,m) tensors. Returns attr (K,) numpy and
    the exact margin R(uA)-R(uB)."""
    al = (torch.arange(n_steps, dtype=uA.dtype) + 0.5) / n_steps
    path = (uB[None] + al[:, None, None] * (uA - uB)[None]).clone().requires_grad_(True)
    r = R(path, *extra_args)
    g = torch.autograd.grad(r.sum(), path)[0]
    attr = (g.mean(0) * (uA - uB)).sum(-1)
    with torch.no_grad():
        m = R(torch.stack([uA, uB]), *extra_args)
    return attr.detach().numpy(), float(m[0] - m[1])


# ----------------------------------------------------------------- bootstrap
def boot_ci(stat, n, rng, B=1000, alpha=0.05):
    """stat(idx) -> scalar/array computed on resampled episode indices."""
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(B)])
    return np.percentile(vals, 100 * alpha / 2, 0), np.percentile(vals, 100 * (1 - alpha / 2), 0)


def hier_boot_ci(stat_per_seed, ns, rng, B=1000, alpha=0.05):
    """Resample seeds, then episodes within each resampled seed; statistic = mean over resampled seeds of
    stat_per_seed[s](idx)."""
    S = len(ns); vals = []
    for _ in range(B):
        ss = rng.integers(0, S, S)
        vals.append(np.mean([stat_per_seed[s](rng.integers(0, ns[s], ns[s])) for s in ss], 0))
    vals = np.array(vals)
    return np.percentile(vals, 100 * alpha / 2, 0), np.percentile(vals, 100 * (1 - alpha / 2), 0)
