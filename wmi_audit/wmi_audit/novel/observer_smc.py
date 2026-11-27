"""Bayes-optimal observer for PushBall: resample-move SMC over the static unknowns theta = (x0, y0, u0, w0, mu).

PushBall is noise-free given theta and the logged actions, so p(s_t | o_<=t, a_<t) is the push-forward of
p(theta | o_<=t, a_<t). Each step: reweight by the new likelihood, resample, then random-walk Metropolis moves
that target p(theta | o_<=t) exactly (the trajectory is recomputed from t = 0). Occlusion is informative
(x is in the band iff the observation is masked). Asymptotically exact; no artificial jitter.

Vendored from experiments/code/belief_smc.py (track-2 pilot) with two additions: the one-step predictive
variance is saved, and the truth-free failure flag is a function here (flag_failures).

Usage (script):  python -m novel.observer_smc SPLIT N_EP N_PART K_MOVES OUT.npz
"""
import sys
import time
import numpy as np

from wmi_audit import pushball as P

SIG = P.OBS_NOISE


def _loglik(S, o, m):
    inband = (S[..., 0] >= P.OCC_BAND[0]) & (S[..., 0] <= P.OCC_BAND[1])
    ll = -0.5 * (((S[..., :2] - o[:, None]) / SIG) ** 2).sum(-1)
    vis = (m < 0.5)[:, None]
    return np.where(vis, np.where(inband, -1e12, ll), np.where(inband, 0.0, -1e12))


def _logprior(th, mu_r):
    ok = ((th[..., 0:2] >= 0.1) & (th[..., 0:2] <= 0.9)).all(-1) & (th[..., 4] >= mu_r[0]) & (th[..., 4] <= mu_r[1])
    return np.where(ok, -0.5 * (th[..., 2:4] ** 2).sum(-1) / P.V0_STD ** 2, -1e12)


def _traj(th, acts, t):
    s = th.copy(); out = [s]
    for tau in range(t):
        s, _ = P.step_np(s, acts[:, tau][:, None]); out.append(s)
    return out


def _logpost(th, obs, mask, acts, t, mu_r):
    lp = _logprior(th, mu_r)
    for tau, s in enumerate(_traj(th, acts, t)):
        lp = lp + _loglik(s, obs[:, tau], mask[:, tau])
    return lp


def _norm_w(lw):
    w = np.exp(lw - lw.max(1, keepdims=True)); return w / w.sum(1, keepdims=True)


def run_smc(d, mu_range, n_part=1000, k_moves=3, rng=None):
    """d: dict with obs (E,T,2), mask (E,T), actions (E,T,2), states (E,T,5) [states only used for the PIT].
    Returns post_m, post_v (E,T,5): posterior mean/var of s_t given o_<=t; pred_m, pred_v: one-step
    predictive mean/var of s_t given o_<t (index 0 unused); pit: P(s_t^particle <= s_t^true)."""
    rng = rng or np.random.default_rng(11)
    obs, mask, acts, S = d['obs'], d['mask'], d['actions'], d['states']
    E, T = mask.shape; N = n_part
    th = np.zeros((E, N, 5))
    th[..., 0:2] = rng.uniform(0.1, 0.9, (E, N, 2))
    vis0 = mask[:, 0] < 0.5
    th[vis0, :, 0:2] = obs[vis0, 0][:, None] + rng.normal(0, SIG, (vis0.sum(), N, 2))
    th[~vis0, :, 0] = rng.uniform(*P.OCC_BAND, ((~vis0).sum(), N))
    th[..., 2:4] = rng.normal(0, P.V0_STD, (E, N, 2)); th[..., 4] = rng.uniform(*mu_range, (E, N))
    lw = np.where(vis0[:, None], np.where(_logprior(th, mu_range) > -1e11, 0.0, -1e12) +
                  np.where(((th[..., 0] >= P.OCC_BAND[0]) & (th[..., 0] <= P.OCC_BAND[1])), -1e12, 0.0),
                  _logprior(th, mu_range) + 0.5 * (th[..., 2:4] ** 2).sum(-1) / P.V0_STD ** 2
                  + _loglik(th, obs[:, 0], mask[:, 0]))
    post_m = np.zeros((E, T, 5)); post_v = np.zeros((E, T, 5)); pred_m = np.zeros((E, T, 5))
    pred_v = np.zeros((E, T, 5)); pit = np.zeros((E, T, 5)); acc_log = []
    cur = th.copy()
    for t in range(T):
        if t > 0:
            cur, _ = P.step_np(cur, acts[:, t - 1][:, None])
            w = _norm_w(lw); pm = (w[..., None] * cur).sum(1)
            pred_m[:, t] = pm; pred_v[:, t] = (w[..., None] * (cur - pm[:, None]) ** 2).sum(1)
            lw = lw + _loglik(cur, obs[:, t], mask[:, t])
        w = _norm_w(lw); ess = 1.0 / (w ** 2).sum(1)
        u0 = rng.random((E, 1)); pos = (u0 + np.arange(N)[None]) / N
        cw = np.cumsum(w, 1); cw[:, -1] = 1.0
        ind = np.stack([np.searchsorted(cw[i], pos[i]) for i in range(E)])
        th = np.take_along_axis(th, ind[..., None], 1)
        lw = np.zeros((E, N))
        lp = _logpost(th, obs, mask, acts, t, mu_range)
        n_moves = k_moves if ess.min() > N / 10 else 6 * k_moves
        for _ in range(n_moves):
            m = th.mean(1, keepdims=True); Xc = th - m
            Cov = np.einsum('eni,enj->eij', Xc, Xc) / N + 1e-14 * np.eye(5)
            L = np.linalg.cholesky(Cov)
            prop = th + (2.38 / np.sqrt(5)) * 0.7 * np.einsum('eij,enj->eni', L, rng.normal(size=th.shape))
            lpp = _logpost(prop, obs, mask, acts, t, mu_range)
            acc = np.log(rng.random((E, N))) < (lpp - lp)
            th = np.where(acc[..., None], prop, th); lp = np.where(acc, lpp, lp); acc_log.append(acc.mean())
        cur = _traj(th, acts, t)[-1]
        post_m[:, t] = cur.mean(1); post_v[:, t] = cur.var(1)
        pit[:, t] = (cur <= S[:, t][:, None]).mean(1)
    return dict(post_m=post_m, post_v=post_v, pred_m=pred_m, pred_v=pred_v, pit=pit, acc=np.array(acc_log))


def flag_failures(obs, mask, pred_m, t_min=8, k_sigma=6.0):
    """Truth-free SMC failure flag: an episode is flagged if, on any visible step t >= t_min, the filter's own
    one-step predictive mean misses the observation by more than k_sigma observation-noise SDs in either
    coordinate. (Reproduces the track-2 flag exactly on the test split: 50/600 episodes.)"""
    vis = mask < 0.5
    z = (np.abs(obs - pred_m[..., :2]) / SIG).max(-1)
    return ((z > k_sigma) & vis)[:, t_min:].any(1)


def filter_quality(states, res, keep=None, t_min=8):
    """Coverage and calibration of the SMC belief against the true state (needs truth; a check, not an input)."""
    keep = np.ones(len(states), bool) if keep is None else keep
    S = states[keep][:, t_min:].reshape(-1, 5)
    pm = res['post_m'][keep][:, t_min:].reshape(-1, 5); pv = res['post_v'][keep][:, t_min:].reshape(-1, 5)
    pit = res['pit'][keep][:, t_min:].reshape(-1, 5)
    err = ((pm - S) ** 2).mean(0)
    return dict(bayes_r2=(1 - err / S.var(0)).tolist(), var_over_mse=(pv.mean(0) / err).tolist(),
                cov90=((pit > 0.05) & (pit < 0.95)).mean(0).tolist(), cov50=((pit > 0.25) & (pit < 0.75)).mean(0).tolist(),
                n_episodes=int(keep.sum()))


if __name__ == '__main__':
    split = sys.argv[1]; n_ep = int(sys.argv[2]); n_part = int(sys.argv[3]); km = int(sys.argv[4]); out = sys.argv[5]
    data = P.load_data('experiments/out/data.npz')
    dd = {k: v[:n_ep] for k, v in data[split].items()}
    mu_r = P.MU_TRAIN if split != 'heldout' else P.MU_HELDOUT
    rng = np.random.default_rng(11); t0 = time.time(); B = 25; parts = []
    for i in range(0, n_ep, B):
        parts.append(run_smc({k: v[i:i + B] for k, v in dd.items()}, mu_r, n_part, km, rng))
        print(i, round(time.time() - t0, 1), flush=True)
    res = {k: np.concatenate([p[k] for p in parts]) for k in ['post_m', 'post_v', 'pred_m', 'pred_v', 'pit']}
    res['flag'] = flag_failures(dd['obs'], dd['mask'], res['pred_m'])
    np.savez_compressed(out, **res)
    print('time', time.time() - t0, 'flagged', int(res['flag'].sum()))
    print('all', filter_quality(dd['states'], res))
    print('unflagged', filter_quality(dd['states'], res, ~res['flag']))
