"""Bayes-optimal belief for PushBall by resample-move SMC over the static unknowns theta=(x0,y0,u0,w0,mu).
PushBall's dynamics are noise-free given theta and the logged actions, so p(s_t | o_<=t) is the pushforward
of p(theta | o_<=t). Each step: reweight by the new likelihood, resample, then K random-walk Metropolis moves
targeting p(theta | o_<=t) exactly (trajectory recomputed from t=0). Asymptotically exact (no artificial noise).
Saves posterior mean/var of s_t, one-step predictive mean of s_t given o_<t, and PIT of the true state.
Usage: python belief_smc.py SPLIT N_EP N_PART K_MOVES"""
import sys, time, numpy as np
import common as C
from train import load_data

OUT = 'experiments/out'
SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'test'
N_EP = int(sys.argv[2]) if len(sys.argv) > 2 else 600
NP = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
KM = int(sys.argv[4]) if len(sys.argv) > 4 else 3
SIG = C.OBS_NOISE
rng = np.random.default_rng(11)
MU_R = C.MU_TRAIN if SPLIT != 'heldout' else C.MU_HELDOUT


def loglik(P, o, m):
    inband = (P[..., 0] >= C.OCC_BAND[0]) & (P[..., 0] <= C.OCC_BAND[1])
    ll = -0.5 * (((P[..., :2] - o[:, None]) / SIG) ** 2).sum(-1)
    vis = (m < 0.5)[:, None]
    return np.where(vis, np.where(inband, -1e12, ll), np.where(inband, 0.0, -1e12))


def logprior(th):
    ok = ((th[..., 0:2] >= 0.1) & (th[..., 0:2] <= 0.9)).all(-1) & (th[..., 4] >= MU_R[0]) & (th[..., 4] <= MU_R[1])
    return np.where(ok, -0.5 * (th[..., 2:4] ** 2).sum(-1) / C.V0_STD ** 2, -1e12)


def traj(th, acts, t):
    """states s_0..s_t for particles th (E,N,5); acts (E,T,2)."""
    s = th.copy(); out = [s]
    for tau in range(t):
        s, _ = C.step_np(s, acts[:, tau][:, None]); out.append(s)
    return out


def logpost(th, obs, mask, acts, t):
    lp = logprior(th)
    for tau, s in enumerate(traj(th, acts, t)):
        lp = lp + loglik(s, obs[:, tau], mask[:, tau])
    return lp


def norm_w(lw):
    w = np.exp(lw - lw.max(1, keepdims=True)); return w / w.sum(1, keepdims=True)


def run(d):
    obs, mask, acts, S = d['obs'], d['mask'], d['actions'], d['states']
    E, T = mask.shape; N = NP
    th = np.zeros((E, N, 5))
    th[..., 0:2] = rng.uniform(0.1, 0.9, (E, N, 2))
    vis0 = mask[:, 0] < 0.5
    th[vis0, :, 0:2] = obs[vis0, 0][:, None] + rng.normal(0, SIG, (vis0.sum(), N, 2))
    th[~vis0, :, 0] = rng.uniform(*C.OCC_BAND, ((~vis0).sum(), N))   # occluded start: prior restricted to band
    th[..., 2:4] = rng.normal(0, C.V0_STD, (E, N, 2)); th[..., 4] = rng.uniform(*MU_R, (E, N))
    # importance weight = prior * lik / proposal; for visible start the Gaussian terms cancel
    lw = np.where(vis0[:, None], np.where(logprior(th) > -1e11, 0.0, -1e12) +
                  np.where(((th[..., 0] >= .45) & (th[..., 0] <= .55)), -1e12, 0.0),
                  logprior(th) + 0.5 * (th[..., 2:4] ** 2).sum(-1) / C.V0_STD ** 2 + loglik(th, obs[:, 0], mask[:, 0]))
    post_m = np.zeros((E, T, 5)); post_v = np.zeros((E, T, 5)); pred_m = np.zeros((E, T, 5)); pit = np.zeros((E, T, 5))
    acc_log = []
    cur = th.copy()          # current state s_t of each particle
    for t in range(T):
        if t > 0:
            cur, _ = C.step_np(cur, acts[:, t - 1][:, None])
            w = norm_w(lw); pred_m[:, t] = (w[..., None] * cur).sum(1)
            lw = lw + loglik(cur, obs[:, t], mask[:, t])
        # resample
        w = norm_w(lw); ess = 1.0 / (w ** 2).sum(1)
        u0 = rng.random((E, 1)); pos = (u0 + np.arange(N)[None]) / N
        cw = np.cumsum(w, 1); cw[:, -1] = 1.0
        ind = np.stack([np.searchsorted(cw[i], pos[i]) for i in range(E)])
        th = np.take_along_axis(th, ind[..., None], 1); cur = np.take_along_axis(cur, ind[..., None], 1)
        lw = np.zeros((E, N))
        # MH moves on theta, proposal cov from the particle cloud
        lp = logpost(th, obs, mask, acts, t)
        n_moves = KM if ess.min() > N / 10 else 6 * KM     # extra exact MH moves after a degenerate step
        for k in range(n_moves):
            m = th.mean(1, keepdims=True); Xc = th - m
            Cov = np.einsum('eni,enj->eij', Xc, Xc) / N + 1e-14 * np.eye(5)
            L = np.linalg.cholesky(Cov)
            prop = th + (2.38 / np.sqrt(5)) * 0.7 * np.einsum('eij,enj->eni', L, rng.normal(size=th.shape))
            lpp = logpost(prop, obs, mask, acts, t)
            acc = np.log(rng.random((E, N))) < (lpp - lp)
            th = np.where(acc[..., None], prop, th); lp = np.where(acc, lpp, lp); acc_log.append(acc.mean())
        cur = traj(th, acts, t)[-1]
        post_m[:, t] = cur.mean(1); post_v[:, t] = cur.var(1)
        pit[:, t] = (cur <= S[:, t][:, None]).mean(1)
    return dict(post_m=post_m, post_v=post_v, pred_m=pred_m, pit=pit, acc=np.array(acc_log))


if __name__ == '__main__':
    data = load_data(); dd = {k: v[:N_EP] for k, v in data[SPLIT].items()}
    t0 = time.time(); B = 25
    parts = []
    for i in range(0, N_EP, B):
        parts.append(run({k: v[i:i + B] for k, v in dd.items()}))
        print(i, round(time.time() - t0, 1), flush=True)
    res = {k: np.concatenate([p[k] for p in parts]) for k in ['post_m', 'post_v', 'pred_m', 'pit']}
    acc = np.mean([p['acc'].mean() for p in parts])
    np.savez_compressed(f'{OUT}/belief_smc_{SPLIT}.npz', **res)
    S = dd['states']; sl = slice(8, None)
    err = ((res['post_m'] - S) ** 2)[:, sl].reshape(-1, 5).mean(0)
    var = S[:, sl].reshape(-1, 5).var(0)
    pit = res['pit'][:, sl].reshape(-1, 5)
    print('time', time.time() - t0, 'MH acc', acc)
    print('Bayes R2 (x,y,u,w,mu):', np.round(1 - err / var, 4))
    print('mean post var / MSE (1 = calibrated):', np.round(res['post_v'][:, sl].reshape(-1, 5).mean(0) / err, 3))
    print('90% central coverage:', np.round(((pit > 0.05) & (pit < 0.95)).mean(0), 3))
    print('50% central coverage:', np.round(((pit > 0.25) & (pit < 0.75)).mean(0), 3))
