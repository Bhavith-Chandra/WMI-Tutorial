"""Near-Bayes-optimal belief for PushBall via a particle filter on the true simulator.
Saves posterior mean/var of (x,y,u,w,mu) after each o_t, and the one-step predictive mean of position
for o_{t+1} given a_t (before seeing o_{t+1}).  Usage: python belief_pf.py [N_EP] [N_PART]
Roughening jitter keeps particle diversity (the true dynamics are noise-free), so this is an
approximation to the Bayes filter; its calibration is checked by PIT/coverage in the output."""
import sys, time, numpy as np
import common as C
from train import load_data

OUT = 'experiments/out'
N_EP = int(sys.argv[1]) if len(sys.argv) > 1 else 600
NP = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
JIT = np.array([2e-4, 2e-4, 3e-3, 3e-3, 4e-3])   # roughening std per variable after resampling
SIG = C.OBS_NOISE
import os; A_LW = float(os.environ.get("A_LW", 0.9))
rng = np.random.default_rng(7)


def loglik(P, o, m):
    """P (E,N,5) particles, o (E,2), m (E,) mask. Occlusion is informative (x in band iff masked)."""
    inband = (P[..., 0] >= C.OCC_BAND[0]) & (P[..., 0] <= C.OCC_BAND[1])
    ll = -0.5 * (((P[..., :2] - o[:, None]) / SIG) ** 2).sum(-1)
    vis = (m < 0.5)[:, None]
    ll = np.where(vis, np.where(inband, -1e9, ll), np.where(inband, 0.0, -1e9))
    return ll


def resample(P, logw, a=A_LW):
    """Systematic resampling every step + Liu-West kernel move (shrink toward the weighted mean and
    jitter with h^2 * posterior covariance, h^2 = 1 - a^2), which keeps particle diversity at the
    posterior's own scale; the noise-free dynamics would otherwise collapse the cloud."""
    E, N, _ = P.shape
    w = np.exp(logw - logw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    ess = 1.0 / (w ** 2).sum(1)
    m = (w[..., None] * P).sum(1, keepdims=True)
    Xc = P - m
    Cov = np.einsum('en,eni,enj->eij', w, Xc, Xc) + 1e-12 * np.eye(5)
    L = np.linalg.cholesky(Cov)
    u0 = rng.random((E, 1)); pos = (u0 + np.arange(N)[None]) / N
    cw = np.cumsum(w, 1); cw[:, -1] = 1.0
    ind = np.stack([np.searchsorted(cw[i], pos[i]) for i in range(E)])
    out = np.take_along_axis(P, ind[..., None], 1)
    out = a * out + (1 - a) * m + np.sqrt(1 - a * a) * np.einsum('eij,enj->eni', L, rng.normal(size=out.shape))
    out[..., 4] = np.clip(out[..., 4], *C.MU_TRAIN)
    return out, np.zeros_like(logw), ess


def wstats(P, logw):
    w = np.exp(logw - logw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    m = (w[..., None] * P).sum(1); v = (w[..., None] * (P - m[:, None]) ** 2).sum(1)
    return m, v, w


def run(d, mu_range=C.MU_TRAIN):
    obs, mask, acts, S = d['obs'], d['mask'], d['actions'], d['states']
    E, T = mask.shape
    P = np.zeros((E, NP, 5))
    P[..., 0:2] = rng.uniform(0.1, 0.9, (E, NP, 2))
    vis0 = mask[:, 0] < 0.5
    P[vis0, :, 0:2] = obs[vis0, 0][:, None] + rng.normal(0, SIG, (vis0.sum(), NP, 2))  # proposal = likelihood
    P[..., 2:4] = rng.normal(0, C.V0_STD, (E, NP, 2)); P[..., 4] = rng.uniform(*mu_range, (E, NP))
    lw = np.where(vis0[:, None], np.where(((P[..., :2] >= 0.1) & (P[..., :2] <= 0.9)).all(-1) &
                                          ~((P[..., 0] >= .45) & (P[..., 0] <= .55)), 0.0, -1e9),
                  loglik(P, obs[:, 0], mask[:, 0]))
    post_m = np.zeros((E, T, 5)); post_v = np.zeros((E, T, 5)); pred_m = np.zeros((E, T, 5)); pit = np.zeros((E, T, 5))
    ess_log = []
    for t in range(T):
        if t > 0:
            P, lw, ess = resample(P, lw); ess_log.append(ess.mean())
            P, _ = C.step_np(P, acts[:, t - 1][:, None])
            pm, _, _ = wstats(P, lw); pred_m[:, t] = pm         # predictive mean of s_t given o_{<t}
            lw = lw + loglik(P, obs[:, t], mask[:, t])
        m, v, w = wstats(P, lw); post_m[:, t] = m; post_v[:, t] = v
        pit[:, t] = (w[..., None] * (P <= S[:, t][:, None])).sum(1)
    return dict(post_m=post_m, post_v=post_v, pred_m=pred_m, pit=pit, ess=np.array(ess_log))


if __name__ == '__main__':
    data = load_data(); te = {k: v[:N_EP] for k, v in data['test'].items()}
    t0 = time.time(); res = {}
    B = 50
    parts = [run({k: v[i:i + B] for k, v in te.items()}) for i in range(0, N_EP, B)]
    res = {k: np.concatenate([p[k] for p in parts]) for k in ['post_m', 'post_v', 'pred_m', 'pit']}
    res['ess'] = np.mean([p['ess'] for p in parts], 0)
    np.savez_compressed(f'{OUT}/belief_pf_test.npz', **res)
    S = te['states']; sl = slice(8, None)
    err = ((res['post_m'] - S) ** 2)[:, sl].reshape(-1, 5).mean(0)
    var = S[:, sl].reshape(-1, 5).var(0)
    pit = res['pit'][:, sl].reshape(-1, 5)
    cov = ((pit > 0.05) & (pit < 0.95)).mean(0)
    print('time', time.time() - t0)
    print('PF R2 (x,y,u,w,mu):', np.round(1 - err / var, 4))
    print('mean post var / MSE (calib ratio):', np.round(res['post_v'][:, sl].reshape(-1, 5).mean(0) / err, 3))
    print('90% central coverage:', np.round(cov, 3))
    print('mean ESS', res['ess'].mean())
