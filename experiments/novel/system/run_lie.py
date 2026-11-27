"""Optional method 4 (Lie audit) on PushBall with WORLD-normalised residuals, run to decide admission.
Residual of generator X on the decoded K-step imagination Y = D o T^K o filter:  R_X = d/de [g_e^{-1} Y(g_e o, g_e a)],
normalised by the generator's action on the TRUE future outputs, S_X = L (y_true - c) + t (not on the model's own
outputs, which lets a constant-output model fake symmetries). Windows: test episodes whose states t in [T0-8, T0+K]
stay >= 0.1 from walls. Same code on the simulator (isotropic = exact symmetry) and on a planted anisotropic simulator."""
import json
from common_sys import *

T0, KL, EPS = 24, 8, 1e-3
GENS = {'tx': (np.zeros((2, 2)), np.array([1., 0])), 'ty': (np.zeros((2, 2)), np.array([0., 1])),
        'rot': (np.array([[0., -1], [1, 0]]), np.zeros(2)), 'sx': (np.array([[1., 0], [0, 0]]), np.zeros(2)),
        'sy': (np.array([[0., 0], [0, 1]]), np.zeros(2)), 'shear': (np.array([[0., 1], [1, 0]]), np.zeros(2))}
CEN = np.array([0.5, 0.5])


def transformed_inputs(st, acts, Lm, tv, e):
    G = np.eye(2) + e * Lm
    pos = CEN + (st[..., :2] - CEN) @ G.T + e * tv
    vel = st[..., 2:4] @ G.T
    msk = ((pos[..., 0] >= C.OCC_BAND[0]) & (pos[..., 0] <= C.OCC_BAND[1])).astype(float)
    return pos, vel, msk, acts @ G.T, G


def residuals(predict, st, acts, ytrue):
    R, S = [], []
    for nm, (Lm, tv) in GENS.items():
        outs = []
        for e in (EPS, -EPS):
            pos, vel, msk, a, G = transformed_inputs(st, acts, Lm, tv, e)
            y = predict(pos, vel, msk, a)
            outs.append(CEN + (y - CEN - e * tv) @ np.linalg.inv(G).T)
        R.append(((outs[0] - outs[1]) / (2 * EPS)).reshape(len(st), -1))
        S.append(((ytrue - CEN) @ Lm.T + tv).reshape(len(st), -1))
    return np.stack(R, -1), np.stack(S, -1)


def model_predict(m):
    def f(pos, vel, msk, a):
        obs = pos * (1 - msk[..., None])
        with torch.no_grad():
            h = m.filter(C.to_t(obs[:, :T0 + 1]), C.to_t(msk[:, :T0 + 1]), C.to_t(a[:, :T0 + 1]))[:, -1]
            return m.dec(m.imagine(h, C.to_t(a[:, T0:T0 + KL]))).numpy()
    return f


def sim_predict(mu_scale=(1.0, 1.0)):
    def f(pos, vel, msk, a):
        s = np.concatenate([pos[:, T0], vel[:, T0], np.zeros((len(pos), 1))], 1); mu = MU.copy(); P = []
        for k in range(KL):
            u = (1 - mu_scale[0] * mu * DT) * s[:, 2] + a[:, T0 + k, 0] * DT; w = (1 - mu_scale[1] * mu * DT) * s[:, 3] + a[:, T0 + k, 1] * DT
            s = np.stack([s[:, 0] + u * DT, s[:, 1] + w * DT, u, w, s[:, 4]], 1); P.append(s[:, :2])
        return np.stack(P, 1)
    return f


def summarise(R, S):
    per = np.sqrt((R ** 2).sum((0, 1)) / (S ** 2).sum((0, 1)))
    # per-window ratios for intervals
    pw = np.sqrt((R ** 2).sum(1) / (S ** 2).sum(1))       # (n, 6)
    return {g: dict(pooled=float(per[i]), median_window=boot_stat(pw[:, i])) for i, g in enumerate(GENS)}, pw


if __name__ == '__main__':
    te = split('test'); st_all = te['states']
    gate = (wall_dist(st_all[:, T0 - 8:T0 + KL + 1, :2]) > 0.1).all(1)
    idx = np.where(gate)[0][:150]; st = st_all[idx]; acts = te['actions'][idx]; MU = st[:, T0, 4]
    ytrue = st[:, T0 + 1:T0 + KL + 1, :2]
    out = dict(n=int(len(idx)), T0=T0, K=KL, sims={}, models={})
    for nm, sc in [('world', (1.0, 1.0)), ('planted_anisotropic_friction', (0.5, 1.5))]:
        R_, S_ = residuals(sim_predict(sc), st, acts, ytrue); out['sims'][nm], _ = summarise(R_, S_)
        print(nm, {g: round(v['pooled'], 3) for g, v in out['sims'][nm].items()}, flush=True)
    pws = {}
    for name, path in model_paths().items():
        if not (name.startswith('trained') or name.startswith('untrained')): continue
        m = load(path); R_, S_ = residuals(model_predict(m), st, acts, ytrue)
        out['models'][name], pws[name] = summarise(R_, S_)
        # accuracy of the imagination on these windows (needed to read a small residual)
        y = model_predict(m)(st[..., :2], st[..., 2:4], ((st[..., 0] >= C.OCC_BAND[0]) & (st[..., 0] <= C.OCC_BAND[1])).astype(float), acts)
        out['models'][name]['rel_rollout_err'] = float(np.linalg.norm(y - ytrue) / np.linalg.norm(ytrue - ytrue.mean((0, 1))))
        print(name, {g: round(v['pooled'], 3) for g, v in out['models'][name].items() if isinstance(v, dict)}, out['models'][name]['rel_rollout_err'], flush=True)
    out['across_seeds_trained'] = {g: two_level([pws[f'trained_s{s}'][:, i] for s in range(3)]) for i, g in enumerate(GENS)}
    out['across_seeds_untrained'] = {g: two_level([pws[f'untrained_s{s}'][:, i] for s in range(3)]) for i, g in enumerate(GENS)}
    json.dump(out, open(f'{OUT}/novel_system_parts/lie.json', 'w'), indent=1)
    print(json.dumps(out['across_seeds_trained']), json.dumps(out['across_seeds_untrained']))
