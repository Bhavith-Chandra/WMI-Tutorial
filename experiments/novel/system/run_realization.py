"""Method 1 on PushBall: imagined realization audit + free-forced pole consistency + x/y anisotropy checks.
Starts: filtered state at T0=20 (test: mu in [0.5,2]; heldout: mu in [2.5,3.5]); gate: true zero-action rollout and
start at least 0.06 from every wall for K=12 steps (pushes of size <= 0.6 move the ball < 0.04 in 12 steps).
World Markov parameters: analytic (checked against simulator finite differences in the oracle tests)."""
import json
from common_sys import *

T0, K = 20, 12
OUTJ = f'{OUT}/novel_system_parts/realization.json'


def gate(ep):
    S0 = ep['states'][:, T0]; St, _ = C.rollout_np(S0, np.zeros((len(S0), K, 2)))
    ok = (wall_dist(St[..., :2]) > 0.06).all(1) & (wall_dist(S0[:, :2]) > 0.06)
    return np.where(ok)[0], St


def free_velocity(P):
    """P (N, K, 2) imagined/true positions at steps 1..K -> per-step displacement (N, K-1, 2)."""
    return np.diff(P, axis=1)


def free_pole(Vf, floor=0.004):
    """Per-start free pole: order-2 Ho-Kalman on each axis' free displacement sequence with |first value| >= floor,
    averaged over valid axes."""
    out = np.full(len(Vf), np.nan)
    for i, v in enumerate(Vf):
        ps = []
        for ax in range(2):
            if abs(v[0, ax]) >= floor:
                d, _ = R.dominant_pole(v[:, ax], 2); ps.append(np.real(d))
        if ps: out[i] = np.mean(ps)
    return out


def per_model(name, m, ep, split_name):
    idx, St = gate(ep); s0 = ep['states'][idx, T0]; mu = s0[:, 4]
    h = filtered(m, ep, idx, T0)
    G, Y0 = R.imagined_markov(step_t(m), read_t(m), h, K, 2)
    rows = [R.realization_summary(G[i]) for i in range(len(idx))]
    rec = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    gt = R.pushball_markov_true(mu, K)
    diag = 0.5 * (G[:, :, 0, 0] + G[:, :, 1, 1])
    rec['rel_markov_err'] = np.linalg.norm(G[:, :, [0, 1], [0, 1]] - gt[:, :, None], axis=(1, 2)) / (np.sqrt(2) * np.linalg.norm(gt, axis=1))
    rec['gK_ratio'] = diag[:, -1] / gt[:, -1]
    rec['log_x_over_true'] = np.log(np.abs(np.linalg.norm(G[:, :, 0, 0], axis=1)) / np.linalg.norm(gt, axis=1))
    rec['log_y_over_true'] = np.log(np.abs(np.linalg.norm(G[:, :, 1, 1], axis=1)) / np.linalg.norm(gt, axis=1))
    rec['log_x_over_y'] = rec['log_x_over_true'] - rec['log_y_over_true']
    rec['mu_true'] = mu
    # free pathway (zero-action imagination)
    rec['mu_free'] = (1 - free_pole(free_velocity(Y0))) / DT
    rec['dmu_forced_minus_free'] = rec['mu_forced'] - rec['mu_free']
    # geometry for the anisotropy checks
    rec['band_dist'] = np.abs(np.concatenate([s0[:, None, 0], St[idx, :, 0]], 1) - 0.5).min(1) if not name.startswith('yband') else \
        np.abs(np.concatenate([s0[:, None, 1], St[idx, :, 1]], 1) - 0.5).min(1)
    rec['never_occluded'] = (ep['mask'][idx, :T0 + 1].sum(1) == 0).astype(float)
    extra = {}
    if name.startswith('trained') and split_name == 'test':
        G8, _ = R.imagined_markov(step_t(m), read_t(m), h, K, 2, gain=0.8)
        rec['lesion_ratio'] = np.median(G8[:, :, [0, 1], [0, 1]] / G[:, :, [0, 1], [0, 1]], axis=(1, 2))
        G8s = [R.realization_summary(G8[i]) for i in range(len(idx))]
        rec['lesion_g1'] = np.array([r['g1'] for r in G8s])
        rec['lesion_hsv2'] = np.array([r['hsv2'] for r in G8s])
        # local linearity: finite push of size A at a_0 on each axis vs the autodiff Markov parameters
        with torch.no_grad():
            base = m.dec(m.imagine(h, torch.zeros(len(idx), K, 2))).numpy()
            lin = []
            for amp in (0.3, 0.6):
                r = []
                for ax in range(2):
                    a = torch.zeros(len(idx), K, 2); a[:, 0, ax] = amp
                    resp = (m.dec(m.imagine(h, a)).numpy() - base)[:, :, ax] / amp
                    r.append(np.linalg.norm(resp, axis=1) / np.linalg.norm(G[:, :, ax, ax], axis=1))
                lin.append(np.mean(r, 0))
        rec['linearity_0.3'] = lin[0]; rec['linearity_0.6'] = lin[1]
        # time invariance: response to a_1 (re-indexed) vs response to a_0
        G1, _ = R.imagined_markov(step_t(m), read_t(m), h, K, 2, at=1)
        rec['shift_invariance_err'] = np.linalg.norm((G1 - G)[:, :K - 1, [0, 1], [0, 1]], axis=(1, 2)) / np.linalg.norm(G[:, :K - 1, [0, 1], [0, 1]], axis=(1, 2))
    return idx, rec


def sim_step(mu_free_fac=1.0, mu_forced_fac=1.0):
    """Planted numpy 'models' on PushBall (no walls; starts are gated): free and forced velocity components with
    their own frictions. (1, 1) = the world; (1, 2) = planted two-physics model; (0.5, 0.5) = consistent wrong friction."""
    def step(z, a):
        x, y, uf, wf, uF, wF, mu = [z[:, i] for i in range(7)]
        df, dF = 1 - mu_free_fac * mu * DT, 1 - mu_forced_fac * mu * DT
        uf, wf = df * uf, df * wf; uF, wF = dF * uF + DT * a[:, 0], dF * wF + DT * a[:, 1]
        x, y = x + DT * (uf + uF), y + DT * (wf + wF)
        return np.stack([x, y, uf, wf, uF, wF, mu], 1), None
    return step


def per_sim(ep, fac):
    idx, St = gate(ep); s0 = ep['states'][idx, T0]; mu = s0[:, 4]
    z0 = np.concatenate([s0[:, :2], s0[:, 2:4], np.zeros((len(idx), 2)), mu[:, None]], 1)
    step = sim_step(*fac); rd = lambda z: z[:, :2]
    G = R.world_markov_fd(step, z0, K, 2, rd, eps=1e-3)
    z = z0.copy(); P = []
    for k in range(K):
        z, _ = step(z, np.zeros((len(z), 2))); P.append(z[:, :2])
    P = np.stack(P, 1)
    rows = [R.realization_summary(G[i]) for i in range(len(idx))]
    rec = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    rec['mu_free'] = (1 - free_pole(free_velocity(P))) / DT; rec['mu_true'] = mu
    rec['dmu_forced_minus_free'] = rec['mu_forced'] - rec['mu_free']
    gt = R.pushball_markov_true(mu, K)
    rec['rel_markov_err'] = np.linalg.norm(G[:, :, [0, 1], [0, 1]] - gt[:, :, None], axis=(1, 2)) / (np.sqrt(2) * np.linalg.norm(gt, axis=1))
    rec['mu_forced_over_true'] = rec['mu_forced'] / mu; rec['mu_free_over_true'] = rec['mu_free'] / mu
    return rec


def summarise(rec, keys, fn=np.median):
    return {k: boot_stat(rec[k], fn) for k in keys if k in rec}


KEYS = ['g1', 'g1_x', 'g1_y', 'rel_markov_err', 'gK_ratio', 'cross_axis', 'hsv1', 'hsv2', 'hsv3', 'hsv4', 'hsv5', 'hsv6',
        'pole_forced_x', 'pole_forced_y', 'pole2_forced_x', 'pole2_forced_y', 'mu_forced', 'mu_free', 'dmu_forced_minus_free',
        'log_x_over_y', 'log_x_over_true', 'log_y_over_true', 'lesion_ratio', 'lesion_g1', 'lesion_hsv2',
        'linearity_0.3', 'linearity_0.6', 'shift_invariance_err', 'mu_true']

if __name__ == '__main__':
    out = {'T0': T0, 'K': K, 'models': {}}
    raw = {}
    for name, path in model_paths_all().items():
        m = load(path)
        for sp in ['test', 'heldout']:
            ep = data_for(name, sp)
            idx, rec = per_model(name, m, ep, sp)
            raw[(name, sp)] = rec
            S = summarise(rec, KEYS)
            S['n'] = int(len(idx))
            S['corr_mu_forced_true'] = float(np.corrcoef(rec['mu_forced'][np.isfinite(rec['mu_forced'])], rec['mu_true'][np.isfinite(rec['mu_forced'])])[0, 1])
            ok = np.isfinite(rec['mu_free'])
            S['corr_mu_free_true'] = float(np.corrcoef(rec['mu_free'][ok], rec['mu_true'][ok])[0, 1]); S['n_free'] = int(ok.sum())
            S['mean_log_x_over_y'] = boot_stat(rec['log_x_over_y'], np.mean)
            S['median_abs_log_x_over_y'] = boot_stat(np.abs(rec['log_x_over_y']), np.median)
            # anisotropy strata
            far = rec['band_dist'] > 0.2; near = rec['band_dist'] < 0.1; nocc = rec['never_occluded'] > 0
            for tag, msk in [('far_never_occ', far & nocc), ('near', near), ('occluded_history', ~nocc)]:
                S[f'hsv2_{tag}'] = boot_stat(rec['hsv2'][msk]); S[f'mean_log_x_over_y_{tag}'] = boot_stat(rec['log_x_over_y'][msk], np.mean)
                S[f'n_{tag}'] = int(msk.sum())
            out['models'][f'{name}|{sp}'] = S
            print(name, sp, len(idx), {k: np.round(S[k][0], 3) for k in ['g1', 'rel_markov_err', 'hsv2', 'hsv3', 'hsv5', 'mu_forced', 'mu_free', 'mean_log_x_over_y'] if k in S}, flush=True)
    sims = {}
    for nm, fac in [('world', (1.0, 1.0)), ('planted_two_physics', (1.0, 2.0)), ('planted_wrong_friction', (0.5, 0.5))]:
        for sp in ['test', 'heldout']:
            rec = per_sim(split(sp), fac)
            sims[f'{nm}|{sp}'] = {k: boot_stat(rec[k]) for k in ['g1', 'rel_markov_err', 'hsv2', 'hsv3', 'hsv5', 'mu_forced', 'mu_free',
                                                              'dmu_forced_minus_free', 'mu_forced_over_true', 'mu_free_over_true', 'mu_true']}
            sims[f'{nm}|{sp}']['max_abs_err_mu_forced_over_true_minus_fac'] = float(np.nanmax(np.abs(rec['mu_forced_over_true'] - fac[1])))
            sims[f'{nm}|{sp}']['max_abs_err_mu_free_over_true_minus_fac'] = float(np.nanmax(np.abs(rec['mu_free_over_true'] - fac[0])))
            print(nm, sp, {k: np.round(v[0], 4) for k, v in sims[f'{nm}|{sp}'].items() if isinstance(v, list)}, flush=True)
    out['simulators'] = sims
    # across-seed headlines (trained s0-2), two-level bootstrap
    H = {}
    for sp in ['test', 'heldout']:
        recs = [raw[(f'trained_s{s}', sp)] for s in range(3)]
        for k in ['g1', 'rel_markov_err', 'hsv2', 'hsv3', 'hsv4', 'hsv5', 'cross_axis', 'mu_forced', 'mu_free', 'dmu_forced_minus_free', 'mu_true', 'pole2_forced_x', 'pole2_forced_y']:
            H[f'{k}|{sp}'] = two_level([r[k] for r in recs])
        H[f'mean_log_x_over_y|{sp}'] = two_level([r['log_x_over_y'] for r in recs], np.mean)
        H[f'median_abs_log_x_over_y|{sp}'] = two_level([np.abs(r['log_x_over_y']) for r in recs])
    for k in ['lesion_ratio', 'linearity_0.3', 'linearity_0.6', 'shift_invariance_err']:
        H[f'{k}|test'] = two_level([raw[(f'trained_s{s}', 'test')][k] for s in range(3)])
    out['across_seeds'] = H
    np.savez_compressed(f'{OUT}/novel_system_parts/realization_raw.npz', **{f'{a}|{b}|{k}': v for (a, b), r in raw.items() for k, v in r.items()})
    json.dump(out, open(OUTJ, 'w'), indent=1)
    print(json.dumps(H, indent=0))
