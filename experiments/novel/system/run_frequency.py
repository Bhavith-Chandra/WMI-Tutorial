"""Method 2 on PushBall: imagined frequency response with the excitation-coverage (Ljung) prediction.
Probe: a_j = amp sin(omega j) on one axis for K=40 imagined steps, minus the zero-action rollout; output: per-step
displacement on the same axis; finite-window LS fundamental over k >= burn=12. Starts: filtered states at T0 in
{12, 20, 28} (test split); a start enters probe (omega, axis) only if the true rollouts under +-amp stay >= 0.02 from
every wall. The SAME estimator is applied to the simulator from the true state (world reference), to planted
simulators, and to the models. Intervals: cluster bootstrap over episodes; across seeds: two-level bootstrap."""
import json
from common_sys import *

T0S, K, BURN, AMP = (12, 20, 28), 40, 12, 0.3
OMEGAS = [0.15, 0.3, 0.6, 1.0, 1.5, 2.2, 3.0]


def sim_response(s0, a, mu_fac=1.0):
    """Planted simulator (no walls; gated starts): friction mu_fac * mu. Returns positions (N, K, 2)."""
    s = s0.copy(); s[:, 4] = s[:, 4] * mu_fac; P = []
    for k in range(a.shape[1]):
        s, _ = C.step_np(s, a[:, k]); P.append(s[:, :2])
    return np.stack(P, 1)


@torch.no_grad()
def model_response(m, h, a, gain=1.0):
    return m.dec(m.imagine(h, C.to_t(gain * a))).numpy()


def gate(S0, omega, ax, amp):
    ok = np.ones(len(S0), bool)
    for sg in (1, -1):
        St, _ = C.rollout_np(S0, F.sine_actions(len(S0), K, omega, sg * amp, ax)); ok &= (wall_dist(St[..., :2]) > 0.02).all(1)
    return ok


def run_world_and_sims(te):
    rows = []
    for T0 in T0S:
        S0 = te['states'][:, T0]
        for w in OMEGAS:
            for ax in (0, 1):
                ok = np.where(gate(S0, w, ax, AMP))[0]; s0 = S0[ok]
                a = F.sine_actions(len(ok), K, w, AMP, ax); z = np.zeros_like(a)
                base = sim_response(s0, z)
                Hw = F.frf_from_response((sim_response(s0, a) - base)[:, :, ax], w, AMP, BURN)
                Hex = F.pushball_frf_exact(s0[:, 4], w)
                Hh = F.frf_from_response((sim_response(s0, a, 0.5) - sim_response(s0, z, 0.5))[:, :, ax], w, AMP, BURN)
                H2 = F.frf_from_response((sim_response(s0, a, 2.0) - sim_response(s0, z, 2.0))[:, :, ax], w, AMP, BURN)
                d = 1 - s0[:, 4] * DT; e = np.exp(-1j * w)
                ex_h = (1 - d * e) / (1 - (1 - 0.5 * s0[:, 4] * DT) * e); ex_2 = (1 - d * e) / (1 - (1 - 2 * s0[:, 4] * DT) * e)
                rows.append(dict(T0=T0, omega=w, axis=ax, ep=ok, mu=s0[:, 4], Hw=Hw, Hex=Hex, Hhalf=Hh, H2=H2, ex_half=ex_h, ex_2=ex_2))
    return rows


def run_model(m, te, world_rows, lesion=False):
    out = []; cache = {}
    for r in world_rows:
        T0, w, ax, ok = r['T0'], r['omega'], r['axis'], r['ep']
        if T0 not in cache:
            cache[T0] = filtered(m, te, np.arange(len(te['states'])), T0)
        h = cache[T0][ok]
        a = F.sine_actions(len(ok), K, w, AMP, ax); z = np.zeros_like(a)
        base = model_response(m, h, z)
        Hm = F.frf_from_response((model_response(m, h, a) - base)[:, :, ax], w, AMP, BURN)
        Hc = F.frf_from_response((model_response(m, h, a) - base)[:, :, 1 - ax], w, AMP, BURN)   # cross-axis lever
        rec = dict(Hm=Hm, Hcross=Hc)
        # linearity at double amplitude, on starts that stay off the walls for it
        ok2 = gate(te['states'][ok, T0], w, ax, 2 * AMP)
        H2a = F.frf_from_response((model_response(m, h, 2 * a) - base)[:, :, ax], w, 2 * AMP, BURN)
        rec['lin'] = np.where(ok2, np.abs(H2a / Hm), np.nan)
        if lesion:
            rec['Hles'] = F.frf_from_response((model_response(m, h, a, 0.8) - base)[:, :, ax], w, AMP, BURN)
        out.append(rec)
    return out


def logerr(Hm, Hw): return np.abs(np.log(Hm / Hw))   # complex log error: sqrt(log-gain^2 + phase^2)


if __name__ == '__main__':
    te = split('test')
    W = run_world_and_sims(te)
    res = dict(T0S=T0S, K=K, burn=BURN, amp=AMP, omegas=OMEGAS, phi_ar1_normalised=F.ar1_spectrum(np.array(OMEGAS), C.ACT_RHO).tolist(),
               phi_white_over_ar1=(1.0 / F.ar1_spectrum(np.array(OMEGAS), C.ACT_RHO, normalize=False)).tolist(), world={}, models={})
    for w in OMEGAS:
        rr = [r for r in W if r['omega'] == w]
        Hw = np.concatenate([r['Hw'] for r in rr]); Hex = np.concatenate([r['Hex'] for r in rr]); g = np.concatenate([r['ep'] for r in rr])
        res['world'][str(w)] = dict(n=int(len(Hw)), n_episodes=int(len(np.unique(g))),
            estimator_vs_exact_gain=boot_cluster(np.abs(Hw / Hex), g), estimator_vs_exact_phase=boot_cluster(np.angle(Hw / Hex), g),
            planted_half_friction_gain=boot_cluster(np.abs(np.concatenate([r['Hhalf'] for r in rr]) / Hw), g),
            planted_half_friction_exact_gain=boot_cluster(np.abs(np.concatenate([r['ex_half'] for r in rr])), g),
            planted_double_friction_gain=boot_cluster(np.abs(np.concatenate([r['H2'] for r in rr]) / Hw), g),
            planted_double_friction_exact_gain=boot_cluster(np.abs(np.concatenate([r['ex_2'] for r in rr])), g),
            planted_half_max_abs_dev_from_exact=float(np.max(np.abs(np.concatenate([r['Hhalf'] for r in rr]) / Hw - np.concatenate([r['ex_half'] for r in rr])))),
            planted_double_max_abs_dev_from_exact=float(np.max(np.abs(np.concatenate([r['H2'] for r in rr]) / Hw - np.concatenate([r['ex_2'] for r in rr])))))
    raw = {}
    for name, path in model_paths_all().items():
        if name.startswith('yband'): continue
        m = load(path); M = run_model(m, te, W, lesion=name.startswith('trained'))
        res['models'][name] = {}
        raw[name] = {}
        for w in OMEGAS:
            ii = [i for i, r in enumerate(W) if r['omega'] == w]
            Hw = np.concatenate([W[i]['Hw'] for i in ii]); Hm = np.concatenate([M[i]['Hm'] for i in ii]); g = np.concatenate([W[i]['ep'] for i in ii])
            Hc = np.concatenate([M[i]['Hcross'] for i in ii]); lin = np.concatenate([M[i]['lin'] for i in ii])
            rho = Hm / Hw
            S = dict(gain_ratio=boot_cluster(np.abs(rho), g), phase_err=boot_cluster(np.angle(rho), g), log_err=boot_cluster(logerr(Hm, Hw), g),
                     cross_over_direct=boot_cluster(np.abs(Hc / Hm), g), linearity_2A=boot_cluster(lin, g), n=int(len(Hw)))
            if 'Hles' in M[ii[0]]:
                S['lesion_ratio'] = boot_cluster(np.abs(np.concatenate([M[i]['Hles'] for i in ii]) / Hm), g)
            res['models'][name][str(w)] = S
            raw[name][w] = (logerr(Hm, Hw), np.abs(rho), np.angle(rho), g)
        print(name, [round(res['models'][name][str(w)]['gain_ratio'][0], 3) for w in OMEGAS], [round(res['models'][name][str(w)]['phase_err'][0], 2) for w in OMEGAS], flush=True)
    # across trained AR(1) seeds, per omega; cross-seed spread; decisive white-noise comparison
    A = {}
    for w in OMEGAS:
        for q, j in (('log_err', 0), ('gain_ratio', 1), ('phase_err', 2)):
            A[f'{q}|{w}'] = two_level_cluster([raw[f'trained_s{s}'][w][j] for s in range(3)], [raw[f'trained_s{s}'][w][3] for s in range(3)])
        A[f'seed_spread_log_gain|{w}'] = float(np.std([np.log(np.median(raw[f'trained_s{s}'][w][1])) for s in range(3)], ddof=1))
    res['across_seeds'] = A
    # Ljung prediction: rank correlation across omega between error and log input spectrum (per seed)
    from scipy.stats import spearmanr
    phi = np.log(F.ar1_spectrum(np.array(OMEGAS), C.ACT_RHO))
    res['spearman_err_vs_logphi'] = {n: float(spearmanr(phi, [np.median(raw[n][w][0]) for w in OMEGAS])[0]) for n in raw if not n.startswith('untrained')}
    # decisive test: high band (2.2, 3.0) and low band (0.15, 0.3) error, white vs AR seeds (pooled bands)
    def band(n, ws):
        return np.concatenate([raw[n][w][0] for w in ws]), np.concatenate([raw[n][w][3] for w in ws])
    D = {}
    for bname, ws in (('high', [2.2, 3.0]), ('mid', [0.6, 1.0, 1.5]), ('low', [0.15, 0.3])):
        if 'white_s0' in raw:
            x, gg = band('white_s0', ws); D[f'white_s0|{bname}'] = boot_cluster(x, gg)
        xs, gs = zip(*[band(f'trained_s{s}', ws) for s in range(3)])
        D[f'ar1_seeds|{bname}'] = two_level_cluster(list(xs), list(gs))
        for s in range(3): D[f'trained_s{s}|{bname}'] = boot_cluster(xs[s], gs[s])
    res['decisive_white_noise'] = D
    json.dump(res, open(f'{OUT}/novel_system_parts/frequency.json', 'w'), indent=1)
    print(json.dumps(D, indent=0)); print(res['spearman_err_vs_logphi'])
