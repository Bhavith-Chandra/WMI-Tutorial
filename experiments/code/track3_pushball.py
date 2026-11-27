"""Track-3 pilots on the PushBall GRU world models (no retraining). Seeds 0-2, trained + untrained twin.
P-M3 spectral (probe-free) friction: ratio of successive latent increments in coasting imagination.
P-M1 conservation: best fixed-coefficient linear charge c.(x,y,u,w,1) along coasting trajectories
       (decoded imagination vs true simulator). World: none exists across episodes (friction varies);
       a model that believes one friction has one -> 'false conservation law'.
P-M2 Lie audit: Lie-derivative residual of decoded K-step imagination under 6 affine generators of the plane
       (acting on observations, velocities and actions), smallest singular values = model's symmetry algebra.
Writes out/track3_pushball.json"""
import os, json, numpy as np, torch
import common as C
from train import load_data
import analysis as A
torch.set_num_threads(int(os.environ.get('THREADS', 4)))
DT = C.DT; T0 = 24; KC = 40; KL = 8
data = load_data(); te = data['test']
rng = np.random.default_rng(0)
res = {}

def wall_dist(p): return np.minimum(np.minimum(p[..., 0], 1 - p[..., 0]), np.minimum(p[..., 1], 1 - p[..., 1]))

# true coasting from s_{T0} (no pushes)
S0 = te['states'][:, T0]; N = len(S0)
Strue, cols = C.rollout_np(S0, np.zeros((N, KC, 2)))
ok = (wall_dist(Strue[..., :2]) > 0.05).all(1) & (wall_dist(S0[:, :2]) > 0.05)
mu = S0[:, 4]

def latent_ratio(Z):
    """Z (n,K+1,H): per-trajectory median of ||dz_{k+1}|| / ||dz_k||."""
    d = np.linalg.norm(np.diff(Z, axis=1), axis=-1)
    r = d[:, 1:] / (d[:, :-1] + 1e-12)
    return np.median(r[:, :20], axis=1)

def charge_fit(P, V):
    """Generalised eigenproblem: minimise intra-trajectory variance / total variance of c.(x,y,u,w).
    P,V: (n,K,2). Returns ratio, coefficients."""
    F = np.concatenate([P, V], -1)                      # (n,K,4)
    Fc = F - F.mean(1, keepdims=True)
    Ci = np.einsum('nki,nkj->ij', Fc, Fc) / Fc.shape[0] / Fc.shape[1]
    Ft = F.reshape(-1, 4); Ct = np.cov(Ft.T)
    from scipy.linalg import eigh
    w, U = eigh(Ci, Ct)
    return w, U

out = {'n_coast_ok': int(ok.sum())}
# world charges (finite-difference velocities from true positions, as for the model)
Pw = np.concatenate([S0[:, None, :2], Strue[..., :2]], 1)[ok]; Vw = np.diff(Pw, axis=1) / DT; Pw = Pw[:, 1:]
ww, Uw = charge_fit(Pw[:, 1:], Vw[:, 1:])
out['world'] = dict(charge_ratio_spectrum=ww.round(5).tolist(), best_charge=(Uw[:, 0] / np.abs(Uw[:, 0]).max()).round(4).tolist())
# fixed-mu worlds as planted positives (a world with one friction has an exact fixed-coefficient charge)
for mu_fix in [0.9, 1.27]:
    Sf = S0.copy(); Sf[:, 4] = mu_fix; Sft, _ = C.rollout_np(Sf, np.zeros((N, KC, 2)))
    okf = ok & (wall_dist(Sft[..., :2]) > 0.05).all(1)
    Pf = np.concatenate([S0[okf, None, :2], Sft[okf, :, :2]], 1); Vf = np.diff(Pf, axis=1) / DT; Pf = Pf[:, 1:]
    wf, Uf = charge_fit(Pf[:, 1:], Vf[:, 1:])
    c = Uf[:, 0]; kap = np.mean([c[2] / c[0], c[3] / c[1]])
    out[f'world_fixed_mu{mu_fix}'] = dict(charge_ratio_spectrum=wf.round(6).tolist(), kappa=float(kap), mu_from_kappa=float(1 / (kap + DT)))

# true-state spectral ratio (positions+velocities, a 'latent' = the state itself)
Zs = np.concatenate([S0[:, None, :4], Strue[..., :4]], 1)[ok]
out['world_spectral_mu_vs_true_corr'] = float(np.corrcoef((1 - latent_ratio(Zs)) / DT, mu[ok])[0, 1])

def lie_residuals(m, idx, eps=1e-3):
    """6 generators of Aff(2) about the table centre c=(0.5,0.5): tx, ty, rot, sx, sy, shear(sym).
    Transform history observations (positions) and velocities are implicit; transform actions by linear part.
    Residual = d/deps [ g^-1 dec(imag(filter(g o, g a), g a_future)) ] computed by central differences."""
    gens = {'tx': (np.zeros((2, 2)), np.array([1., 0])), 'ty': (np.zeros((2, 2)), np.array([0., 1])),
            'rot': (np.array([[0., -1], [1, 0]]), np.zeros(2)), 'sx': (np.array([[1., 0], [0, 0]]), np.zeros(2)),
            'sy': (np.array([[0., 0], [0, 1]]), np.zeros(2)), 'shear': (np.array([[0., 1], [1, 0]]), np.zeros(2))}
    st = te['states'][idx]; acts = te['actions'][idx]; cen = np.array([0.5, 0.5])
    def run(Lm, tv, e):
        G = np.eye(2) + e * Lm
        pos = cen + (st[..., :2] - cen) @ G.T + e * tv                      # transformed true positions
        msk = ((pos[..., 0] >= C.OCC_BAND[0]) & (pos[..., 0] <= C.OCC_BAND[1])).astype(float)
        obs = pos * (1 - msk[..., None])
        # (observation noise dropped: deterministic comparison)
        a = acts @ G.T
        with torch.no_grad():
            h = m.filter(C.to_t(obs[:, :T0 + 1]), C.to_t(msk[:, :T0 + 1]), C.to_t(a[:, :T0 + 1]))[:, -1]
            y = m.dec(m.imagine(h, C.to_t(a[:, T0:T0 + KL]))).numpy()        # (n,KL,2)
        Gi = np.linalg.inv(G)
        return cen + (y - cen - e * tv) @ Gi.T                               # pull back
    R, base_scale = [], []
    for k, (Lm, tv) in gens.items():
        yp, ym = run(Lm, tv, eps), run(Lm, tv, -eps)
        R.append(((yp - ym) / (2 * eps)).reshape(len(idx), -1))
        # scale: how much the generator moves the output itself (normaliser)
        y0 = run(np.zeros((2, 2)), np.zeros(2), 0.0)
        base_scale.append(((y0 - cen) @ Lm.T + tv).reshape(len(idx), -1))
    R = np.stack(R, -1); Sg = np.stack(base_scale, -1)                       # (n, KL*2, 6)
    Gr = np.einsum('nkg,nkh->gh', R, R) / len(idx); Gs = np.einsum('nkg,nkh->gh', Sg, Sg) / len(idx)
    from scipy.linalg import eigh
    lam, V = eigh(Gr, Gs)                                                    # relative residual of each combination
    per_gen = np.sqrt(np.diag(Gr) / np.diag(Gs))
    return dict(per_generator_rel_residual=dict(zip(gens.keys(), per_gen.round(4).tolist())),
                symmetry_spectrum_rel=np.sqrt(np.clip(lam, 0, None)).round(4).tolist())

# domain gate for Lie audit: windows t in [T0-8, T0+KL] away from walls
st_all = te['states']; gate = (wall_dist(st_all[:, T0 - 8:T0 + KL + 1, :2]) > 0.1).all(1)
lie_idx = np.where(gate)[0][:150]
out['lie_n'] = int(len(lie_idx))
for seed in [0, 1, 2]:
    ms = A.load_models(seed)
    for tag, m in ms.items():
        with torch.no_grad():
            H = m.filter(C.to_t(te['obs']), C.to_t(te['mask']), C.to_t(te['actions'])).numpy()
            Zi = m.imagine(C.to_t(H[:, T0]), C.to_t(np.zeros((N, KC, 2)))).numpy()
            Pd = m.dec(C.to_t(Zi.reshape(-1, 64))).numpy().reshape(N, KC, 2)
        Z = np.concatenate([H[:, T0][:, None], Zi], 1)[ok]
        mu_spec = (1 - latent_ratio(Z)) / DT
        # decoded belief-diff style estimate for comparison (velocity ratio from decoded positions)
        Pm = np.concatenate([m.dec(C.to_t(H[:, T0])).detach().numpy()[:, None], Pd], 1)[ok]
        Vm = np.diff(Pm, axis=1) / DT
        num = (Vm[:, 1:21] * Vm[:, 2:22]).sum((1, 2)); den = (Vm[:, 1:21] ** 2).sum((1, 2))
        mu_dec = (1 - num / den) / DT
        wm, Um = charge_fit(Pm[:, 2:], Vm[:, 1:])
        c = Um[:, 0]; kap = np.mean([c[2] / c[0], c[3] / c[1]])
        rec = dict(mu_spec_median=float(np.median(mu_spec)), mu_spec_corr_true=float(np.corrcoef(mu_spec, mu[ok])[0, 1]),
                   mu_dec_median=float(np.median(mu_dec)), mu_dec_corr_true=float(np.corrcoef(mu_dec, mu[ok])[0, 1]),
                   spec_vs_dec_corr=float(np.corrcoef(mu_spec, mu_dec)[0, 1]),
                   charge_ratio_spectrum=wm.round(5).tolist(), charge_kappa=float(kap), charge_mu_from_kappa=float(1 / (kap + DT)))
        rec['lie'] = lie_residuals(m, lie_idx)
        res[f's{seed}_{tag}'] = rec
        print(seed, tag, json.dumps(rec), flush=True)
out['models'] = res
out['true_mu_median_ok'] = float(np.median(mu[ok]))
json.dump(out, open('experiments/out/track3_pushball.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'models'}, indent=1))
