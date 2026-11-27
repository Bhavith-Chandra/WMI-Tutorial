"""Exact spring-ball (linear-Gaussian oracle) verification for the three Group-B methods. Writes parts/oracle.json."""
import json
from common_sys import *
from wmi_audit import oracle as O

h = O.H_STEP; Bv = O.B_of(); Cv = O.C_OBS
res = {}
torch.set_default_dtype(torch.float64)

# ---------------- method 1: realization ----------------
A = O.A_of(1.0); G = R.markov_lti(A, Bv, Cv, 24)
hk = R.ho_kalman(G, 2)
res['m1_true_poles'] = [str(x) for x in np.linalg.eigvals(A)]
res['m1_hk_pole_err'] = R.hausdorff(np.linalg.eigvals(hk['A']), np.linalg.eigvals(A))
sv_true = R.hankel_svs(G, normalize=False); res['m1_hankel_sv_true'] = sv_true[:4].tolist()
# planted 5-D wide model in random coordinates with an uncontrollable, an unobservable and an inert mode
rng = np.random.default_rng(0); n = 5; T = rng.normal(size=(n, n))
Ab = np.zeros((n, n)); Ab[:2, :2] = A; Ab[2, 2] = 0.99; Ab[3, 3] = 0.5; Ab[4, 4] = 0.9; Ab[3, 0] = 0.3
Bb = np.vstack([Bv, [[0], [1.0], [0]]]); Cb = np.hstack([Cv, [[0.7, 0, 0]]])
Aw, Bw, Cw = T @ Ab @ np.linalg.inv(T), T @ Bb, Cb @ np.linalg.inv(T)
Gw = R.markov_lti(Aw, Bw, Cw, 24)
res['m1_wide_markov_maxdiff'] = float(np.abs(Gw - G).max())
res['m1_wide_hankel_sv'] = R.hankel_svs(Gw, normalize=False)[:5].tolist()
res['m1_wide_hk_pole_err'] = R.hausdorff(R.poles(Gw, 2), np.linalg.eigvals(A))
# nonlinear conjugacy (Prop. 1): z = L [s1, s2 + 0.5 sin(s1), junk], model step = phi o F o phi^-1, decoder = C o phi^-1
L = torch.tensor(rng.normal(size=(3, 3)) + 2 * np.eye(3)); Li = torch.linalg.inv(L)
At, Bt = torch.tensor(A), torch.tensor(Bv[:, 0])
def phi(s, j): return torch.stack([s[:, 0], s[:, 1] + 0.5 * torch.sin(s[:, 0]), j], 1) @ L.T
def phinv(z):
    u = z @ Li.T; s1 = u[:, 0]; return torch.stack([s1, u[:, 1] - 0.5 * torch.sin(s1)], 1), u[:, 2]
def step_nl(z, a):
    s, j = phinv(z); s2 = s @ At.T + a[:, :1] * Bt; return phi(s2, 0.7 * j)
def read_nl(z): s, _ = phinv(z); return s[:, :1]
s0 = torch.tensor(rng.normal(size=(5, 2))); z0 = phi(s0, torch.tensor(rng.normal(size=5)))
Gnl, _ = R.imagined_markov(step_nl, read_nl, z0, 12, 1)
res['m1_nonlinear_conjugate_markov_maxdiff'] = float(np.abs(Gnl - G[None, :12]).max())
# a non-conjugate model: same coordinates but friction 2 -> differs
# belief diff from Ho-Kalman: wrong-friction models
res['m1_wrong_friction'] = {}
for mu_m in [0.5, 1.0, 2.0]:
    Ah = R.ho_kalman(R.markov_lti(O.A_of(mu_m), Bv, Cv, 24), 2)['A']
    mu_hat = (1 - np.linalg.det(Ah)) / h; kap_hat = (2 - np.trace(Ah) - mu_hat * h) / h ** 2
    res['m1_wrong_friction'][str(mu_m)] = dict(mu_hat=float(mu_hat), kappa_hat=float(kap_hat))
# deviation bound: perturb with a model of friction 1.1 and with additive Markov noise
res['m1_bound'] = []
for tag, Ghat in [('friction_1.1', R.markov_lti(O.A_of(1.1), Bv, Cv, 24)), ('noise_1e-4', G + 1e-4 * rng.normal(size=G.shape)),
                  ('noise_1e-3', G + 1e-3 * rng.normal(size=G.shape))]:
    b = R.ho_kalman_A_bound(G, Ghat, 2)
    hk_t, hk_h = R.ho_kalman(G, 2), R.ho_kalman(Ghat, 2)
    dpole = R.hausdorff(np.linalg.eigvals(hk_t['A']), np.linalg.eigvals(hk_h['A']))
    pole_bound = R.elsner_pole_bound(np.linalg.norm(hk_t['A'], 2), np.linalg.norm(hk_h['A'], 2), b['bound_A_F'], 2) if b['valid'] else np.inf
    res['m1_bound'].append(dict(case=tag, **b, pole_dist=dpole, pole_bound=float(pole_bound)))
# free-forced consistency: planted two-physics 4-D model, filtered state in the free block
A1, A2 = O.A_of(1.0), O.A_of(2.0)
A4 = np.block([[A1, np.zeros((2, 2))], [np.zeros((2, 2)), A2]]); B4 = np.vstack([np.zeros((2, 1)), Bv]); C4 = np.hstack([Cv, Cv])
x0 = np.array([0.3, 1.0, 0, 0])
f_free = R.free_response_lti(A4, C4, x0, 24)[:, :, 0]; f_forced = R.markov_lti(A4, B4, C4, 24)[:, :, 0]
pf = R.poles(f_free.reshape(-1, 1, 1), 2); pF = R.poles(f_forced.reshape(-1, 1, 1), 2)
res['m1_two_physics'] = dict(free_pole_err_vs_mu1=R.hausdorff(pf, np.linalg.eigvals(A1)), forced_pole_err_vs_mu2=R.hausdorff(pF, np.linalg.eigvals(A2)),
                             free_mu=float((1 - np.real(np.prod(pf))) / h), forced_mu=float((1 - np.real(np.prod(pF))) / h))
pc = R.poles(R.free_response_lti(A1, Cv, x0[:2], 24)[:, :, 0].reshape(-1, 1, 1), 2)
res['m1_consistent_free_pole_err'] = R.hausdorff(pc, np.linalg.eigvals(A1))
# planted lesion
res['m1_lesion_ratio'] = float(np.median(R.markov_lti(A, 0.8 * Bv, Cv, 12) / R.markov_lti(A, Bv, Cv, 12)))
# PushBall world: simulator finite differences equal the analytic Markov parameters
s0 = np.array([[0.4, 0.6, 0.2, -0.1, 1.3]])
Gfd = R.world_markov_fd(C.step_np, s0, 12, 2, lambda s: s[:, :2], eps=1e-4)[0]
res['m1_pushball_fd_vs_analytic'] = float(np.abs(Gfd[:, [0, 1], [0, 1]] - R.pushball_markov_true(1.3, 12)[:, None]).max())
res['m1_pushball_world_hsv'] = R.hankel_svs(Gfd)[:6].tolist()

# ---------------- method 2: frequency response ----------------
f = R.markov_lti(A, Bv, Cv, 600)[:, 0, 0]                       # position Markov
fv = np.diff(np.concatenate([[0], f]))                           # displacement Markov
res['m2'] = {}
for w in [0.1, 0.3, 1.0, 3.0]:
    Hex = F.frf_lti_exact(A, Bv, Cv, w) * (1 - np.exp(-1j * w))  # displacement = (1 - z^-1) position
    Hd = F.frf_lti_dtft(fv, w)
    # simulate the probe on the LTI system and run the estimator
    K, burn = 40, 12; a = 0.3 * np.sin(w * np.arange(K)); x = np.zeros(2); ys = []
    for j in range(K): x = A @ x + Bv[:, 0] * a[j]; ys.append(x[0])
    Hest = F.frf_from_response(np.array(ys), w, 0.3, burn); Hwin = F.frf_window_lti(fv, w, 0.3, K, burn)
    H2 = F.frf_lti_exact(O.A_of(2.0), Bv, Cv, w) / F.frf_lti_exact(A, Bv, Cv, w)
    res['m2'][str(w)] = dict(dtft_vs_exact=float(abs(Hd - Hex)), estimator_vs_window_functional=float(abs(Hest - Hwin)),
                             estimator_vs_exact_rel=float(abs(Hest / Hex - 1)), mu2_gain_ratio=float(abs(H2)))
# PushBall world estimator vs closed form at a long burn-in
fvp = F.pushball_velocity_markov(1.3, 400)
res['m2_pushball_window_vs_exact'] = {str(w): float(abs(F.frf_window_lti(fvp, w, 0.3, 200, 150) / F.pushball_frf_exact(1.3, w) - 1)) for w in [0.15, 1.0, 3.0]}
# Ljung prediction, exact for least squares: FIR(4) fit to the PushBall velocity system under AR(1) (rho=0.9) and white inputs
g0 = F.pushball_velocity_markov(1.3, 300) / 0.01
res['m2_ljung'] = {}
for rho in [0.9, 0.0]:
    th = F.fir_limit_fit(g0, 4, rho); tt = F.fir_fit_time_domain(g0, 4, rho, 200000, np.random.default_rng(5))
    rel = {str(w): float(abs(F.frf_lti_dtft(th, w) / F.frf_lti_dtft(g0, w) - 1)) for w in [0.15, 0.3, 1.0, 2.2, 3.0]}
    res['m2_ljung'][str(rho)] = dict(theta_closed=th.tolist(), theta_time_domain=tt.tolist(), max_abs_diff=float(np.abs(th - tt).max()), rel_err=rel)

# ---------------- method 3: conservation ----------------
c0, s_0, forms0 = Cn.conserved_quadratics(O.A_of(0.0)); M0 = forms0[0] / forms0[0][0, 0]
c1, s_1, _ = Cn.conserved_quadratics(O.A_of(1.0))
Tg = rng.normal(size=(2, 2)); cg, _, fg = Cn.conserved_quadratics(Tg @ O.A_of(0.0) @ np.linalg.inv(Tg)); Mg = Cn.pullback_form(fg[0], Tg); Mg = Mg / Mg[0, 0]
res['m3'] = dict(undamped_count=c0, undamped_form=M0.tolist(), undamped_min_sv=float(s_0[0]), damped_count=c1, damped_min_sv=float(s_1[0]),
                 gauge_count=cg, gauge_pullback_maxdiff=float(np.abs(Mg - M0).max()),
                 shadow_energy_residual=float(np.abs(O.A_of(0.0).T @ np.array([[1, -h / 2], [-h / 2, 1]]) @ O.A_of(0.0) - np.array([[1, -h / 2], [-h / 2, 1]])).max()))
res['m3']['planted'] = {}
for mu_m in [0.0, 0.1, 0.5, 1.0]:
    cnt, sv, _ = Cn.conserved_quadratics(O.A_of(mu_m)); lam2 = np.abs(np.linalg.eigvals(O.A_of(mu_m))) ** 2
    res['m3']['planted'][str(mu_m)] = dict(count=cnt, min_sv=float(sv[0]), eig2=lam2.tolist(), one_minus_mu_h=1 - mu_m * h)
# data-driven search with gates on trajectories of the undamped / damped spring in a random gauge
def trajs(mu, N=200, K=60):
    S = rng.normal(size=(N, 2)); out = [S]
    for _ in range(K - 1): S = S @ O.A_of(mu).T; out.append(S)
    return np.stack(out, 1) @ Tg.T
for mu in [0.0, 1.0]:
    Fq = Cn.quad_features(trajs(mu)); sr = Cn.invariant_search(Fq, const_tol=1e-8, diversity_min=0.1)
    res['m3'][f'search_mu{mu}'] = dict(ratios=sr['ratios'].tolist(), n_passed=len(sr['passed']))
# constant-trajectory pitfall: a model that stops moving conserves everything; the diversity gate rejects nothing then,
# but the excitation gate in pooled_velocity_audit does
Vz = np.zeros((50, 20, 2)); res['m3']['frozen_model_gate'] = Cn.pooled_velocity_audit(Vz, 0, 10)['reason']
# nonlinear conjugacy: invariant transported as C o phi^-1 is conserved by the conjugate model (undamped spring)
At0 = torch.tensor(O.A_of(0.0)); Mt = torch.tensor([[1, -h / 2], [-h / 2, 1]])
z = phi(torch.tensor(rng.normal(size=(20, 2))), torch.zeros(20)); vals = []
for k in range(50):
    s, _ = phinv(z); vals.append(((s @ Mt) * s).sum(1)); z = phi(s @ At0.T, torch.zeros(20))
vals = torch.stack(vals, 1).numpy(); res['m3']['conjugate_invariant_rel_drift'] = float((np.abs(vals - vals[:, :1]) / vals[:, :1]).max())
json.dump(res, open(f'{OUT}/novel_system_parts/oracle.json', 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=float)[:6000])
