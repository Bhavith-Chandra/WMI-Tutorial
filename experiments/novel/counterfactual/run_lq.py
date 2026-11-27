"""Group C oracle checks on the spring-ball LQ / linear-Gaussian system (closed form, no training).
Writes out/novel_counterfactual_parts/lq.json"""
import sys, json, math, itertools
import numpy as np, torch
from scipy.stats import spearmanr
sys.path.insert(0, 'wmi_audit')
from wmi_audit.novel import counterfactual_lq as L, counterfactual_core as CC
torch.set_default_dtype(torch.float64)
OUT = {}

# ---- PVE1: exact regret identity over random models
rng = np.random.default_rng(0); rows = []
for _ in range(200):
    p = dict(mu=L.TRUE['mu'] * np.exp(rng.normal(0, .4)), kap=L.TRUE['kap'] * np.exp(rng.normal(0, .4)),
             rho=float(np.clip(L.TRUE['rho'] + rng.normal(0, .05), -.99, .99)))
    K = L.model_gain(p); rows.append((L.regret_exact(K), L.regret_identity(K), L.one_step_mse(p)))
rows = np.array(rows)
OUT['pve_identity'] = dict(n=200, max_abs_err=float(np.abs(rows[:, 0] - rows[:, 1]).max()),
                           max_rel_err=float((np.abs(rows[:, 0] - rows[:, 1]) / np.maximum(rows[:, 0], 1e-300)).max()),
                           median_regret=float(np.median(rows[:, 0])), max_regret=float(rows[:, 0].max()), J_opt=L.J0,
                           spearman_mse_vs_regret=float(spearmanr(rows[:, 2], rows[:, 0])[0]))

# ---- PVE2: planted iso-error pair (equal one-step MSE)
p_mu, p_rho = L.iso_error_pair(1.6)
K_mu, K_rho = L.model_gain(p_mu), L.model_gain(p_rho)
OUT['pve_iso_error'] = dict(rho_hat=p_rho['rho'], mse_friction=L.one_step_mse(p_mu), mse_nuisance=L.one_step_mse(p_rho),
                            regret_friction=L.regret_exact(K_mu), regret_nuisance=L.regret_exact(K_rho),
                            identity_friction=L.regret_identity(K_mu), identity_nuisance=L.regret_identity(K_rho),
                            K_true=L.K0.ravel().tolist(), K_friction=K_mu.ravel().tolist(), K_nuisance=K_rho.ravel().tolist(),
                            regret_friction_rel_Jopt=L.regret_exact(K_mu) / L.J0)

# ---- Shapley over parameter errors (exact), dummy axiom, interaction, Hessian-Shapley, MSE shares
model = dict(mu=1.6, kap=0.6, rho=0.6); P = ['mu', 'kap', 'rho']
reg = {S: L.regret_exact(L.model_gain({k: (L.TRUE[k] if k in S else model[k]) for k in P})) for S in CC.coalitions(P)}
phi = CC.shapley_regret(reg, P)
gain = {S: reg[frozenset()] - reg[S] for S in reg}
inter = CC.shapley_interaction(gain, P)
Km = L.model_gain(model); _, Sm = L.avg_cost(Km, L.A0, L.B0)
dKp = {v: L.model_gain({**L.TRUE, v: model[v]}) - L.K0 for v in P}
qf = lambda a, b: float(np.trace(Sm @ a.T @ L.M0 @ b))
phi_h = {v: qf(dKp[v], dKp[v]) + sum(qf(dKp[v], dKp[w]) for w in P if w != v) for v in P}
mse = {v: L.one_step_mse({**L.TRUE, v: model[v]}) for v in P}
OUT['shapley_lq'] = dict(model=model, total_regret=reg[frozenset()], regret_all_corrected=reg[frozenset(P)],
                         phi=phi, phi_sum=sum(phi.values()), efficiency_err=abs(sum(phi.values()) - reg[frozenset()]),
                         regret_share={v: phi[v] / reg[frozenset()] for v in P}, hessian_shapley=phi_h,
                         mse_share={v: mse[v] / sum(mse.values()) for v in P},
                         interaction={f'{a}x{b}': v for (a, b), v in inter.items()},
                         coalition_regret={','.join(sorted(S)) or 'none': v for S, v in reg.items()})

# ---- Decision Jacobian: covariance identity vs autograd vs closed form; ESS collapse (planted failure)
M, N = L.open_loop(20)
K_open = np.linalg.solve(M, N)[0]
Mt, Nt = torch.tensor(M), torch.tensor(N); dj = []
for lam, sig, n in [(5.0, 3.0, 200000), (1.0, 3.0, 200000), (0.1, 3.0, 200000)]:
    g = torch.Generator().manual_seed(1); U = torch.randn(n, 20, generator=g) * sig
    s = torch.tensor([0.3, -0.5], requires_grad=True)
    Jc = torch.einsum('ni,ij,nj->n', U, Mt, U) + 2 * U @ (Nt @ s)
    a, w = CC.mppi_mean(-Jc, U[:, :1], lam)
    ga = torch.autograd.grad(a[0], s)[0].numpy()
    gR = -(2 * U @ Nt)                                     # dR_i/ds, R = -J
    cov = CC.mppi_jacobian(w.detach(), U[:, :1], gR, lam)[0].numpy()
    dj.append(dict(lam=lam, sigma=sig, N=n, ess=float(CC.ess(w)), autograd=ga.tolist(), covariance_identity=cov.tolist(),
                   closed_form=L.mppi_closed_form(M, N, lam, sig).tolist(), cov_vs_autograd_max_abs=float(np.abs(cov - ga).max())))
OUT['decision_jacobian_lq'] = dict(runs=dj, minus_K_lqr=(-L.K0[0, :2]).tolist(), open_loop_first_gain=(-K_open).tolist(),
                                   open_loop_vs_lqr_max_abs=float(np.abs(K_open - L.K0[0, :2]).max()),
                                   closed_form_small_lam=L.mppi_closed_form(M, N, 1e-6, 3.0).tolist())

# ---- Contrastive attribution on the quadratic plan cost: completeness exact, error split exact
Mm, Nm = None, None
s0 = np.array([0.3, -0.5]); rng = np.random.default_rng(2)
A_m, B_m = L.sys_mats(1.6, 0.6, 0.9)
L0 = (L.A0, L.B0)
def plan_mats(A, B, Hh=20):
    A2, B2 = A[:2, :2], B[:2]
    Phi = [np.linalg.matrix_power(A2, k) for k in range(Hh + 1)]
    Gam = np.zeros((Hh + 1, 2, Hh))
    for k in range(1, Hh + 1):
        for j in range(k): Gam[k, :, j] = (Phi[k - 1 - j] @ B2)[:, 0]
    Mq = L.Rc[0, 0] * np.eye(Hh); Nq = np.zeros((Hh, 2))
    for k in range(Hh + 1):
        Wk = L.P0[:2, :2] if k == Hh else L.Qc[:2, :2]
        Mq += Gam[k].T @ Wk @ Gam[k]; Nq += Gam[k].T @ Wk @ Phi[k]
    cq = sum(Phi[k].T @ (L.P0[:2, :2] if k == Hh else L.Qc[:2, :2]) @ Phi[k] for k in range(Hh + 1))
    return torch.tensor(Mq), torch.tensor(Nq), torch.tensor(cq)
Mw, Nw, cw = plan_mats(*L0); Mmm, Nmm, cmm = plan_mats(A_m, B_m)
st = torch.tensor(s0)
Rw = lambda U: -(torch.einsum('pi,ij,pj->p', U[..., 0], Mw, U[..., 0]) + 2 * U[..., 0] @ (Nw @ st) + st @ cw @ st)
Rm = lambda U: -(torch.einsum('pi,ij,pj->p', U[..., 0], Mmm, U[..., 0]) + 2 * U[..., 0] @ (Nmm @ st) + st @ cmm @ st)
errs = []
for _ in range(50):
    uA, uB = torch.randn(20, 1), torch.randn(20, 1)
    am, mm = CC.path_attribution(Rm, uA, uB, n_steps=1); aw, mw = CC.path_attribution(Rw, uA, uB, n_steps=1)
    eA = float(Rm(uA[None]) - Rw(uA[None])); eB = float(Rm(uB[None]) - Rw(uB[None]))
    errs.append((abs(am.sum() - mm), abs(aw.sum() - mw), abs((am - aw).sum() - (eA - eB))))
errs = np.array(errs)
OUT['contrastive_lq'] = dict(n_pairs=50, quadrature_points=1, completeness_model_max=float(errs[:, 0].max()),
                             completeness_world_max=float(errs[:, 1].max()), error_split_max=float(errs[:, 2].max()))

# ---- Abduction (LG, exact)
OUT['abduction_lg'] = {f'K{K}': L.abduction_lg(K) for K in [4, 8, 16]}

# ---- VoE (LG, exact): specificity, beta scaling of the lawful-twin signature, wrong friction
mu, sw, sv, delta = 1.0, 0.1, 0.02, 0.05
A = L.A_of(mu); Qn = L.Q_of(sw); Rn = np.array([[sv ** 2]]); B = np.array([[L.h * L.h], [L.h]])
voe = {}
r_ign, S_ign = L.voe_signature(A, B, A, 0 * B, 0.0, delta / L.h, Qn, Rn)
for beta in [1.0, 0.86, 0.5, 0.0]:
    rv, Sv = L.voe_signature(A, B, A, beta * B, delta, 0.0, Qn, Rn)
    rl, Sl = L.voe_signature(A, B, A, beta * B, 0.0, delta / L.h, Qn, Rn)
    dv, dl = L.voe_dprime(rv, Sv), L.voe_dprime(rl, Sl)
    voe[f'beta{beta}'] = dict(dprime_violation=dv, dprime_lawful=dl, specificity=1 - dl / dv,
                              lawful_over_ignoring=float(np.linalg.norm(rl) / np.linalg.norm(r_ign)), theory_1_minus_beta=1 - beta)
for mh in [0.5, 2.0]:
    Am = L.A_of(mh)
    voe[f'muhat{mh}'] = dict(dprime_violation=L.voe_dprime(*L.voe_signature(A, B, Am, B, delta, 0.0, Qn, Rn)),
                             dprime_lawful=L.voe_dprime(*L.voe_signature(A, B, Am, B, 0.0, delta / L.h, Qn, Rn)))
OUT['voe_lg'] = voe
json.dump(OUT, open('experiments/out/novel_counterfactual_parts/lq.json', 'w'), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float))
