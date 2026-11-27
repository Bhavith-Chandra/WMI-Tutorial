"""Track-4 verification on the spring-ball LQ oracle (exact answers).
T1 exact regret identity: J(K)-J(K*) = tr(Sigma_K dK^T (R+B^T P* B) dK)
T2 iso-error planted control: friction error vs nuisance-dynamics error with equal one-step MSE
T3 exact Shapley attribution of regret over parameter errors (mu, kap, rho) + Hessian-Shapley approx; dummy axiom
T4 MPPI decision Jacobian: covariance identity vs autograd vs infinite-sample closed form vs LQR gain
Usage: python lq_decision.py -> prints JSON to stdout and writes out/lq_decision.json"""
import json, itertools, math, sys
import numpy as np
from scipy.linalg import solve_discrete_are as dare, solve_discrete_lyapunov as dlyap
sys.path.insert(0, 'paper/tools')
import lgcore as L
import torch
torch.set_default_dtype(torch.float64)
h = L.h
OUT = {}

def sys_mats(mu, kap, rho):
    A = np.zeros((3, 3)); A[:2, :2] = L.A_of(mu, kap); A[2, 2] = rho
    B = np.array([[h * h], [h], [0.0]])
    return A, B
Qc = np.diag([1.0, 0.1, 0.0]); R = np.array([[0.1]])
W = np.diag([0.0, 0.0, 0.0]); W[:2, :2] = L.Q_of(1.0); W[2, 2] = 1.0     # process noise (nuisance has unit noise)
TRUE = dict(mu=1.0, kap=1.0, rho=0.9)

def lqr(A, B):
    # nuisance block is uncontrollable & cost-free: solve DARE on the 2x2 controllable block, pad zeros
    P2 = dare(A[:2, :2], B[:2], Qc[:2, :2], R)
    K2 = np.linalg.solve(R + B[:2].T @ P2 @ B[:2], B[:2].T @ P2 @ A[:2, :2])
    P = np.zeros((3, 3)); P[:2, :2] = P2; K = np.zeros((1, 3)); K[:, :2] = K2
    return P, K

def avg_cost(K, A, B):
    Acl = A - B @ K; S = dlyap(Acl, W)
    return float(np.trace((Qc + K.T @ R @ K) @ S)), S

A0, B0 = sys_mats(**TRUE); P0, K0 = lqr(A0, B0); J0, S0 = avg_cost(K0, A0, B0)

def regret(params):
    A, B = sys_mats(**params); _, K = lqr(A, B)
    J, S = avg_cost(K, A0, B0)
    dK = K - K0
    pred = float(np.trace(S @ dK.T @ (R + B0.T @ P0 @ B0) @ dK))
    return J - J0, pred, K

# ---- T1: exact regret identity over random model errors
rng = np.random.default_rng(0); rows = []
for _ in range(200):
    p = dict(mu=TRUE['mu'] * np.exp(rng.normal(0, .4)), kap=TRUE['kap'] * np.exp(rng.normal(0, .4)), rho=np.clip(TRUE['rho'] + rng.normal(0, .05), -.99, .99))
    r, pr, _ = regret(p); rows.append((r, pr))
rows = np.array(rows)
OUT['T1_regret_identity'] = dict(n=200, max_abs_err=float(np.abs(rows[:, 0] - rows[:, 1]).max()), max_regret=float(rows[:, 0].max()), median_regret=float(np.median(rows[:, 0])))

# ---- one-step prediction MSE on logged data (behaviour = K0 + exploration noise sigma_b)
sig_b = 0.5
def one_step_mse(params):
    A, B = sys_mats(**params)
    Acl = A0 - B0 @ K0; Sx = dlyap(Acl, W + B0 @ B0.T * sig_b ** 2)
    # a = -K0 x + e ; error = dA x + dB a
    dA, dB = A - A0, B - B0
    M = dA - dB @ K0
    return float(np.trace(M @ Sx @ M.T) + sig_b ** 2 * float((dB.T @ dB)[0, 0]))

# ---- T2: iso-error control
p_mu = dict(TRUE, mu=1.6); mse_mu = one_step_mse(p_mu)
# find rho error with same MSE: error = drho * n, MSE = drho^2 Var(n); Var(n)=1/(1-rho^2)
var_n = 1.0 / (1 - TRUE['rho'] ** 2); drho = math.sqrt(mse_mu / var_n)
p_rho = dict(TRUE, rho=TRUE['rho'] - drho)
r_mu, _, K_mu = regret(p_mu); r_rho, _, K_rho = regret(p_rho)
OUT['T2_iso_error'] = dict(mse_friction_model=mse_mu, mse_nuisance_model=one_step_mse(p_rho), regret_friction_model=r_mu, regret_nuisance_model=r_rho,
                          decision_jacobian_true=K0.tolist(), decision_jacobian_friction_model=K_mu.tolist(), decision_jacobian_nuisance_model=K_rho.tolist(),
                          regret_rel_to_optimal_cost_friction=r_mu / J0)

# ---- T3: Shapley over parameter errors
model = dict(mu=1.6, kap=0.6, rho=0.6)
players = ['mu', 'kap', 'rho']
def val(S):  # regret when params in S are corrected
    p = {k: (TRUE[k] if k in S else model[k]) for k in players}
    return regret(p)[0]
phi = {}
for v in players:
    others = [p for p in players if p != v]; s = 0.0
    for k in range(len(others) + 1):
        for S in itertools.combinations(others, k):
            wgt = math.factorial(k) * math.factorial(len(players) - k - 1) / math.factorial(len(players))
            s += wgt * (val(set(S)) - val(set(S) | {v}))
    phi[v] = s
# Hessian (second-order) Shapley: dK_v from correcting only v, quadratic form shares
Am, Bm = sys_mats(**model); _, Km = lqr(Am, Bm); Jm, Sm = avg_cost(Km, A0, B0)
Hm = (R + B0.T @ P0 @ B0)
dK_parts = {}
for v in players:
    p = dict(TRUE); p[v] = model[v]; dK_parts[v] = lqr(*sys_mats(**p))[1] - K0
Q = lambda a, b: float(np.trace(Sm @ a.T @ Hm @ b))
phi_hess = {v: Q(dK_parts[v], dK_parts[v]) + sum(Q(dK_parts[v], dK_parts[w]) for w in players if w != v) for v in players}
mse_parts = {v: one_step_mse({**TRUE, v: model[v]}) for v in players}
OUT['T3_shapley'] = dict(model=model, total_regret=val(set()), shapley=phi, shapley_sum=sum(phi.values()), hessian_shapley=phi_hess,
                         mse_when_only_this_param_wrong=mse_parts, mse_share={v: mse_parts[v] / sum(mse_parts.values()) for v in players},
                         regret_share={v: phi[v] / sum(phi.values()) for v in players})

# ---- T4: MPPI decision Jacobian on the true system (2-D controllable block), horizon H with terminal P*
Hh = 20; A2, B2 = A0[:2, :2], B0[:2]; Q2 = Qc[:2, :2]; P2 = P0[:2, :2]
# J(u;s) = sum_{k=0}^{H-1} (s_k^T Q s_k + r u_k^2) + s_H^T P s_H, s_{k+1}=A s_k + B u_k
Phi = [np.linalg.matrix_power(A2, k) for k in range(Hh + 1)]
Gam = np.zeros((Hh + 1, 2, Hh))
for k in range(1, Hh + 1):
    for j in range(k): Gam[k, :, j] = (Phi[k - 1 - j] @ B2)[:, 0]
Mq = R[0, 0] * np.eye(Hh); Nq = np.zeros((Hh, 2))
for k in range(Hh + 1):
    Wk = P2 if k == Hh else Q2
    Mq += Gam[k].T @ Wk @ Gam[k]; Nq += Gam[k].T @ Wk @ Phi[k]
K_open = np.linalg.solve(Mq, Nq)[0]          # first-step gain of the open-loop optimum
def JD_inf(lam, sig): return -np.linalg.solve(Mq + lam / (2 * sig ** 2) * np.eye(Hh), Nq)[0]
Mt, Nt = torch.tensor(Mq), torch.tensor(Nq)
def mppi_mean(s, U, lam):
    Jc = torch.einsum('ni,ij,nj->n', U, Mt, U) + 2 * U @ (Nt @ s)
    w = torch.softmax(-Jc / lam, 0)
    return (w[:, None] * U).sum(0)[0], w, Jc
t4 = []
for (lam, sig, N) in [(1.0, 3.0, 200000), (0.1, 3.0, 200000), (5.0, 3.0, 200000)]:
    g = torch.Generator().manual_seed(1); U = torch.randn(N, Hh, generator=g) * sig
    s = torch.tensor([0.3, -0.5], requires_grad=True)
    a, w, Jc = mppi_mean(s, U, lam)
    ga = torch.autograd.grad(a, s)[0].numpy()
    # covariance identity: d a / ds = -(1/lam) sum_i w_i (u_i0 - a) dJ_i/ds,  dJ_i/ds = 2 N^T u_i
    dJ = 2 * U @ Nt
    cov = (-(1 / lam) * (w[:, None] * (U[:, :1] - a.detach()) * dJ).sum(0)).detach().numpy()
    ess = float(1 / (w ** 2).sum())
    t4.append(dict(lam=lam, sigma=sig, N=N, ess=ess, autograd=ga.tolist(), covariance_identity=cov.tolist(), closed_form_inf_samples=JD_inf(lam, sig).tolist(),
                   lqr_minus_K=(-K0[0, :2]).tolist(), open_loop_first_gain=(-K_open).tolist()))
OUT['T4_mppi_decision_jacobian'] = t4
OUT['J_opt'] = J0
json.dump(OUT, open('experiments/new_methods_dp/lq_decision.json', 'w'), indent=1)
print(json.dumps(OUT, indent=1))
