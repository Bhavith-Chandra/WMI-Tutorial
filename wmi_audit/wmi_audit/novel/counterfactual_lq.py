"""Group C closed-form oracles on the spring-ball linear-Gaussian system (h = 0.1, A_of(mu, kap)).

LQ control problem: state (p, v, n) with a decoupled cost-free nuisance mode n' = rho n + noise, input B = [h^2, h, 0],
cost Q = diag(1, 0.1, 0), R = 0.1, average-cost LQR. Models differ from the truth in (mu, kap, rho).
  regret_exact / regret_identity   J(K_hat) - J(K*) and tr(Sigma_K_hat dK^T (R + B^T P* B) dK)  (Prop. "LQ regret")
  one_step_mse                     model one-step prediction MSE on logged closed-loop data
  open_loop / mppi_closed_form     finite-horizon quadratic in the plan u, MPPI posterior-mean Jacobian
  abduction_lg                     unit-level contrast of an impulse under per-episode friction
  voe_signature                    whitened innovation signature of a violation / its lawful twin
"""
import math
import numpy as np
from scipy.linalg import solve_discrete_are as dare, solve_discrete_lyapunov as dlyap

h = 0.1
Qc = np.diag([1.0, 0.1, 0.0])
Rc = np.array([[0.1]])
TRUE = dict(mu=1.0, kap=1.0, rho=0.9)


def A_of(mu, kap=1.0):
    return np.array([[1 - kap * h * h, h * (1 - mu * h)], [-kap * h, 1 - mu * h]])


def Q_of(sw):
    return sw ** 2 * np.array([[h * h, h], [h, 1.0]])


def sys_mats(mu, kap, rho):
    A = np.zeros((3, 3)); A[:2, :2] = A_of(mu, kap); A[2, 2] = rho
    B = np.array([[h * h], [h], [0.0]])
    return A, B


W_NOISE = np.zeros((3, 3)); W_NOISE[:2, :2] = Q_of(1.0); W_NOISE[2, 2] = 1.0


def lqr(A, B, Q=Qc, R=Rc):
    """DARE on the controllable (p,v) block; the nuisance block is uncontrollable and cost-free (P, K zero there)."""
    P2 = dare(A[:2, :2], B[:2], Q[:2, :2], R)
    K2 = np.linalg.solve(R + B[:2].T @ P2 @ B[:2], B[:2].T @ P2 @ A[:2, :2])
    P = np.zeros((3, 3)); P[:2, :2] = P2; K = np.zeros((1, 3)); K[:, :2] = K2
    return P, K


def avg_cost(K, A, B, W=W_NOISE, Q=Qc, R=Rc):
    S = dlyap(A - B @ K, W)
    return float(np.trace((Q + K.T @ R @ K) @ S)), S


A0, B0 = sys_mats(**TRUE)
P0, K0 = lqr(A0, B0)
J0, S0 = avg_cost(K0, A0, B0)
M0 = Rc + B0.T @ P0 @ B0          # half the action Hessian of the optimal state-action cost


def model_gain(params):
    return lqr(*sys_mats(**params))[1]


def regret_exact(K):
    return avg_cost(K, A0, B0)[0] - J0


def regret_identity(K):
    """tr(Sigma_K dK^T (R + B^T P* B) dK), Sigma_K the stationary covariance of the TRUE system under the deployed K."""
    _, S = avg_cost(K, A0, B0); dK = K - K0
    return float(np.trace(S @ dK.T @ M0 @ dK))


SIG_B = 0.5   # exploration noise of the logging policy a = -K0 x + e


def one_step_mse(params):
    A, B = sys_mats(**params)
    Sx = dlyap(A0 - B0 @ K0, W_NOISE + B0 @ B0.T * SIG_B ** 2)
    dA, dB = A - A0, B - B0
    Mx = dA - dB @ K0
    return float(np.trace(Mx @ Sx @ Mx.T) + SIG_B ** 2 * float((dB.T @ dB)[0, 0]))


def iso_error_pair(mu_hat=1.6):
    """A friction-error model and a nuisance-dynamics-error model with exactly equal one-step MSE."""
    p_mu = dict(TRUE, mu=mu_hat); mse = one_step_mse(p_mu)
    var_n = 1.0 / (1 - TRUE['rho'] ** 2)
    p_rho = dict(TRUE, rho=TRUE['rho'] - math.sqrt(mse / var_n))
    return p_mu, p_rho


# ----------------------------------------------------------------- finite-horizon plan problem (MPPI oracle)
def open_loop(Hh=20):
    """J(u; s) = u^T M u + 2 u^T N s + const for s_{k+1} = A s_k + B u_k on the (p,v) block, terminal cost P*."""
    A2, B2, Q2, P2 = A0[:2, :2], B0[:2], Qc[:2, :2], P0[:2, :2]
    Phi = [np.linalg.matrix_power(A2, k) for k in range(Hh + 1)]
    Gam = np.zeros((Hh + 1, 2, Hh))
    for k in range(1, Hh + 1):
        for j in range(k):
            Gam[k, :, j] = (Phi[k - 1 - j] @ B2)[:, 0]
    M = Rc[0, 0] * np.eye(Hh); N = np.zeros((Hh, 2))
    for k in range(Hh + 1):
        Wk = P2 if k == Hh else Q2
        M += Gam[k].T @ Wk @ Gam[k]; N += Gam[k].T @ Wk @ Phi[k]
    return M, N


def mppi_closed_form(M, N, lam, sigma):
    """Infinite-sample MPPI mean with proposals u ~ N(0, sigma^2 I) and weights exp(-J/lam):
    a_bar(s) = -[(M + lam/(2 sigma^2) I)^{-1} N s]_0, so the first-action Jacobian is the row returned."""
    return -np.linalg.solve(M + lam / (2 * sigma ** 2) * np.eye(len(M)), N)[0]


# ----------------------------------------------------------------- abduction oracle
def lg_contrast(mu, K, delta=1.0):
    """Position contrast K steps after an impulse delta*B in the spring-ball, as a function of friction."""
    B = np.array([h * h, h]) * delta
    return float((np.linalg.matrix_power(A_of(mu), K - 1) @ B)[0])


def abduction_lg(K, mus=np.linspace(0.5, 2.0, 301), lam=0.5, mu_fixed=0.9):
    D = np.array([lg_contrast(m, K) for m in mus]); Dp = D.mean(); V = ((D - Dp) ** 2).mean()
    out = dict(var=V)
    out['abducts'] = 1 - ((D - D) ** 2).mean() / V
    out['shrink'] = 1 - (((lam * D + (1 - lam) * Dp) - D) ** 2).mean() / V           # theory 1-(1-lam)^2
    c_mean = lg_contrast(mus.mean(), K); c_fix = lg_contrast(mu_fixed, K)
    out['fixed_mean_mu'] = 1 - ((c_mean - D) ** 2).mean() / V                         # theory -(c-Dp)^2/V
    out['fixed_mean_mu_theory'] = -(c_mean - Dp) ** 2 / V
    out['fixed_mu0.9'] = 1 - ((c_fix - D) ** 2).mean() / V
    out['fixed_mu0.9_theory'] = -(c_fix - Dp) ** 2 / V
    return out


# ----------------------------------------------------------------- VoE oracle (whitened innovation signature)
C_OBS = np.array([[1.0, 0.0]])


def kalman_gain(A, Q, R):
    P = dare(A.T, C_OBS.T, Q, R)
    K = P @ C_OBS.T @ np.linalg.inv(C_OBS @ P @ C_OBS.T + R)
    return P, K


def voe_signature(A_true, B_true, A_m, B_m, jump, act, Q, R, K=10):
    """Deterministic innovation sequence (deviation from the no-event baseline) of a steady-state Kalman filter
    built on (A_m, B_m), when the true system receives an exogenous velocity jump and/or a logged action act at t0.
    Returns the innovation vector r (K,) and the innovation variance."""
    P, Kg = kalman_gain(A_m, Q, R); Sinn = float((C_OBS @ P @ C_OBS.T + R)[0, 0])
    x = A_true @ np.zeros(2) + B_true[:, 0] * act + np.array([0.0, jump])
    xh = B_m[:, 0] * act
    r = []
    for _ in range(K):
        inn = float((C_OBS @ (x - xh))[0]); r.append(inn)
        xh = xh + Kg[:, 0] * inn
        x = A_true @ x; xh = A_m @ xh
    return np.array(r), Sinn


def voe_dprime(r, Sinn):
    """GLR detectability of a known signature in white innovations: d' = sqrt(sum r^2 / S)."""
    return float(np.sqrt((r ** 2).sum() / Sinn))
